"""Build a TFLite rank signature with optional four-orientation inference from the detector ONNX export."""

import argparse
import os
from pathlib import Path

import flatbuffers
import numpy as np
import onnx2tf
import tensorflow as tf
from PIL import Image
from tensorflow.lite.python import schema_py_generated as schema


class MobileDetector(tf.Module):
    def __init__(self, core, views, side):
        super().__init__()
        self.core = core
        self.views = views
        self.side = side

    @tf.function(
        input_signature=[tf.TensorSpec([1, None, None, 3], tf.uint8, name="image")]
    )
    def rank(self, image):
        dims = tf.cast(tf.shape(image)[1:3], tf.float32)
        size = tf.maximum(
            1, tf.cast(tf.round(dims * self.side / tf.reduce_max(dims)), tf.int32)
        )
        before = (self.side - size) // 2
        after = self.side - size - before
        scaled = tf.image.resize(tf.cast(image, tf.float32), size, method="bilinear")
        square = tf.reshape(
            tf.pad(
                scaled,
                [[0, 0], [before[0], after[0]], [before[1], after[1]], [0, 0]],
                constant_values=114.0,
            )
            / 255.0,
            [1, self.side, self.side, 3],
        )

        def rotate_nhwc(tensor, turn):
            if turn == 1:
                return tf.reverse(tf.transpose(tensor, [0, 2, 1, 3]), [1])
            if turn == 2:
                return tf.reverse(tensor, [1, 2])
            if turn == 3:
                return tf.reverse(tf.transpose(tensor, [0, 2, 1, 3]), [2])
            return tensor

        def oriented_raw(turn):
            raw = self.core(rotate_nhwc(square, turn), training=False)
            if isinstance(raw, (tuple, list)):
                raw = raw[0]
            if raw.shape[1] != 30:
                raw = tf.transpose(raw, [0, 2, 1])
            if not turn:
                return raw[0]
            x, y, w, h = tf.unstack(raw[0, :4], axis=0)
            if turn == 1:
                coords = (self.side - y, x, h, w)
            elif turn == 2:
                coords = (self.side - x, self.side - y, w, h)
            else:
                coords = (y, self.side - x, h, w)
            return tf.concat((tf.stack(coords), raw[0, 4:]), axis=0)

        if self.views == "consensus":
            totals = []
            for turn, prior in enumerate((0.4, 0.2, 0.2, 0.2)):
                raw = oriented_raw(turn)
                parts = []
                start = 0
                for side in (self.side // 8, self.side // 16, self.side // 32):
                    grid = tf.reshape(
                        tf.transpose(raw[:, start : start + side * side]),
                        [1, side, side, 30],
                    )
                    parts.append(tf.reshape(rotate_nhwc(grid, (-turn) % 4), [-1, 30]))
                    start += side * side
                aligned = tf.transpose(tf.concat(parts, axis=0))
                score = aligned[4:] * prior
                weight = tf.reduce_max(score, axis=0, keepdims=True)
                totals.append((score, aligned[:4] * weight, weight))
            raw = tf.concat(
                (
                    tf.add_n([b for _, b, _ in totals])
                    / tf.maximum(tf.add_n([w for _, _, w in totals]), 1e-9),
                    tf.add_n([s for s, _, _ in totals]),
                ),
                axis=0,
            )
        elif self.views == "4":
            raw = tf.concat([oriented_raw(k) for k in range(4)], axis=1)
        else:
            raw = oriented_raw(0)
        all_scores = raw[4:]
        pos = tf.argmax(all_scores, axis=1, output_type=tf.int32)
        scores = tf.reduce_max(all_scores, axis=1)
        boxes = tf.gather(tf.transpose(raw[:4]), pos)
        center, extent = tf.split(boxes, 2, axis=1)
        offset = tf.cast(tf.reverse(before, [0]), tf.float32)
        norm = tf.cast(tf.reverse(size, [0]), tf.float32)
        corners = tf.concat(
            (
                (center - extent / 2 - offset) / norm,
                (center + extent / 2 - offset) / norm,
            ),
            axis=1,
        )
        return {
            "class_scores": scores,
            "best_boxes": tf.clip_by_value(corners, 0.0, 1.0),
        }


def sign(path):
    model = schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(path.read_bytes(), 0))
    sub = model.subgraphs[0]

    def entry(name, idx):
        obj = schema.TensorMapT()
        obj.name = name
        obj.tensorIndex = int(idx)
        return obj

    sig = schema.SignatureDefT()
    sig.signatureKey = "rank"
    sig.subgraphIndex = 0
    sig.inputs = [entry("image", sub.inputs[0])]
    idx = {tuple(sub.tensors[i].shape): i for i in sub.outputs}
    sig.outputs = [entry("class_scores", idx[(26,)]), entry("best_boxes", idx[(26, 4)])]
    model.signatureDefs = [sig]
    builder = flatbuffers.Builder(path.stat().st_size)
    builder.Finish(model.Pack(builder), file_identifier=b"TFL3")
    path.write_bytes(builder.Output())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--views", choices=["1", "4", "consensus"], required=True)
    parser.add_argument("--imgsz", type=int, default=640, choices=[448, 640])
    args = parser.parse_args()
    onnx = args.onnx.resolve()
    output = args.output.resolve()
    images = sorted(args.samples.glob("*.jpg"))[:20]
    if len(images) != 20:
        raise ValueError("Expected 20 conversion sample images")
    cal = np.stack(
        [
            np.asarray(
                Image.open(p).convert("RGB").resize((128, 128)), dtype=np.float32
            )
            / 255
            for p in images
        ]
    )
    os.chdir(onnx.parent)
    np.save("calibration_image_sample_data_20x128x128x3_float32.npy", cal)
    core = onnx2tf.convert(
        input_onnx_file_path=str(onnx),
        output_folder_path=str(onnx.parent / "tfcore"),
        not_use_onnxsim=True,
        verbosity="error",
        output_signaturedefs=True,
        enable_batchmatmul_unfold=True,
        disable_model_save=True,
    )
    wrapped = MobileDetector(core, args.views, args.imgsz)
    converter = tf.lite.TFLiteConverter.from_concrete_functions(
        [wrapped.rank.get_concrete_function()], wrapped
    )
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
    output.write_bytes(converter.convert())
    sign(output)
    print(output, output.stat().st_size)


if __name__ == "__main__":
    main()
