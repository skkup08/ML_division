"""Run TFLite on 26 validation images and two other input shapes; store PyTorch inputs for comparison."""

import json
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
from ai_edge_litert.interpreter import Interpreter
from PIL import Image, ImageOps

dataset, model, output = map(Path, sys.argv[1:4])
side = int(sys.argv[4]) if len(sys.argv) > 4 else 640
output.mkdir(exist_ok=True, parents=True)
chosen = {}
for p in sorted((dataset / "labels" / "val").glob("*.txt")):
    for cid in {int(s.split()[0]) for s in p.read_text().splitlines() if s.strip()}:
        chosen.setdefault(cid, p.stem)
assert len(chosen) == 26
photos = {p.stem: p for p in (dataset / "images" / "val").iterdir()}
samples = [(chosen[i], None) for i in sorted(chosen)] + [
    (chosen[0], (731, 291)),
    (chosen[1], (319, 755)),
]
tr = Interpreter(model_path=str(model), num_threads=2)
sig = tr.get_signature_list()
assert set(sig) == {"rank"}
assert sig["rank"]["inputs"] == ["image"]
assert set(sig["rank"]["outputs"]) == {"class_scores", "best_boxes"}
assert list(tr.get_input_details()[0]["shape_signature"]) == [1, -1, -1, 3]
run = tr.get_signature_runner("rank")
cases = []
for i, (stem, size) in enumerate(samples):
    with Image.open(photos[stem]) as original:
        rgb = ImageOps.exif_transpose(original).convert("RGB")
        if size:
            rgb = rgb.resize(size, Image.Resampling.BILINEAR)
        image = np.asarray(rgb)
    h, w = image.shape[:2]
    result = run(image=image[None])
    scores, boxes = result["class_scores"], result["best_boxes"]
    assert (
        scores.shape == (26,)
        and boxes.shape == (26, 4)
        and np.all(np.isfinite(scores))
        and np.all(np.isfinite(boxes))
    )
    assert (
        (scores >= 0).all()
        and (scores <= 1).all()
        and (boxes >= 0).all()
        and (boxes <= 1).all()
    )
    pixels = tf.constant([h, w], dtype=tf.float32)
    nh, nw = [
        int(v)
        for v in tf.maximum(
            1.0, tf.round(pixels * float(side) / tf.reduce_max(pixels))
        ).numpy()
    ]
    dy, dx = (side - nh) // 2, (side - nw) // 2
    scaled = tf.image.resize(tf.cast(image[None], tf.float32), [nh, nw], method="bilinear")
    padded = tf.pad(
        scaled,
        [[0, 0], [dy, side - nh - dy], [dx, side - nw - dx], [0, 0]],
        constant_values=114,
    )
    np.savez(
        output / f"{i:02d}.npz",
        padded=padded.numpy().astype(np.float32),
        scores=scores,
        boxes=boxes,
        shift=np.array([dx, dy]),
        scale=np.array([nw, nh]),
    )
    cases.append(
        {
            "image": photos[stem].name,
            "width": w,
            "height": h,
            "kind": "resized" if size else "validation",
        }
    )
(output / "cases.json").write_text(json.dumps(cases, indent=2) + "\n")
