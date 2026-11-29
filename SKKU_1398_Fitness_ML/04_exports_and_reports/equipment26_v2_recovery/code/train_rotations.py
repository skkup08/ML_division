"""Train on quarter turns of the training split, rotating images and normalized YOLO boxes together."""

import argparse
import random
from pathlib import Path

import numpy as np
import torch
from train_recovery import prepare
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer


def rotate_boxes(boxes, turns):
    x, y, w, h = boxes.T
    if turns == 1:
        return np.stack([y, 1 - x, h, w], axis=1)
    if turns == 2:
        return np.stack([1 - x, 1 - y, w, h], axis=1)
    if turns == 3:
        return np.stack([1 - y, x, h, w], axis=1)
    return boxes


class QuarterTurn:
    def __call__(self, sample):
        if random.random() >= 0.50:
            return sample
        turns = random.randint(1, 3)
        ann = sample["instances"]
        if not ann.normalized or len(ann.segments) or ann.keypoints is not None:
            raise ValueError("Expected normalized object detection boxes only")
        ann.convert_bbox("xywh")
        ann.update(rotate_boxes(ann.bboxes, turns))
        sample["img"] = np.ascontiguousarray(np.rot90(sample["img"], turns))
        sample["resized_shape"] = sample["img"].shape[:2]
        if turns % 2:
            sample["ori_shape"] = sample["ori_shape"][::-1]
        return sample


class OrientationTrainer(DetectionTrainer):
    def build_dataset(self, img_path, mode="train", batch=None):
        dataset = super().build_dataset(img_path, mode, batch)
        if mode == "train":
            dataset.transforms.insert(0, QuarterTurn())
        return dataset


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--sources", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--weights", required=True)
    args = p.parse_args()
    out = args.output.resolve()
    out.mkdir(exist_ok=True, parents=True)
    data = prepare(args.data.resolve(), out, args.sources)
    model = YOLO(args.weights)
    model.add_callback("on_train_start", lambda _: torch.set_num_threads(5))
    model.train(
        trainer=OrientationTrainer,
        data=str(data),
        epochs=5,
        imgsz=448,
        batch=12,
        freeze=14,
        optimizer="AdamW",
        lr0=0.00025,
        warmup_bias_lr=0.0002,
        lrf=0.15,
        warmup_epochs=0.5,
        weight_decay=0.0005,
        mosaic=0.0,
        close_mosaic=0,
        translate=0.04,
        scale=0.14,
        fliplr=0.5,
        workers=2,
        device="cpu",
        amp=False,
        seed=1398,
        deterministic=True,
        plots=False,
        project=str(out),
        name="fit",
        verbose=False,
    )


if __name__ == "__main__":
    main()
