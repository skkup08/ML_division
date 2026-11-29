"""Run the same, manually identified upside-down test photo upright and upside-down with unchanged weights."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from ultralytics import YOLO


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights")
    p.add_argument("photo", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    model = YOLO(args.weights)
    model.add_callback("on_predict_start", lambda _: torch.set_num_threads(2))
    src = ImageOps.exif_transpose(Image.open(args.photo)).convert("RGB")
    labels = np.loadtxt(
        args.photo.parents[2]
        / "labels"
        / args.photo.parent.name
        / (args.photo.stem + ".txt"),
        ndmin=2,
    )
    _, x, y, w, h = next(row for row in labels if row[0] == 21)
    truth = np.array([x - w / 2, y - h / 2, x + w / 2, y + h / 2])
    result = []
    for deg in (0, 180):
        pred = model.predict(
            src.rotate(deg), conf=0.001, iou=0.7, imgsz=640, rect=False, verbose=False
        )[0].boxes
        box = truth if deg == 0 else 1 - truth[[2, 3, 0, 1]]
        boxes = pred.xyxyn.cpu().numpy()
        inter = np.maximum(
            0, np.minimum(box[2:], boxes[:, 2:]) - np.maximum(box[:2], boxes[:, :2])
        ).prod(axis=1)
        iou = inter / (
            np.prod(box[2:] - box[:2])
            + np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)
            - inter
            + 1e-9
        )
        idx = np.flatnonzero(iou >= 0.5)
        row = {"rotation_degrees": deg}
        if len(idx):
            top = idx[np.argmax(pred.conf[idx].cpu().numpy())]
            row.update(
                top_class=int(pred.cls[top]),
                top_score=float(pred.conf[top]),
                iou=float(iou[top]),
            )
        result.append(row)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
