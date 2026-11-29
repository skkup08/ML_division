"""Score the actual TFLite ranking on the original photos, with one vote per photograph."""

import argparse
import json
from pathlib import Path

import numpy as np
from ai_edge_litert.interpreter import Interpreter
from PIL import Image, ImageOps


def ranking_metrics(model, dataset):
    interpreter = Interpreter(model_path=str(model), num_threads=2)
    predict = interpreter.get_signature_runner("rank")
    totals = {"images": 0, "top1": 0, "top3": 0, "top1_iou50": 0}
    by_class = {}
    for photo in sorted((dataset / "images/test").iterdir()):
        truth = np.loadtxt(dataset / "labels/test" / (photo.stem + ".txt"), ndmin=2)
        if not len(truth):
            continue
        with Image.open(photo) as src:
            rgb = np.asarray(
                ImageOps.exif_transpose(src).convert("RGB"), dtype=np.uint8
            )
        pred = predict(image=rgb[None])
        ranked = np.argsort(-pred["class_scores"], kind="stable")
        classes = {int(value) for value in truth[:, 0]}
        first = int(ranked[0])
        hit = first in classes
        totals["images"] += 1
        totals["top1"] += int(hit)
        totals["top3"] += int(bool(classes.intersection(ranked[:3])))
        for cid in classes:
            row = by_class.setdefault(cid, {"images": 0, "top1": 0, "top3": 0})
            row["images"] += 1
            row["top1"] += int(first == cid)
            row["top3"] += int(cid in ranked[:3])
        if hit:
            boxes = truth[truth[:, 0] == first, 1:]
            corners = np.concatenate(
                (boxes[:, :2] - boxes[:, 2:] / 2, boxes[:, :2] + boxes[:, 2:] / 2),
                axis=1,
            )
            b = pred["best_boxes"][first]
            area = np.maximum(
                0, np.minimum(corners[:, 2:], b[2:]) - np.maximum(corners[:, :2], b[:2])
            ).prod(axis=1)
            iou = area / (
                boxes[:, 2:].prod(axis=1) + (b[2:] - b[:2]).prod() - area + 1e-9
            )
            totals["top1_iou50"] += int(iou.max() >= 0.5)
    totals["by_class"] = by_class
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("previous", type=Path)
    parser.add_argument("current", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = {
        name: ranking_metrics(model, args.dataset)
        for name, model in (("previous", args.previous), ("current", args.current))
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
