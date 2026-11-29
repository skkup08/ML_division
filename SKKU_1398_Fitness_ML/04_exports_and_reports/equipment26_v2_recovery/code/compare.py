"""Compare related detector checkpoints on the fixed split. The recovery model is selected on validation only."""

import argparse
import csv
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from orientations import consensus_views, four_views
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.utils.metrics import box_iou

FOCUS = [4, 6, 20, 21, 24]


class AuditValidator(DetectionValidator):
    rotated = False

    def preprocess(self, batch):
        prepared = super().preprocess(batch)
        if self.rotated:
            self.images = prepared["img"]
        return prepared

    def postprocess(self, preds):
        if self.rotated:
            combine = consensus_views if self.rotated == "consensus" else four_views
            preds = combine(self.detector, self.images, first=preds)
        return super().postprocess(preds)

    def init_metrics(self, model):
        self.detector = model
        super().init_metrics(model)
        self.object_rows = []
        self.counts = {category: [0, 0] for category in range(len(self.names))}

    def update_metrics(self, preds, batch):
        super().update_metrics(preds, batch)
        for idx, pred in enumerate(preds):
            item = self._prepare_batch(idx, batch)
            truth = item["cls"].int().tolist()
            overlaps = box_iou(item["bboxes"], pred["bboxes"])
            matches = self._process_batch(pred, item)["tp"][:, 0]
            for category, score, hit in zip(
                pred["cls"].int().tolist(), pred["conf"].tolist(), matches
            ):
                if score >= 0.25:
                    self.counts[category][0 if hit else 1] += 1
            for category, group in zip(truth, overlaps):
                valid = torch.where(group >= 0.5)[0]
                same = valid[pred["cls"][valid] == category]
                best = valid[pred["conf"][valid].argmax()] if len(valid) else None
                self.object_rows.append(
                    {
                        "image": Path(item["im_file"]).name,
                        "category": category,
                        "top_class": int(pred["cls"][best])
                        if best is not None
                        else None,
                        "top_iou": float(group[best]) if best is not None else None,
                        "top_score": float(pred["conf"][best])
                        if best is not None
                        else 0.0,
                        "correct_score": float(pred["conf"][same].max())
                        if len(same)
                        else 0.0,
                    }
                )


def evaluate(path, data, split, out, name, rotated=False, imgsz=640):
    out.mkdir(exist_ok=True, parents=True)
    run = YOLO(path)
    # Keep the instance so the diagnostic rows use exactly the same batches and NMS as the AP calculation.
    captured = {}

    def factory(*args, **kwargs):
        captured["validator"] = AuditValidator(*args, **kwargs)
        captured["validator"].rotated = rotated
        return captured["validator"]

    run.add_callback("on_val_start", lambda validator: torch.set_num_threads(3))
    metrics = run.val(
        validator=factory,
        data=str(data.resolve()),
        split=split,
        imgsz=imgsz,
        batch=16,
        conf=0.001,
        iou=0.7,
        rect=True,
        device="cpu",
        workers=1,
        verbose=False,
        plots=False,
        project=str((out / "runs").resolve()),
        name=f"{split}_{name}",
    )
    audit = captured["validator"]
    classes = {}
    for i, cls in enumerate(metrics.ap_class_index):
        cls = int(cls)
        p, r, ap50, strict = map(float, metrics.class_result(i))
        tp, fp = audit.counts[cls]
        classes[str(cls)] = {
            "precision": p,
            "recall": r,
            "ap50": ap50,
            "ap50_95": strict,
            "objects": int(metrics.nt_per_class[cls]),
            "tp_at_025": tp,
            "fp_at_025": fp,
        }
    assert len(classes) == 26
    report = {
        "name": name,
        "split": split,
        "mAP50": float(metrics.box.map50),
        "mAP50_95": float(metrics.box.map),
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "classes": classes,
        "focus_ap50": float(np.mean([classes[str(i)]["ap50"] for i in FOCUS])),
        "objects": audit.object_rows,
    }
    (out / f"{split}_{name}.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def midpoint(first, second, output):
    a, b = YOLO(first), YOLO(second)
    old = a.model.float().state_dict()
    new = b.model.float().state_dict()
    if list(old) != list(new) or a.names != b.names:
        raise ValueError("Checkpoint architecture or class order differs")
    with torch.no_grad():
        for key, target in new.items():
            if target.is_floating_point():
                target.lerp_(old[key], 0.5)
    # Save an inference-only native Ultralytics checkpoint.
    torch.save(
        {
            "model": deepcopy(b.model).half().cpu(),
            "train_args": {"task": "detect", "imgsz": 640},
            "epoch": -1,
            "optimizer": None,
            "ema": None,
        },
        output,
    )


def select(out, names):
    reports = {n: json.loads((out / f"val_{n}.json").read_text()) for n in names}
    control = reports["v2"]
    eligible = [
        n
        for n in names
        if reports[n]["mAP50"] >= control["mAP50"] - 0.005
        and reports[n]["mAP50_95"] >= control["mAP50_95"] - 0.005
    ]
    # The focus set and both guardrails are fixed before examining the candidate test outputs.
    winner = max(
        eligible,
        key=lambda n: (
            reports[n]["focus_ap50"],
            reports[n]["mAP50"],
            reports[n]["mAP50_95"],
        ),
    )
    with (out / "validation_selection.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "candidate",
                "validation_mAP50",
                "validation_mAP50_95",
                "focus5_AP50",
                "eligible",
                "selected",
            ]
        )
        for n, m in reports.items():
            writer.writerow(
                [
                    n,
                    m["mAP50"],
                    m["mAP50_95"],
                    m["focus_ap50"],
                    int(n in eligible),
                    int(n == winner),
                ]
            )
    (out / "selected.txt").write_text(winner + "\n")
    print("Selected on validation:", winner)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["evaluate", "midpoint", "select"])
    p.add_argument("--data", type=Path)
    p.add_argument("--split", choices=["val", "test"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--name")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--rotated", action="store_true")
    p.add_argument("--consensus", action="store_true")
    p.add_argument("inputs", nargs="*")
    args = p.parse_intermixed_args()
    torch.set_num_threads(3)
    if args.action == "evaluate":
        evaluate(
            args.inputs[0],
            args.data,
            args.split,
            args.out,
            args.name,
            "consensus" if args.consensus else args.rotated,
            args.imgsz,
        )
    elif args.action == "midpoint":
        midpoint(*args.inputs, args.out)
    else:
        select(args.out, args.inputs)


if __name__ == "__main__":
    main()
