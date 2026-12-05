import json
import sys
from pathlib import Path

import numpy as np
import torch
from orientations import consensus_views, four_views
from ultralytics import YOLO

weights, inputs, out = map(Path, sys.argv[1:4])
views = sys.argv[4]
torch.set_num_threads(4)
model = YOLO(weights).model.float().fuse().eval()
head = model.model[-1]
head.export = True
head.format = "onnx"
head.dynamic = False
cases = json.loads((inputs / "cases.json").read_text())
with torch.inference_mode():
    for i, case in enumerate(cases):
        with np.load(inputs / f"{i:02d}.npz") as d:
            x = torch.from_numpy(d["padded"]).permute(0, 3, 1, 2).float() / 255
            out_pt = (
                consensus_views(model, x)
                if views == "consensus"
                else (four_views(model, x) if views == "4" else model(x))
            )
            if isinstance(out_pt, (list, tuple)):
                out_pt = out_pt[0]
            raw = out_pt[0].numpy()
            scores = raw[4:].max(axis=1)
            k = int(np.argmax(scores))
            q = int(np.argmax(d["scores"]))
            j = raw[4 + k].argmax()
            xywh = raw[:4, j]
            box = np.clip(
                np.concatenate(
                    (
                        (xywh[:2] - xywh[2:] / 2 - d["shift"]) / d["scale"],
                        (xywh[:2] + xywh[2:] / 2 - d["shift"]) / d["scale"],
                    )
                ),
                0,
                1,
            )
            case.update(
                pytorch_top1=k,
                tflite_top1=q,
                score_error=float(np.max(np.abs(scores - d["scores"]))),
                top_box_error=float(np.max(np.abs(box - d["boxes"][k]))),
            )
summary = {
    "cases": len(cases),
    "matched": sum(row["pytorch_top1"] == row["tflite_top1"] for row in cases),
    "max_score_error": max(row["score_error"] for row in cases),
    "max_top_box_error": max(row["top_box_error"] for row in cases),
    "samples": cases,
}
out.write_text(json.dumps(summary, indent=2) + "\n")
print({k: v for k, v in summary.items() if k != "samples"})
if (
    summary["matched"] != len(cases)
    or summary["max_score_error"] > 0.001
    or summary["max_top_box_error"] > 0.001
):
    raise SystemExit("Conversion verification failed")
