"""Fine-tune on a deterministic training-only subset with more original examples for easily confused machines."""

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO


def prepare(data, out, sources):
    definition = yaml.safe_load(data.read_text())
    root = Path(definition.get("path", data.parent))
    if not root.is_absolute():
        root = (data.parent / root).resolve()
    images = {p.stem: p for p in (root / definition["train"]).iterdir() if p.is_file()}
    pools = defaultdict(list)
    for label in sorted((root / "labels/train").glob("*.txt")):
        for cls in {
            int(line.split()[0])
            for line in label.read_text().splitlines()
            if line.strip()
        }:
            pools[(cls, label.stem.startswith("add_"))].append(images[label.stem])
    rng = random.Random(1398)
    focus = {4, 6, 20, 21, 24}
    neighbors = {5, 7, 8, 16, 17, 22, 23}
    chosen = set()
    for (cls, added), pool in sorted(pools.items()):
        cap = 16 if added else (68 if cls in focus else 40 if cls in neighbors else 16)
        chosen.update(rng.sample(pool, min(len(pool), cap)))
    files = sorted(chosen)
    (out / "train.txt").write_text("".join(f"{p.resolve()}\n" for p in files))
    definition.update(path=str(root), train=str((out / "train.txt").resolve()))
    cfg = out / "data.yaml"
    cfg.write_text(yaml.safe_dump(definition, allow_unicode=True))
    with sources.open(encoding="utf-8-sig") as stream:
        november_additions = {row["filename"] for row in csv.DictReader(stream)}
    additions_used = sum(f.name in november_additions for f in files)
    stats = {
        "unique_training_images": len(files),
        "original_images": len(files) - additions_used,
        "november_additional_images": additions_used,
        "seed": 1398,
    }
    (out / "subset.json").write_text(json.dumps(stats, indent=2) + "\n")
    return cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument(
        "--sources", type=Path, required=True, help="November additions/sources.csv"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    cfg = prepare(args.data.resolve(), out, args.sources)
    torch.set_num_threads(5)
    YOLO(args.weights).train(
        data=str(cfg),
        epochs=4,
        imgsz=512,
        batch=12,
        freeze=23,
        optimizer="AdamW",
        lr0=0.00010,
        lrf=0.20,
        warmup_epochs=0.5,
        weight_decay=0.0005,
        warmup_bias_lr=0.0001,
        mosaic=0.0,
        translate=0.04,
        scale=0.12,
        fliplr=0.5,
        workers=2,
        device=args.device,
        amp=False,
        seed=1398,
        deterministic=True,
        plots=False,
        cache=False,
        project=str(out),
        name="fit",
        verbose=False,
    )


if __name__ == "__main__":
    main()
