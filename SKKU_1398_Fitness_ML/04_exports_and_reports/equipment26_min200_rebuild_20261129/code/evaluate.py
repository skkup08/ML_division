"""Evaluate a 26-class PyTorch detector against the restored test split."""
import argparse
import csv
import json
from pathlib import Path
import torch
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--run-dir', required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(6)
    m = YOLO(args.weights)
    metrics = m.val(data=str(args.data.resolve()), split='test', imgsz=640, batch=16, rect=True,
                    conf=0.001, iou=0.7, device='cpu', workers=2, plots=False, verbose=False,
                    project=args.run_dir, name='test')
    mapping = json.loads((Path(__file__).resolve().parents[1] / 'model' / 'class_mapping.json').read_text())
    dataset = args.data.parent
    counts = {}
    for split in ('train', 'val', 'test'):
        per_class = [0] * len(mapping)
        for file in (dataset / 'labels' / split).glob('*.txt'):
            for cid in {int(line.split()[0]) for line in file.read_text().splitlines() if line.strip()}:
                per_class[cid] += 1
        counts[split] = per_class
    rows = []
    for index, cid in enumerate(metrics.ap_class_index):
        cid = int(cid)
        p, r, ap50, ap_strict = (float(v) for v in metrics.class_result(index))
        rows.append(dict(id=cid, equipment=mapping[cid]['name_ko'], train=counts['train'][cid],
                         val=counts['val'][cid], test=counts['test'][cid], objects=int(metrics.nt_per_class[cid]),
                         precision=p, recall=r, ap50=ap50, ap50_95=ap_strict))
    assert len(rows) == 26
    with (args.output / 'per_class_26.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = dict(images=len(list((dataset / 'images' / 'test').glob('*'))),
                   objects=int(sum(metrics.nt_per_class)), classes=len(rows),
                   precision=float(metrics.box.mp), recall=float(metrics.box.mr),
                   mAP50=float(metrics.box.map50), mAP50_95=float(metrics.box.map))
    (args.output / 'test.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
