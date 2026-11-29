"""Flag extremely similar training and evaluation images under quarter turns and reflections."""

import argparse
import csv
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps


def thumbnail(path):
    with Image.open(path) as src:
        frame = (
            ImageOps.exif_transpose(src)
            .convert("L")
            .resize((48, 48), Image.Resampling.BILINEAR)
        )
    return np.asarray(frame, dtype=np.uint8)


def phash(im):
    coef = cv2.dct(np.float32(im))[:8, :8].flatten()[1:]
    return np.packbits(coef > np.median(coef))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    train = sorted((args.dataset / "images/train").iterdir())
    thumbs = np.stack([thumbnail(path) for path in train])
    codes = np.stack([phash(im) for im in thumbs])
    count = np.array([v.bit_count() for v in range(256)], dtype=np.uint8)
    rows = []
    for split in ("val", "test"):
        for path in sorted((args.dataset / "images" / split).iterdir()):
            image = thumbnail(path)
            best = None
            for reflected in (False, True):
                for turn in range(4):
                    view = np.rot90(np.fliplr(image) if reflected else image, turn)
                    distances = count[np.bitwise_xor(codes, phash(view))].sum(axis=1)
                    for i in np.flatnonzero(distances <= 5):
                        v = view.astype(np.float32)
                        t = thumbs[i].astype(np.float32)
                        mae = float(np.abs(t - v).mean())
                        if mae > 4 or min(v.std(), t.std()) < 15:
                            continue
                        corr = float(np.corrcoef(v.ravel(), t.ravel())[0, 1])
                        if corr < 0.985:
                            continue
                        if best is None or mae < best[0]:
                            best = (mae, corr, i, turn, reflected)
            if best is not None:
                mae, corr, i, turn, reflected = best
                rows.append(
                    [
                        split,
                        path.name,
                        train[i].name,
                        turn * 90,
                        int(reflected),
                        float(mae),
                        corr,
                    ]
                )
    with args.output.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "split",
                "evaluation_file",
                "training_file",
                "ccw_degrees_after_reflection",
                "reflected",
                "mean_abs_difference_0_255",
                "grayscale_correlation",
            ]
        )
        w.writerows(rows)
    print(Counter(r[0] for r in rows))


if __name__ == "__main__":
    main()
