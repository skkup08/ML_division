"""Compare the CPU cost of complete TFLite rank calls with the same input."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from ai_edge_litert.interpreter import Interpreter
from PIL import Image, ImageOps


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("old")
    p.add_argument("new")
    p.add_argument("photo", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    with Image.open(args.photo) as src:
        img = np.asarray(ImageOps.exif_transpose(src).convert("RGB"), dtype=np.uint8)[
            None
        ]
    engines = [
        Interpreter(model_path=path, num_threads=2) for path in (args.old, args.new)
    ]
    runs = [engine.get_signature_runner("rank") for engine in engines]
    for run in runs:
        for _ in range(2):
            run(image=img)
    times = [[], []]
    for i in range(9):
        for k in (0, 1) if i % 2 == 0 else (1, 0):
            start = time.perf_counter()
            runs[k](image=img)
            times[k].append(1000 * (time.perf_counter() - start))
    ms = [float(np.median(t)) for t in times]
    args.output.write_text(
        json.dumps(
            {
                "threads": 2,
                "repetitions": 9,
                "shape": list(img.shape),
                "prior_median_ms": ms[0],
                "new_median_ms": ms[1],
                "ratio": ms[1] / ms[0],
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
