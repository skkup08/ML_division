"""AI Gym v4. Run without arguments to try the bundled photo."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "model" / "equipment26_v4_selective_448.tflite"
LABELS = ROOT / "model" / "classes.json"
SAMPLE = ROOT / "examples" / "photo.jpg"


def load_photo(path):
    with Image.open(path) as photo:
        rgb = ImageOps.exif_transpose(photo).convert("RGB")
        return np.asarray(rgb, dtype=np.uint8)[None, ...]


def suggestions(raw, labels, top_k=3, min_score=0.25):
    if not (1 <= top_k <= 26 and 0 <= min_score <= 1):
        raise ValueError("top_k must be 1..26 and min_score must be 0..1")
    scores, boxes = raw["class_scores"], raw["best_boxes"]
    if scores.shape != (26,) or boxes.shape != (26, 4):
        raise ValueError("Unexpected model output shape")
    by_id = {label["yolo_id"]: label for label in labels}
    if set(by_id) != set(range(26)) or len(labels) != 26:
        raise ValueError("Use the classes.json bundled with the model")
    candidates = []
    for i in np.argsort(-scores, kind="stable")[:top_k]:
        if scores[i] < min_score:
            break
        label = by_id[int(i)]
        candidates.append({
            "yolo_id": int(i),
            "center_id": label["center_id"],
            "name_ko": label["name_ko"],
            "score": round(float(scores[i]), 4),
            "box_xyxy": [round(float(v), 4) for v in boxes[i]],
        })
    return {"requires_confirmation": True, "candidates": candidates}


def main():
    parser = argparse.ArgumentParser(description="사진에서 운동기구 후보 찾기")
    parser.add_argument("photo", nargs="?", type=Path, default=SAMPLE)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--min-score", type=float, default=0.25)
    args = parser.parse_args()
    from ai_edge_litert.interpreter import Interpreter

    engine = Interpreter(model_path=str(MODEL))
    run = engine.get_signature_runner("rank")
    raw = run(image=load_photo(args.photo))
    labels = json.loads(LABELS.read_text(encoding="utf-8"))
    print(json.dumps(suggestions(raw, labels, args.top_k, args.min_score),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
