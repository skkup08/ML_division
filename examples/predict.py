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


MESSAGES = {
    "CHOOSE_PHOTO": "사진 한 장을 선택해 주세요.",
    "CHOOSE_TARGET": "기구 한 대만 보이면 --single, 여러 대면 --select 또는 --region으로 한 대를 골라 주세요.",
    "CHOOSE_REGION": "후보 위치가 달라요. 원하는 기구 한 대의 영역을 다시 골라 주세요.",
    "CHOOSE_NAME": "같은 위치에 이름 후보가 여럿이에요. 이름을 직접 골라 주세요.",
    "CHECK": "상자가 원하는 기구를 가리키고 이름도 맞는지 확인해 주세요.",
    "RETRY": "영역을 다시 고르거나 기구 목록에서 직접 선택해 주세요.",
}


def response(state, candidates=None, **extra):
    return {"state": state, "message": MESSAGES[state],
            "requires_confirmation": True, "candidates": candidates or [], **extra}


def overlap(a, b):
    """Heuristic for similar locations. Never use it to count machines."""
    sides = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]))
    shared = sides.prod()
    union = (a[2:] - a[:2]).prod() + (b[2:] - b[:2]).prod() - shared
    return shared >= 0.55 * union


def suggestions(raw, labels, top_k=3, min_score=0.25):
    """Postprocess AFTER the user has selected a target. Entry point: recognize."""
    if not (1 <= top_k <= 26 and 0 <= min_score <= 1):
        raise ValueError("top_k must be 1..26 and min_score must be 0..1")
    scores, boxes = raw["class_scores"], raw["best_boxes"]
    if scores.shape != (26,) or boxes.shape != (26, 4):
        raise ValueError("Unexpected model output shape")
    by_id = {label["yolo_id"]: label for label in labels}
    if set(by_id) != set(range(26)) or len(labels) != 26:
        raise ValueError("Use the classes.json bundled with the model")
    if not np.isfinite(scores).all() or not np.isfinite(boxes).all():
        return response("RETRY")
    ids = [int(i) for i in np.argsort(-scores, kind="stable")
           if scores[i] > 0 and scores[i] >= min_score]
    if not ids or any(np.any(boxes[i, 2:] <= boxes[i, :2]) for i in ids):
        return response("RETRY")

    def coords(i):
        return [round(float(v), 4) for v in boxes[i]]

    # Check all pairs before truncation. A large third box cannot join two targets.
    if any(not overlap(boxes[i], boxes[j])
           for n, i in enumerate(ids) for j in ids[:n]):
        return response("CHOOSE_REGION", boxes_xyxy=[coords(i) for i in ids])
    candidates = [{
        "yolo_id": i,
        "center_id": by_id[i]["center_id"],
        "name_ko": by_id[i]["name_ko"],
        "score": round(float(scores[i]), 4),
        "box_xyxy": coords(i),
    } for i in ids[:top_k]]
    return response("CHOOSE_NAME" if len(ids) > 1 else "CHECK", candidates,
                    candidate_count=len(ids))


def recognize(run, image, labels, *, single=False, region=None, **options):
    """One EXIF-corrected RGB batch. No inference before target selection."""
    if image.ndim != 4 or image.shape[-1] != 3 or image.dtype != np.uint8:
        raise ValueError("Expected [1,H,W,3] uint8 RGB")
    if len(image) != 1:
        return response("CHOOSE_PHOTO")
    if region is None and not single:
        return response("CHOOSE_TARGET")
    if single and region is not None:
        raise ValueError("Choose single or region")
    h, w = image.shape[1:3]
    rect = np.array([0, 0, 1, 1] if region is None else region, dtype=float)
    if rect.shape != (4,) or not np.all((rect >= 0) & (rect <= 1)):
        raise ValueError("Expected four region coordinates in [0,1]")
    l, t, r, b = np.rint(rect * [w, h, w, h]).astype(int)
    if r <= l or b <= t:
        raise ValueError("Region must have positive width and height in pixels")
    raw = run(image=np.ascontiguousarray(image[:, t:b, l:r, :]))
    boxes = np.asarray(raw["best_boxes"], dtype=float)
    if not np.isfinite(boxes).all():
        return response("RETRY")
    # Map back using the actual pixel boundaries, including rounding.
    boxes = (np.clip(boxes, 0, 1) * [r-l, b-t, r-l, b-t] +
             [l, t, l, t]) / [w, h, w, h]
    return suggestions(dict(raw, best_boxes=boxes), labels, **options)


def choose_region(image):
    """Optional desktop example. Drag in either direction, Escape to cancel."""
    try:
        import tkinter as tk
        from PIL import ImageTk
    except ImportError as exc:
        raise ValueError("Tk를 설치하거나 --region으로 영역을 입력해 주세요.") from exc
    try:
        window = tk.Tk()
    except tk.TclError as exc:
        raise ValueError("창을 열 수 없습니다. --region으로 영역을 입력해 주세요.") from exc
    window.title("기구 한 대를 드래그해 선택")
    photo = Image.fromarray(image[0])
    photo.thumbnail((int(window.winfo_screenwidth() * .85),
                     int(window.winfo_screenheight() * .75)))
    w, h = photo.size
    canvas = tk.Canvas(window, width=w, height=h, highlightthickness=0)
    canvas.pack()
    preview = ImageTk.PhotoImage(photo)
    canvas.create_image(0, 0, anchor="nw", image=preview)
    frame = canvas.create_rectangle(0, 0, 0, 0, outline="#00ffcc", width=3)
    start = None
    region = None

    def press(event):
        nonlocal start
        start = (event.x, event.y)

    def move(event):
        if start is not None:
            canvas.coords(frame, *start, event.x, event.y)

    def release(event):
        nonlocal region
        if start is None:
            return
        x, y = start
        l, r = sorted((x, max(0, min(w, event.x))))
        t, b = sorted((y, max(0, min(h, event.y))))
        if l < r and t < b:
            region = (l/w, t/h, r/w, b/h)
            window.destroy()

    canvas.bind("<Button-1>", press)
    canvas.bind("<B1-Motion>", move)
    canvas.bind("<ButtonRelease-1>", release)
    window.bind("<Escape>", lambda event: window.destroy())
    window.mainloop()
    return region


def predict(args):
    if len(args.photo) > 1:
        return response("CHOOSE_PHOTO")
    # Only the bundled example has a preselected target.
    single = args.single or (not args.photo and not args.select and args.region is None)
    if not single and not args.select and args.region is None:
        return response("CHOOSE_TARGET")
    image = load_photo(args.photo[0] if args.photo else SAMPLE)
    region = choose_region(image) if args.select else args.region
    if args.select and region is None:
        return response("CHOOSE_TARGET")
    from ai_edge_litert.interpreter import Interpreter

    engine = Interpreter(model_path=str(args.model))
    labels = json.loads(LABELS.read_text(encoding="utf-8"))
    return recognize(engine.get_signature_runner("rank"), image, labels,
                     single=single, region=region, top_k=args.top_k,
                     min_score=args.min_score)


def main():
    parser = argparse.ArgumentParser(description="사진에서 운동기구 후보 찾기")
    parser.add_argument("photo", nargs="*", type=Path)
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--single", action="store_true", help="기구 한 대만 보임을 확인")
    target.add_argument("--select", action="store_true", help="사진에서 기구 한 대를 드래그")
    target.add_argument("--region", nargs=4, type=float, metavar=("L", "T", "R", "B"))
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--min-score", type=float, default=0.25)
    args = parser.parse_args()
    try:
        result = predict(args)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
