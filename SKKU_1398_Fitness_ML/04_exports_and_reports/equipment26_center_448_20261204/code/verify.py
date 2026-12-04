"""Verify published model bytes and class numbering without private data."""
import hashlib
import json
from pathlib import Path

base = Path(__file__).resolve().parents[1] / "model"
classes = json.loads((base / "classes.json").read_text(encoding="utf-8"))
assert [row["yolo_id"] for row in classes] == list(range(26))
name = "equipment26_center_448.tflite"
manifest = json.loads((base / "checksums.json").read_text(encoding="utf-8"))[name]
blob = (base / name).read_bytes()
assert blob[4:8] == b"TFL3" and len(blob) == manifest["bytes"]
assert hashlib.sha256(blob).hexdigest() == manifest["sha256"]
print("OK", name, manifest["sha256"])
