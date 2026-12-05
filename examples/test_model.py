"""Run with python -m unittest discover -s examples."""
import hashlib
import json
import unittest

import numpy as np

from predict import LABELS, MODEL, SAMPLE, load_photo, suggestions


class ModelTest(unittest.TestCase):
    def setUp(self):
        self.labels = json.loads(LABELS.read_text(encoding="utf-8"))

    def test_bundle(self):
        for line in (MODEL.parent / "SHA256SUMS").read_text().splitlines():
            digest, name = line.split()
            self.assertEqual(hashlib.sha256((MODEL.parent / name).read_bytes()).hexdigest(), digest)
        self.assertEqual({x["center_id"] for x in self.labels}, set(range(1, 27)))

    def test_manual_selection(self):
        raw = {"class_scores": np.zeros(26), "best_boxes": np.zeros((26, 4))}
        self.assertEqual(suggestions(raw, self.labels),
                         {"requires_confirmation": True, "candidates": []})
        raw["class_scores"][20] = 0.25
        result = suggestions(raw, list(reversed(self.labels)))
        self.assertTrue(result["requires_confirmation"])
        self.assertEqual(result["candidates"][0]["center_id"], 22)

    def test_sample(self):
        from ai_edge_litert.interpreter import Interpreter
        engine = Interpreter(model_path=str(MODEL))
        run = engine.get_signature_runner("rank")
        result = suggestions(run(image=load_photo(SAMPLE)), self.labels)
        self.assertEqual(result["candidates"][0]["yolo_id"], 13)
        for h, w in [(240, 360), (360, 240)]:
            raw = run(image=np.zeros((1, h, w, 3), dtype=np.uint8))
            self.assertEqual(raw["class_scores"].shape, (26,))
            self.assertEqual(raw["best_boxes"].shape, (26, 4))
