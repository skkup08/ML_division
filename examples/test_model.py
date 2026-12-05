"""Run with python -m unittest discover -s examples."""
from argparse import Namespace
import hashlib
import json
import unittest

import numpy as np

from predict import LABELS, MODEL, SAMPLE, load_photo, predict, recognize, suggestions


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
        self.assertEqual(suggestions(raw, self.labels)["state"], "RETRY")
        raw["best_boxes"][20] = [0, 0, 1, 1]
        raw["class_scores"][20] = 0.25
        result = suggestions(raw, list(reversed(self.labels)))
        self.assertTrue(result["requires_confirmation"])
        self.assertEqual(result["candidates"][0]["center_id"], 22)

    def test_require_one_photo_and_explicit_target(self):
        self.assertEqual(predict(Namespace(photo=["a", "b"]))["state"], "CHOOSE_PHOTO")
        image = np.zeros((2, 12, 20, 3), np.uint8)
        self.assertEqual(recognize(None, image, self.labels, single=True)["state"],
                         "CHOOSE_PHOTO")
        # Even identical machines cannot trigger inference before target selection.
        result = recognize(None, image[:1], self.labels)
        self.assertEqual((result["state"], result["candidates"]), ("CHOOSE_TARGET", []))

    def test_check_locations_before_top_k(self):
        raw = {"class_scores": np.zeros(26), "best_boxes": np.zeros((26, 4))}
        raw["class_scores"][:4] = [.99, .9, .8, .25]
        raw["best_boxes"][:3] = [0, 0, .4, 1]
        raw["best_boxes"][3] = [.6, 0, 1, 1]
        result = suggestions(raw, self.labels, top_k=1)
        self.assertEqual((result["state"], result["candidates"]), ("CHOOSE_REGION", []))
        self.assertEqual(len(result["boxes_xyxy"]), 4)
        raw["best_boxes"][3] = raw["best_boxes"][0]
        result = suggestions(raw, self.labels)
        self.assertEqual(result["state"], "CHOOSE_NAME")
        self.assertEqual(result["candidate_count"], 4)
        self.assertEqual(len(result["candidates"]), 3)

    def test_rerun_and_map_back_to_photo(self):
        image = np.arange(12*20*3, dtype=np.uint8).reshape(1, 12, 20, 3)
        def infer(**kw):
            np.testing.assert_array_equal(kw["image"], image[:, 3:9, 10:20, :])
            scores = np.zeros(26)
            scores[20] = .9
            return {"class_scores": scores, "best_boxes": np.tile([.2,0,.8,1], (26,1))}
        result = recognize(infer, image, self.labels, region=[.51, .25, 1, .75])
        self.assertEqual(result["state"], "CHECK")
        self.assertEqual(result["candidates"][0]["box_xyxy"], [.6, .25, .9, .75])
        self.assertTrue(result["requires_confirmation"])

    def test_invalid_region(self):
        image = np.zeros((1, 12, 20, 3), np.uint8)
        for rect in ([0,0,0,1], [0,0,.001,1], [0,0,2,1], [0,0,np.nan,1]):
            with self.assertRaises(ValueError):
                recognize(None, image, self.labels, region=rect)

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
