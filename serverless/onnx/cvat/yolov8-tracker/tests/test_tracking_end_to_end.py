# Copyright (C) CVAT.ai Corporation
#
# SPDX-License-Identifier: MIT

"""End-to-end tracking tests for the YOLOv8 + SORT handler.

Unlike ``test_tracker.py`` (pure-numpy unit tests of the tracker) and
``test_detection.py`` (pure-numpy NMS/letterbox), these exercise the full
``detect -> infer -> track -> state serialization`` pipeline against the real
``yolov8n.onnx`` model, so they require ``cv2`` and the ONNX file. They skip gracefully
when either is unavailable or when a frame yields no detections (there is nothing to
track).

The initialising frame mirrors CVAT: it receives shapes (here derived from a detection)
and seeds tracks; subsequent frames re-detect and associate against the prior states.

Run directly (``python tests/test_tracking_end_to_end.py``) or via ``python -m unittest``.
"""

import json
import os
import pathlib
import sys
import unittest

# model_handler.py lives in the sibling ``nuclio`` package. Walk up from this test file
# and, at each level, also check a ``nuclio`` subdirectory so the import works regardless
# of how deeply the tests are nested.
_test_file = pathlib.Path(__file__).resolve()
for _parent in [_test_file.parent, *_test_file.parents]:
    for _candidate in (_parent, _parent / "nuclio"):
        if (_candidate / "model_handler.py").is_file():
            sys.path.insert(0, str(_candidate))
            break
    else:
        continue
    break
else:  # pragma: no cover - fallback for unexpected layouts
    sys.path.insert(0, str(_test_file.parent))

import numpy as np  # noqa: E402

from model_handler import ModelHandler  # noqa: E402

MODEL_PATH = os.environ.get("YOLOV8_ONNX", "/home/arikami/Documents/cvat/yolov8n.onnx")


def _has_model():
    try:
        import cv2  # noqa: F401

        return os.path.isfile(MODEL_PATH)
    except Exception:
        return False


@unittest.skipUnless(_has_model(), "yolov8n.onnx not available")
class TestTrackingEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = ModelHandler(model_path=MODEL_PATH, conf_threshold=0.3)

    def _load_image(self, seed=11):
        """Return a giraffe image: the real photo when present, else synthetic noise."""
        path = "/tmp/giraffe.jpg"
        if os.path.isfile(path):
            from PIL import Image

            return np.array(Image.open(path).convert("RGB"))
        return (np.random.RandomState(seed).rand(480, 640, 3) * 255).astype(np.uint8)

    def _assert_in_bounds(self, shapes, h, w):
        for box in shapes:
            x1, y1, x2, y2 = box
            self.assertGreaterEqual(x1, 0.0)
            self.assertLessEqual(x1, x2)
            self.assertLessEqual(x2, float(w))
            self.assertGreaterEqual(y1, 0.0)
            self.assertLessEqual(y1, y2)
            self.assertLessEqual(y2, float(h))

    def test_contract_is_serialisable(self):
        # The handler must always return a (shapes, states) pair CVAT can JSON-serialise,
        # regardless of whether any giraffe is detected.
        img = self._load_image(7)
        h, w = img.shape[:2]

        # Initialising frame mirrors CVAT: it receives shapes (here derived from a detection).
        dets = self.model.detect(img)
        shapes0 = [d[0] for d in dets] if dets else []
        init_shapes, init_states = self.model.infer(img, shapes0, None)
        self.assertIsInstance(init_shapes, list)
        self.assertIsInstance(init_states, list)
        json.dumps({"shapes": init_shapes, "states": init_states})

        # Continuing frame: the handler re-detects and associates against the prior states.
        cont_shapes, continuing_states = self.model.infer(img, None, init_states)
        self.assertIsInstance(cont_shapes, list)
        self.assertIsInstance(continuing_states, list)
        self.assertEqual(len(cont_shapes), len(continuing_states))
        self._assert_in_bounds(cont_shapes, h, w)
        json.dumps({"shapes": cont_shapes, "states": continuing_states})

    def test_ids_stable_across_identical_frames(self):
        # Identical input -> identical detections (detect is deterministic) -> the same
        # tracks should be associated with a stable ID multiset across frames.
        img = self._load_image(11)
        h, w = img.shape[:2]

        dets = self.model.detect(img)
        if not dets:
            self.skipTest("no giraffe detections to seed tracks")
        init_shapes, states = self.model.infer(img, [d[0] for d in dets], None)
        ids_frame0 = sorted(s["id"] for s in states)

        persisted = states
        for _ in range(3):
            shapes, states = self.model.infer(img, None, persisted)
            # Same detections each frame: same track count and the same ID multiset.
            self.assertEqual(len(shapes), len(states))
            self.assertEqual(sorted(s["id"] for s in states), ids_frame0)
            self._assert_in_bounds(shapes, h, w)
            # States must survive a JSON round-trip (CVAT re-signs them between frames).
            restored = json.loads(json.dumps({"shapes": shapes, "states": states}))
            self.assertEqual(sorted(s["id"] for s in restored["states"]), ids_frame0)
            persisted = states

    def test_state_survives_json_roundtrip(self):
        # Even with zero detections the returned state list must be JSON round-trippable.
        img = self._load_image(99)
        _, states = self.model.infer(img, [], None)
        restored = json.loads(json.dumps(states))
        self.assertEqual(restored, states)


if __name__ == "__main__":
    unittest.main(verbosity=2)
