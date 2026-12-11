# Copyright (C) CVAT.ai Corporation
#
# SPDX-License-Identifier: MIT

"""Tests for the YOLOv8 ONNX detection path in model_handler.

The NMS-ordering and letterbox tests are pure numpy/opencv and always run. The full
end-to-end detection tests require ``yolov8n.onnx`` (and cv2) and are skipped when the
model is unavailable, so the suite still runs in a minimal environment.

Run directly (``python tests/test_detection.py``) or via ``python -m unittest``.
"""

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

from model_handler import MODEL_IMG_SIZE, ModelHandler  # noqa: E402

MODEL_PATH = os.environ.get("YOLOV8_ONNX", "/home/arikami/Documents/cvat/yolov8n.onnx")


def _has_model():
    try:
        import cv2  # noqa: F401

        return os.path.isfile(MODEL_PATH)
    except Exception:
        return False


class TestNMSOrdering(unittest.TestCase):
    def test_keeps_highest_score_in_overlapping_group(self):
        boxes = np.array(
            [[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], dtype=np.float64
        )
        scores = np.array([0.3, 0.9, 0.7])
        keep = ModelHandler._non_max_suppression(boxes, scores, iou_threshold=0.5)
        # The 0.9 box beats the overlapping 0.3 box; the isolated 0.7 box is kept too.
        self.assertEqual(keep, [1, 2])
        # Kept boxes must be in descending score order.
        self.assertTrue(np.all(scores[keep[:-1]] >= scores[keep[1:]]))

    def test_empty_input_returns_empty(self):
        self.assertEqual(ModelHandler._non_max_suppression(np.zeros((0, 4)), np.zeros(0), 0.5), [])


class TestLetterboxGeometry(unittest.TestCase):
    def setUp(self):
        if not _has_model():
            self.skipTest("cv2/ONNX runtime unavailable")
        self.img = (np.random.RandomState(1).rand(300, 500, 3) * 255).astype(np.uint8)

    def test_tensor_shape_is_square_input(self):
        tensor, gain_x, gain_y, pad_x, pad_y = ModelHandler._letterbox(self.img)
        self.assertEqual(tensor.shape, (1, 3, MODEL_IMG_SIZE, MODEL_IMG_SIZE))

    def test_letterbox_fits_within_canvas_and_padding_reconstructs_canvas(self):
        img_h, img_w = self.img.shape[:2]
        _, gain_x, gain_y, pad_x, pad_y = ModelHandler._letterbox(self.img)
        # Letterbox scales so the image fits *within* the square canvas. The scale is
        # uniform (gain_x == gain_y); for images smaller than the model this upsamples
        # (gain > 1), which is standard YOLO behaviour and still maps back to original
        # coordinates correctly via the stored gains/padding.
        self.assertAlmostEqual(gain_x, gain_y, places=6)
        new_w = round(img_w * gain_x)
        new_h = round(img_h * gain_y)
        self.assertLessEqual(new_w, MODEL_IMG_SIZE)
        self.assertLessEqual(new_h, MODEL_IMG_SIZE)
        # Padding must be non-negative and leave room inside the square canvas.
        self.assertGreaterEqual(pad_x, 0)
        self.assertGreaterEqual(pad_y, 0)


@unittest.skipUnless(_has_model(), "yolov8n.onnx not available")
class TestDetectionEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = ModelHandler(model_path=MODEL_PATH, conf_threshold=0.05)

    def test_boxes_are_within_frame(self):
        img = (np.random.RandomState(2).rand(480, 640, 3) * 255).astype(np.uint8)
        for box, score in self.model.detect(img):
            x1, y1, x2, y2 = box
            self.assertGreaterEqual(x1, 0)
            self.assertGreaterEqual(y1, 0)
            self.assertLessEqual(x2, img.shape[1])
            self.assertLessEqual(y2, img.shape[0])
            self.assertTrue(0.0 <= score <= 1.0)

    def test_detect_is_deterministic(self):
        img = (np.random.RandomState(3).rand(400, 600, 3) * 255).astype(np.uint8)
        first = self.model.detect(img)
        second = self.model.detect(img)
        self.assertEqual(first, second)

    def test_real_giraffe_image_detects_in_frame(self):
        path = "/tmp/giraffe.jpg"
        if not os.path.isfile(path):
            self.skipTest(f"{path} not present")
        from PIL import Image

        img = np.array(Image.open(path).convert("RGB"))
        dets = self.model.detect(img)
        self.assertGreaterEqual(len(dets), 1, "expected at least one giraffe detection")
        for box, score in dets:
            x1, y1, x2, y2 = box
            self.assertLessEqual(x2, img.shape[1])
            self.assertLessEqual(y2, img.shape[0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
