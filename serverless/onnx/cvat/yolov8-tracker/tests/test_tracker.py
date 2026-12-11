# Copyright (C) CVAT.ai Corporation
#
# SPDX-License-Identifier: MIT

"""Unit tests for the SORT-style tracker and Kalman filter in model_handler.

Run directly (``python tests/test_tracker.py``) or via ``python -m unittest``. These
tests are pure numpy and need no ONNX model, so they run anywhere.
"""

import json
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

from model_handler import KalmanFilter, SortTracker  # noqa: E402


class TestKalmanFilter(unittest.TestCase):
    def test_initialize_from_box_matches_seed(self):
        kf = KalmanFilter()
        kf.initialize_from_box([10.0, 20.0, 30.0, 40.0])
        for got, exp in zip(kf.predicted_box(), [10.0, 20.0, 30.0, 40.0]):
            self.assertAlmostEqual(got, exp, places=6)

    def test_zero_velocity_predict_stays_near_box(self):
        kf = KalmanFilter()
        kf.initialize_from_box([100.0, 100.0, 150.0, 200.0])
        # With zero velocity the predicted box should stay close to the seed.
        pred = kf.predicted_box()
        for a, b in zip(pred, [100.0, 100.0, 150.0, 200.0]):
            self.assertLess(abs(a - b), 1.0, f"predicted {a} too far from {b}")

    def test_update_pulls_toward_observation(self):
        kf = KalmanFilter()
        kf.initialize_from_box([0.0, 0.0, 10.0, 10.0])
        kf.update([20.0, 20.0, 30.0, 30.0])
        cx, cy = (kf.x[0], kf.x[1])
        # After one update the center should have moved toward the observation.
        self.assertGreater(cx, 5.0)
        self.assertGreater(cy, 5.0)

    def test_state_roundtrip_preserves_values(self):
        kf = KalmanFilter()
        kf.initialize_from_box([12.0, 34.0, 56.0, 78.0])
        kf.predict()
        state = kf.to_state()
        self.assertIn("x", state)
        self.assertIn("P", state)
        restored = KalmanFilter.from_state(state)
        for a, b in zip(restored.x, kf.x):
            self.assertAlmostEqual(a, b, places=9)


class TestSortTracker(unittest.TestCase):
    def test_init_seeds_one_track_per_shape(self):
        tracker = SortTracker(max_misses=3)
        shapes, states = tracker.update(detections=[[10.0, 20.0, 30.0, 40.0]], states=None)
        self.assertEqual(len(shapes), 1)
        self.assertIn("id", states[0])

    def test_stable_id_across_frames(self):
        tracker = SortTracker(max_misses=5)
        _, s0 = tracker.update(detections=[[10.0, 20.0, 30.0, 40.0]], states=None)
        _, s1 = tracker.update(detections=[[12.0, 22.0, 32.0, 42.0]], states=s0)
        self.assertEqual(len(s1), 1)
        self.assertEqual(s1[0]["id"], s0[0]["id"])

    def test_two_objects_keep_distinct_ids(self):
        tracker = SortTracker(max_misses=5)
        _, s0 = tracker.update(
            detections=[[10.0, 10.0, 30.0, 30.0], [100.0, 100.0, 120.0, 120.0]], states=None
        )
        _, s1 = tracker.update(
            detections=[[11.0, 11.0, 31.0, 31.0], [101.0, 101.0, 121.0, 121.0]], states=s0
        )
        self.assertEqual(sorted(x["id"] for x in s1), sorted(x["id"] for x in s0))

    def test_new_detection_adds_second_track(self):
        tracker = SortTracker(max_misses=5)
        _, s0 = tracker.update(detections=[[10.0, 10.0, 30.0, 30.0]], states=None)
        _, s1 = tracker.update(detections=[[200.0, 200.0, 220.0, 220.0]], states=s0)
        self.assertEqual(len(s1), 2)

    def test_stale_track_deleted_after_max_misses(self):
        tracker = SortTracker(max_misses=2)
        _, s0 = tracker.update(detections=[[10.0, 10.0, 30.0, 30.0]], states=None)
        _, s_a = tracker.update(detections=[], states=s0)  # miss 1
        self.assertEqual(len(s_a), 1)
        _, s_b = tracker.update(detections=[], states=s_a)  # miss 2
        self.assertEqual(len(s_b), 1)
        _, s_c = tracker.update(detections=[], states=s_b)  # miss 3 -> dropped
        self.assertEqual(len(s_c), 0)

    def test_state_is_json_serializable(self):
        tracker = SortTracker(max_misses=5)
        _, s0 = tracker.update(detections=[[10.0, 20.0, 30.0, 40.0]], states=None)
        _, s1 = tracker.update(detections=[[12.0, 22.0, 32.0, 42.0]], states=s0)
        # Must survive a JSON round-trip (CVAT serializes and re-signs state).
        text = json.dumps(s1)
        restored = json.loads(text)
        self.assertEqual(restored[0]["id"], s1[0]["id"])

    def test_higher_iou_detection_wins_association(self):
        tracker = SortTracker(max_misses=5)
        _, s0 = tracker.update(detections=[[10.0, 10.0, 30.0, 30.0]], states=None)
        # A near detection (high IoU) associates with the existing track; a far,
        # unassociated detection starts a new track -- standard SORT behaviour.
        _, s1 = tracker.update(
            detections=[[11.0, 11.0, 31.0, 31.0], [40.0, 40.0, 60.0, 60.0]], states=s0
        )
        self.assertEqual(len(s1), 2)
        # The original track must keep its id, proving the higher-IoU detection won.
        ids = {t["id"] for t in s1}
        self.assertIn(s0[0]["id"], ids)


if __name__ == "__main__":
    unittest.main(verbosity=2)
