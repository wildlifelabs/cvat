# Copyright (C) CVAT.ai Corporation
#
# SPDX-License-Identifier: MIT

"""Model handler for the CPU YOLOv8 + SORT giraffe tracker.

This module bundles two self-contained pieces:

* :class:`YOLOv8Detector` -- a tiny ONNX-Runtime wrapper that runs
  ``yolov8n.onnx`` on the CPU, decodes the raw ``[1, 84, 8400]`` model output
  (center-x/center-y/width/height + 80 COCO class scores) into image-pixel
  bounding boxes and keeps only giraffe detections after confidence/NMS filtering
  and un-letterboxing.

* :class:`SortTracker` -- a dependency-free, SORT-style multi-object tracker built
  on an 8-state Kalman filter and IoU data association. It owns the per-frame track
  lifecycle (new-track creation, stale-track deletion) and knows how to serialise its
  state to / from plain JSON-friendly structures so that CVAT can re-sign it between
  frames.

The design mirrors the existing ``serverless`` examples (a single ``ModelHandler``
class loaded in ``init_context``), but unlike the per-object TransT appearance
tracker, detection and association are performed over the *whole* frame at once,
which is what makes a detector-driven tracker possible on CPU.
"""

from __future__ import annotations

import json

import cv2
import numpy as np
import onnxruntime as ort

# COCO class id for "giraffe". YOLOv8 is trained on the 80 COCO categories, so this
# index lines up with the label ids declared in function.yaml.
GIRAFFE_CLASS_ID = 23

# Inference image size expected by yolov8n (also the ONNX input dimension).
MODEL_IMG_SIZE = 640


def _box_to_xywh(box: np.ndarray) -> tuple[float, float, float, float]:
    """Convert an ``[x1, y1, x2, y2]`` box to ``(cx, cy, w, h)``."""
    x1, y1, x2, y2 = box
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0, x2 - x1, y2 - y1


def _xywh_to_box(cx: float, cy: float, w: float, h: float) -> list[float]:
    """Convert ``(cx, cy, w, h)`` back to an ``[x1, y1, x2, y2]`` box."""
    return [cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0]


class KalmanFilter:
    """A compact SORT-style linear Kalman filter for a bounding-box track.

    The state vector is ``[cx, cy, aspect_ratio, height, vx, vy, var, vh]`` and the
    measurement is the observed ``[cx, cy, aspect_ratio, height]`` of a box. Only the
    position/size components are observable; velocities are inferred by the filter,
    which is what lets predictions bridge short occlusions.

    The matrix constants follow the widely used SORT implementation and are kept as
    tunable module-level values. The predict/update math itself is standard and does
    not depend on the exact constant choices.
    """

    dt = 1.0

    def __init__(self) -> None:
        self.x = np.zeros(8, dtype=np.float64)  # state [cx, cy, ar, h, vx, vy, var, vh]
        self.P = np.eye(8, dtype=np.float64) * 10.0  # state covariance
        self.Q = np.eye(8, dtype=np.float64) * 1e-2  # process noise
        self.R = np.eye(4, dtype=np.float64) * 0.5  # measurement noise

        self.F = np.array(
            [
                [1, 0, 0, 0, self.dt, 0, 0, 0],
                [0, 1, 0, 0, 0, self.dt, 0, 0],
                [0, 0, 1, 0, 0, 0, self.dt, 0],
                [0, 0, 0, 1, 0, 0, 0, self.dt],
                [0, 0, 0, 0, 1, 0, 0, 0],
                [0, 0, 0, 0, 0, 1, 0, 0],
                [0, 0, 0, 0, 0, 0, 1, 0],
                [0, 0, 0, 0, 0, 0, 0, 1],
            ],
            dtype=np.float64,
        )

        self.H = np.array(
            [
                [1, 0, 0, 0, 0, 0, 0, 0],
                [0, 1, 0, 0, 0, 0, 0, 0],
                [0, 0, 1, 0, 0, 0, 0, 0],
                [0, 0, 0, 1, 0, 0, 0, 0],
            ],
            dtype=np.float64,
        )

    def initialize_from_box(self, box: np.ndarray) -> None:
        """Seed the state with an observed box and zero velocities."""
        cx, cy, w, h = _box_to_xywh(box)
        ar = w / h if h > 0 else 0.0
        self.x = np.array([cx, cy, ar, h, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.P = np.eye(8, dtype=np.float64) * 10.0

    def predict(self) -> np.ndarray:
        """Propagate the state and covariance one step and return the predicted box."""
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.predicted_box()

    def predicted_box(self) -> list[float]:
        """Return the current state's ``[x1, y1, x2, y2]`` box (clamped to >= 0)."""
        cx, cy, ar, h = float(self.x[0]), float(self.x[1]), float(self.x[2]), float(self.x[3])
        box = _xywh_to_box(cx, cy, ar * h, h)
        return [max(0.0, b) for b in box]

    def update(self, box: np.ndarray) -> None:
        """Correct the state with a new observation ``[x1, y1, x2, y2]``."""
        cx, cy, w, h = _box_to_xywh(box)
        ar = w / h if h > 0 else 0.0
        z = np.array([cx, cy, ar, h], dtype=np.float64)

        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        I = np.eye(8)
        self.P = (I - K @ self.H) @ self.P

    def to_state(self) -> dict:
        """Serialise the filter to JSON-friendly structures for CVAT state signing."""
        return {"x": self.x.tolist(), "P": self.P.tolist()}

    @classmethod
    def from_state(cls, state: dict) -> "KalmanFilter":
        """Rebuild a filter from :meth:`to_state` output."""
        kf = cls()
        kf.x = np.asarray(state["x"], dtype=np.float64)
        kf.P = np.asarray(state["P"], dtype=np.float64)
        return kf


class Track:
    """A single tracked object and its bookkeeping counters."""

    def __init__(self, kf: KalmanFilter, track_id: int):
        self.kf = kf
        self.track_id = track_id
        self.age = 0
        self.hits = 0
        self.misses = 0

    @property
    def box(self) -> list[float]:
        return self.kf.predicted_box()


class SortTracker:
    """Detection-driven multi-object tracker with stable integer IDs.

    ``update`` takes the current-frame detections (already in original image pixels)
    and a list of previously serialised track states, then returns the new set of
    boxes to report together with their updated serialised states. Tracks that have
    gone unobserved for more than ``max_misses`` frames are dropped; detections that
    do not match any live track start fresh tracks.

    ``iou_threshold`` is the *cross-frame association* gate: how much a detection must
    overlap a predicted track to count as the same object. It is intentionally distinct
    from the detector's NMS IoU threshold, which removes duplicate detections of one
    object within a single frame.
    """

    def __init__(self, max_misses: int = 5, iou_threshold: float = 0.3):
        self.max_misses = max_misses
        self.iou_threshold = iou_threshold
        self._next_id = 0

    def _alloc_id(self) -> int:
        tid = self._next_id
        self._next_id += 1
        return tid

    @staticmethod
    def _iou(a: np.ndarray, b: np.ndarray) -> float:
        """IoU between two ``[x1, y1, x2, y2]`` boxes (0.0 when there is no overlap)."""
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        xi1, yi1 = max(ax1, bx1), max(ay1, by1)
        xi2, yi2 = min(ax2, bx2), min(ay2, by2)
        iw = max(0.0, xi2 - xi1)
        ih = max(0.0, yi2 - yi1)
        inter = iw * ih
        area_a = max(0.0, (ax2 - ax1)) * max(0.0, (ay2 - ay1))
        area_b = max(0.0, (bx2 - bx1)) * max(0.0, (by2 - by1))
        union = area_a + area_b - inter
        return inter / union if union > 0 else 0.0

    def _associate(self, boxes: np.ndarray, dets: np.ndarray, iou_threshold: float):
        """Greedy IoU association between predicted track boxes and detections.

        Returns ``(matches, matched_det_idx, unmatched_track_idx)`` where ``matches``
        is a list of ``(track_pos, det_pos)`` pairs. Greedy selection (highest IoU
        first) keeps the implementation dependency-free; a Hungarian assignment can be
        dropped in here for very dense scenes without changing the surrounding logic.
        """
        if len(boxes) == 0 or len(dets) == 0:
            return [], [], list(range(len(boxes)))

        ious = np.zeros((len(boxes), len(dets)), dtype=np.float64)
        for i in range(len(boxes)):
            for j in range(len(dets)):
                ious[i, j] = self._iou(boxes[i], dets[j])

        pairs = sorted(
            ((ious[i, j], i, j) for i in range(ious.shape[0]) for j in range(ious.shape[1])),
            reverse=True,
        )

        used_track = [False] * len(boxes)
        used_det = [False] * len(dets)
        matches = []
        for score, i, j in pairs:
            if score < iou_threshold:
                break
            if used_track[i] or used_det[j]:
                continue
            used_track[i] = True
            used_det[j] = True
            matches.append((i, j))

        unmatched_track = [i for i in range(len(boxes)) if not used_track[i]]
        matched_det = [j for j in range(len(dets)) if used_det[j]]
        return matches, matched_det, unmatched_track

    def update(self, detections: list[list[float]], states: list[dict] | None):
        """Advance the tracker by one frame.

        :param detections: list of ``[x1, y1, x2, y2]`` boxes in original image pixels.
            On the initialising frame these are the provided shapes; on subsequent
            frames they are the giraffe detections. Scores are not used by the tracker.
        :param states: serialised track states from the previous frame, or ``None`` on
            the initialising frame (in which case tracks are seeded directly from
            ``detections``).
        :returns: ``(shapes, states)`` where ``shapes`` is a list of ``[x1, y1, x2, y2]``
            point arrays and ``states`` is the matching list of serialised dicts.
        """
        dets = np.asarray(detections, dtype=np.float64).reshape(-1, 4)

        tracks: list[Track] = []
        if states:
            for st in states:
                kf = KalmanFilter.from_state(st)
                track = Track(kf, st["id"])
                # Restore the persisted lifecycle counters so staleness accumulates
                # correctly across frames (CVAT re-signs but preserves these).
                track.age = int(st.get("age", 0))
                track.misses = int(st.get("misses", 0))
                tracks.append(track)

        # --- Initialising frame: seed one track per provided shape -------------------
        if states is None:
            shapes_out: list[list[float]] = []
            states_out: list[dict] = []
            for box in detections:  # on init, "detections" carry the seeded boxes
                kf = KalmanFilter()
                kf.initialize_from_box(np.asarray(box, dtype=np.float64))
                track = Track(kf, self._alloc_id())
                tracks.append(track)

        # --- Continuing frame: predict, associate, update ---------------------------
        else:
            # Age every pre-existing track and predict its next box.
            predicted = []
            for t in tracks:
                t.age += 1
                predicted.append(t.kf.predict())
            matches, _, unmatched_track = self._associate(
                np.asarray(predicted, dtype=np.float64), dets, iou_threshold=self.iou_threshold
            )

            # Update the tracks that were associated with a detection.
            matched_positions = set()
            for track_pos, det_pos in matches:
                track = tracks[track_pos]
                track.kf.update(dets[det_pos])
                track.hits += 1
                track.misses = 0
                matched_positions.add(det_pos)

            # Start fresh tracks from detections that did not match any live track.
            for det_pos in range(len(dets)):
                if det_pos in matched_positions:
                    continue
                kf = KalmanFilter()
                kf.initialize_from_box(dets[det_pos])
                tracks.append(Track(kf, self._alloc_id()))

            # Increment staleness for previously-existing tracks that went unmatched,
            # then drop the ones that have been unobserved too long.
            stale_ids = {tracks[i].track_id for i in unmatched_track}
            kept: list[Track] = []
            for track in tracks:
                if track.age > 0 and track.track_id in stale_ids:
                    track.misses += 1
                if track.misses > self.max_misses:
                    continue
                kept.append(track)
            tracks = kept

        shapes_out = [t.box for t in tracks]
        states_out = [
            {"id": t.track_id, **t.kf.to_state(), "age": int(t.age), "misses": int(t.misses)}
            for t in tracks
        ]
        return shapes_out, states_out


class ModelHandler:
    """Loads yolov8n.onnx and exposes detection + tracking for the CVAT handler."""

    def __init__(
        self,
        giraffe_class_id: int = GIRAFFE_CLASS_ID,
        conf_threshold: float = 0.45,
        iou_threshold: float = 0.5,
        model_path: str = "yolov8n.onnx",
        context = None
    ):
        self.giraffe_class_id = giraffe_class_id
        self.conf_threshold = conf_threshold
        # NMS IoU threshold: removes duplicate detections of one object within a frame.
        # The tracker's cross-frame association uses its own (configurable) iou_threshold.
        self.iou_threshold = iou_threshold
        self.tracker = SortTracker()
        self.context = context

        # Prefer GPU when available so DGX Spark / CUDA workstations accelerate
        # inference, but degrade gracefully to CPU on any deployment. We try
        # progressively smaller provider lists: a machine may list ``CUDAExecutionProvider``
        # (via ``get_available_providers``) yet fail to initialise it -- e.g. the installed
        # ``onnxruntime-gpu`` was built for a CUDA version that does not match the host.
        # Falling back through the provider list lets such an environment run on CPU
        # instead of raising, so the handler works everywhere without configuration.
        available = set(ort.get_available_providers())
        ordered_candidates = ("CUDAExecutionProvider", "CPUExecutionProvider")
        candidate_lists: list[list[str]] = [
            [p for p in ordered_candidates if p in available]
        ]
        # Always keep a pure-CPU attempt as the final fallback.
        if "CPUExecutionProvider" not in candidate_lists[0]:
            candidate_lists.append(["CPUExecutionProvider"])

        sess_options = ort.SessionOptions()
        sess_options.log_severity_level = 3

        last_error: Exception | None = None
        for provider_list in candidate_lists:
            try:
                self.session = ort.InferenceSession(
                    model_path, providers=provider_list, sess_options=sess_options
                )
            except Exception as exc:  # pragma: no cover - environment dependent
                last_error = exc
                continue
            else:
                break
        else:
            raise RuntimeError(
                f"Cannot load model {model_path} with any available execution "
                f"provider (tried {candidate_lists}): {last_error}"
            ) from last_error

        # Record which provider actually initialised, for diagnostics / logging.
        active = self.session.get_providers()
        self.active_provider = active[0] if active else "CPUExecutionProvider"

        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    # -- Detection ---------------------------------------------------------------

    @staticmethod
    def _letterbox(image: np.ndarray):
        """Letterbox an HWC image into a MODEL_IMG_SIZE square.

        The gains and per-side padding are computed exactly as ultralytics' ``scale_boxes``
        so that detections decoded in the 640x640 inference space can be mapped back to
        original-image coordinates without error. Returns the NCHW float32 [0,1] tensor
        expected by the model together with ``(gain_x, gain_y, pad_x, pad_y)``.
        """
        h_img, w_img = image.shape[:2]
        gain = min(MODEL_IMG_SIZE / h_img, MODEL_IMG_SIZE / w_img)
        new_h = round(h_img * gain)
        new_w = round(w_img * gain)
        gain_x = new_w / w_img
        gain_y = new_h / h_img
        pad_x = round((MODEL_IMG_SIZE - new_w) / 2 - 0.1)
        pad_y = round((MODEL_IMG_SIZE - new_h) / 2 - 0.1)

        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        top = int(round(pad_y))
        bottom = MODEL_IMG_SIZE - new_h - top
        left = int(round(pad_x))
        right = MODEL_IMG_SIZE - new_w - left
        padded = cv2.copyMakeBorder(
            resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
        )
        tensor = np.transpose(padded, (2, 0, 1))[None].astype(np.float32) / 255.0
        return tensor, gain_x, gain_y, pad_x, pad_y

    def detect(self, image: np.ndarray) -> list[tuple[list[float], float]]:
        """Detect giraffe boxes in *original* image coordinates.

        Returns a list of ``(box, score)`` where ``box`` is ``[x1, y1, x2, y2]`` in the
        resolution of the supplied ``image``. Decoding and coordinate mapping follow
        ultralytics exactly: raw anchors are decoded in 640x640 inference space, NMSed,
        then rescaled to the original image with ``scale_boxes`` math.
        """
        tensor, gain_x, gain_y, pad_x, pad_y = self._letterbox(image)
        raw = self.session.run([self.output_name], {self.input_name: tensor})[0]

        # [1, 84, 8400] -> [N, 84]; first 4 channels are cx,cy,w,h in input pixels.
        pred = raw.transpose(0, 2, 1)[0]
        xywh = pred[:, :4]
        cls_scores = pred[:, 4:]

        scores = cls_scores[:, self.giraffe_class_id]
        keep_mask = scores > self.conf_threshold
        if not keep_mask.any():
            return []

        cx, cy, w, h_ = xywh[keep_mask].T
        boxes_letter = np.stack(
            [cx - w / 2, cy - h_ / 2, cx + w / 2, cy + h_ / 2], axis=1
        )
        scores_keep = scores[keep_mask]

        # NMS in inference space (matches ultralytics non_max_suppression ordering).
        keep = self._non_max_suppression(boxes_letter, scores_keep, self.iou_threshold)
        boxes_letter = boxes_letter[keep]
        scores_keep = scores_keep[keep]

        # Rescale to original-image coordinates using the exact scale_boxes math:
        # subtract per-side padding (inference space), divide by per-dimension gains.
        h_img, w_img = image.shape[:2]
        boxes_orig = np.stack(
            [
                (boxes_letter[:, 0] - pad_x) / gain_x,
                (boxes_letter[:, 1] - pad_y) / gain_y,
                (boxes_letter[:, 2] - pad_x) / gain_x,
                (boxes_letter[:, 3] - pad_y) / gain_y,
            ],
            axis=1,
        )
        boxes_orig[:, [0, 2]] = np.clip(boxes_orig[:, [0, 2]], 0, w_img)
        boxes_orig[:, [1, 3]] = np.clip(boxes_orig[:, [1, 3]], 0, h_img)

        result = [
            ([float(b) for b in box], float(score)) for box, score in zip(boxes_orig, scores_keep)
        ]
        result.sort(key=lambda pair: pair[1], reverse=True)
        return result

    @staticmethod
    def _non_max_suppression(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float):
        """Standard greedy NMS returning kept indices sorted by descending score."""
        if len(boxes) == 0:
            return []
        # argsort(-scores) already yields descending score order; do not reverse it.
        order = np.argsort(-scores)

        x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        areas = (x2 - x1) * (y2 - y1)
        keep = []
        while order.size:
            i = order[0]
            keep.append(i)
            if order.size == 1:
                break
            rest = order[1:]
            xx1 = np.maximum(x1[i], x1[rest])
            yy1 = np.maximum(y1[i], y1[rest])
            xx2 = np.minimum(x2[i], x2[rest])
            yy2 = np.minimum(y2[i], y2[rest])
            w = np.clip(xx2 - xx1, a_min=0, a_max=None)
            h = np.clip(yy2 - yy1, a_min=0, a_max=None)
            inter = w * h
            iou = inter / (areas[i] + areas[rest] - inter + 1e-12)
            order = rest[iou <= iou_threshold]
        return keep

    # -- CVAT tracker entry point ------------------------------------------------

    def infer(self, image: np.ndarray, shapes, states):
        """CVAT tracker callback.

        Follows the ``FunctionKind.TRACKER`` contract: on the initialising frame
        (``states is None``) the supplied ``shapes`` seed the tracks; on subsequent
        frames detections drive association and prediction. Returns a dict with
        ``shapes`` (point arrays) and ``states`` (serialisable dicts).
        """
        if states is None:
            # Initialising frame: seed one track per provided shape (already in image
            # pixels). The tracker seeds directly from these boxes.
            seeds = [list(map(float, s)) for s in shapes] if shapes is not None else []
            return self.tracker.update(detections=seeds, states=None)
        self.context.logger.error(self.detect(image))
        # Continuing frame: detect giraffes and associate them against prior states.
        detections = [d[0] for d in self.detect(image)]
        out_shapes, out_states = self.tracker.update(detections=detections, states=states)
        return {"shapes": out_shapes, "states": out_states}
