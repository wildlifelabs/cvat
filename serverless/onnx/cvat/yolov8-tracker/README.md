# YOLOv8 + SORT Giraffe Tracker (CVAT Serverless)

A [CVAT](https://github.com/opencv/cvat) serverless **tracker** function that adds
stable multi-object IDs to giraffes in a video. It pairs a hand-written ONNX-Runtime
wrapper around **YOLOv8n** (a detector) with a dependency-free, **SORT-style** Kalman
filter + IoU tracker.

The function follows CVAT's `FunctionKind.TRACKER` contract: it receives an image plus
the shapes and signed states from the previous frame, and returns new shapes together
with their serialised states for CVAT to re-sign between frames.

- **Detector:** YOLOv8n (COCO-trained), restricted to the *giraffe* class (COCO id `23`).
- **Tracker:** SORT-style — 8-state linear Kalman filter, greedy IoU association,
  per-frame track lifecycle (create / keep / drop).
- **Runtime:** CPU by default; GPU (`onnxruntime-gpu`) is an opt-in build-time change.

---

## Inspirations

This project adapts four existing references:

1. **CVAT serverless TransT example** — the canonical CVAT appearance-based tracker. It
   tracks a *single* object per invocation (you send one seed box, it returns one track).
   The design of our `ModelHandler` (loaded in `init_context`, exposed via `context.user_data`)
   mirrors that example's structure. Our key difference: detection and association run over
   the **whole frame at once**, which is what makes multi-object tracking possible on CPU.

2. **CVAT serverless yolov7 detector example** — shows how to decode raw YOLO output,
   apply NMS, and map detections from inference-space back to original-image coordinates.
   We follow the same decode → NMS → `scale_boxes` rescaling pipeline for YOLOv8.

3. **[SORT](https://github.com/abewley/sort)** (Simple Online and Realtime Tracking) —
   the tracker algorithm: an 8-state Kalman filter (`[cx, cy, aspect_ratio, height, vx,
   vy, var, vh]`) with greedy IoU data association. The matrix constants in
   `model_handler.py` follow the widely-used SORT reference; only position/size are
   observable and velocities are inferred by the filter, which lets predictions bridge
   short occlusions.

4. **[ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)** — the model and
   its preprocessing/postprocessing conventions (letterbox, anchor decoding in 640×640
   inference space, `scale_boxes` coordinate mapping). Our `_letterbox`, decode, NMS, and
   rescale code mirror ultralytics so detections line up with original-image pixels.

---

## Design decisions

### Detection-driven tracking (not per-object appearance tracking)
The TransT example tracks one object by sending a single seed box each frame and relying
on an appearance model. That does not scale to multiple objects without many parallel
invocations. Instead we run the detector over the entire frame, collect all giraffe
detections, and associate them against prior track states with IoU. This is the classic
detector-driven (SORT/ByteTrack-style) approach and works on CPU.

### State serialisation for CVAT's re-signing
CVAT signs shape metadata between frames, so a tracker cannot rely on in-memory state.
Every frame we return both `shapes` (the boxes to draw) **and** `states` (a JSON-serialisable
dict per track). On the next frame those states are restored into Kalman filters before any
association happens. This round-trip is what keeps IDs stable across frames.

### CPU default with graceful GPU fallback
The model loads via a provider-fallback loop: it tries `[CUDA, CPU]`, then `[CPU]` alone,
so that even if `onnxruntime-gpu` is installed but cannot initialise (e.g. the package was
built for a CUDA version that does not match the host), inference degrades to CPU instead
of raising. This guarantees the function runs on any deployment — including **NVIDIA DGX
Spark** — without configuration. GPU acceleration is an explicit, opt-in build-time change
(see [Deployment](#deployment)).

### Dependency-free tracker
The Kalman filter and association logic use only `numpy` (no external tracking library),
which keeps the serverless image small and the behaviour easy to audit. A Hungarian
assignment can be dropped into `_associate` for very dense scenes without changing the
surrounding lifecycle logic.

---

## How it works

### The contract
CVAT calls the function once per frame with:

```json
{ "image": "<base64 RGB>", "shapes": [[x1,y1,x2,y2], ...], "states": [ {...}, ... ] }
```

- `shapes` / `states` come from the **previous** frame.
- On the **initialising frame**, CVAT sends `states: null`.

The function returns:

```json
{ "shapes": [[x1,y1,x2,y2], ...], "states": [ {...}, ... ] }
```

`main.py` decodes the image, calls `ModelHandler.infer(image, shapes, states)`, and returns
the result as JSON.

### Processing pipeline (`infer`)
1. **Initialising frame** (`states is None`): seed one track per provided shape directly in
   its Kalman filter (zero velocity). No detection runs — the user's drawn boxes define the
   tracks.
2. **Continuing frames**: run `detect(image)` to get giraffe boxes, then `SortTracker.update`:
   - Restore prior filters from `states`; age and **predict** each track one step.
   - **Associate** predicted boxes with detections via greedy IoU (threshold `0.3`).
   - **Update** matched tracks with their detection; start fresh tracks from unmatched
     detections.
   - Increment staleness for unmatched prior tracks and **drop** any that have been
     unobserved longer than `max_misses` (default 5).

### Detection pipeline (`detect`)
1. **Letterbox** the image to 640×640, returning `(NCHW float32 [0,1] tensor, gain_x,
   gain_y, pad_x, pad_y)` using ultralytics' `scale_boxes` math.
2. Run inference on `yolov8n.onnx`; the raw `[1, 84, 8400]` output is transposed to
   `[N, 84]` — first 4 channels are `cx,cy,w,h`, the rest are COCO class scores.
3. Keep detections with **giraffe** score (`class 23`) above `conf_threshold` (default 0.45).
4. **NMS** in inference space (greedy, descending-score order; threshold `iou_threshold`,
   default 0.5).
5. **Rescale** boxes from 640×640 inference space to original-image coordinates using the
   stored gains/padding, clamped to the image bounds.

### Kalman filter (`KalmanFilter`)
State `[cx, cy, aspect_ratio, height, vx, vy, var, vh]`; measurement is the observed
`[cx, cy, aspect_ratio, height]`. Standard predict/update; `to_state`/`from_state` round-trip
the state vector and covariance as lists for CVAT re-signing.

### Provider fallback (`ModelHandler.__init__`)
```python
available = set(ort.get_available_providers())
candidate_lists = [[p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in available]]
if "CPUExecutionProvider" not in candidate_lists[0]:
    candidate_lists.append(["CPUExecutionProvider"])
# try each list; fall through to CPU on any failure
```
`self.active_provider` records which provider actually initialised, for diagnostics.

---

## Deployment

### Prerequisites
- A running CVAT instance with the serverless (Nuclio) integration configured.
- The YOLOv8n ONNX model (`yolov8n.onnx`, COCO-trained). It is injected into the image at
  build time via `ADD yolov8n.onnx` in `function.yaml`.

### Deploy (CPU — default, works everywhere including DGX Spark)
```bash
nuclio deploy \
  --project-name cvat \
  /home/arikami/Documents/cvat/serverless/onnx/cvat/yolov8-tracker/nuclio/function.yaml
```
This installs `onnxruntime` (CPU). The handler auto-selects CUDA if a working GPU provider
is present, otherwise runs on CPU.

### Enable GPU inference (DGX Spark / CUDA workstations — opt-in)
The handler already prefers the CUDA provider when it initialises successfully. To make that
provider available, replace the `onnxruntime` dependency in `function.yaml` with a GPU build
that matches the host CUDA runtime:

```dockerfile
# Host CUDA 12.x -> onnxruntime-gpu built for CUDA 12.8 (requires host CUDA >= 12.8)
pip install "onnxruntime-gpu[cuda,cudnn]>=1.21,<1.27" ...
# Host CUDA 13.x -> onnxruntime-gpu built for CUDA 13.0 (needs Python >= 3.11)
pip install "onnxruntime-gpu[cuda,cudnn]>=1.27" ...
```

Notes:
- Only the NVIDIA driver is required system-wide; it provides `libcuda.so` (verify with
  `nvidia-smi`). Since onnxruntime >= 1.21, the CUDA/cuDNN runtime libraries ship as optional
  pip extras (`[cuda,cudnn]`), so a full CUDA toolkit is **not** needed. cuDNN 9.x (used by
  onnxruntime >= 1.18) also needs zlib on Linux.
- Pin to the host's CUDA major version: `<1.27` for CUDA 12.8, `>=1.27` for CUDA 13.0 (the
  latter requires Python >= 3.11).
- The provider-fallback loop means a mismatched build degrades to CPU rather than failing,
  so the function still runs even if you forget to switch packages.

---

## Usage

### Via CVAT serverless UI
Deploy the function as above, then in CVAT open a task, start annotation with this tracker,
and draw the initial giraffe box(es) on the first frame. Subsequent frames are tracked
automatically with stable IDs.

### Via the CVAT SDK (`track_task`)
The CVAT Python SDK ships a driver that runs any `TrackingFunction` over a whole task:

```python
from cvat_sdk import Client
from cvat_sdk.auto_annotation.driver import track_task

client = Client(url="http://localhost:8080")
task = client.tasks.retrieve(id=1)

# `function` is your TrackingFunction implementation (see the SDK interface).
track_task(client, task.id, function)          # incremental: only new frames
track_task(client, task.id, function, clear_existing=True)  # re-run from scratch
```

The driver mirrors `annotate_task`: it iterates a `TaskDataset`, calls
`init_tracking_state` on the first frame and `track` thereafter, uploads results via
partial updates, and validates that returned shapes are in the function's supported types.

> **Note:** CVAT's SDK `TrackingFunction` is per-shape (designed for single-object appearance
> trackers like TransT). This serverless function does whole-frame detection-driven tracking,
> so the driver implements the generic SDK contract rather than a 1:1 adapter — grouping of
> detections into tracks happens inside the serverless handler.

---

## Testing

Two independent test suites live in `tests/`:

- **`test_tracker.py`** (11 tests) — pure-numpy unit tests for `KalmanFilter` and
  `SortTracker`: box round-trips, Kalman seed/predict/update consistency, state
  serialisation, IoU edge cases, greedy association, new-track creation on no overlap,
  staleness/drop behaviour, and the full `{shapes, states}` → `{shapes, states}` lifecycle.
- **`test_detection.py`** — exercises `ModelHandler.detect` decoding/rescaling against a
  synthetic model output (no real ONNX file required).

Run them directly:

```bash
cd /home/arikami/Documents/cvat/serverless/onnx/cvat/yolov8-tracker
python -m unittest discover -s tests -v
```

The SDK driver is covered by `cvat-sdk/tests/auto_annotation/test_track_driver.py` (4 tests),
which exercises the init/track lifecycle, upload behaviour, inference-driven new-track
creation, and unsupported-shape-type validation against a fake client.

---

## Limitations

- **IoU-only association.** No appearance/re-identification feature is used, so tracks can
  swap IDs when objects cross or are occluded for longer than `max_misses`. Adding an
  appearance descriptor (as TransT does) would improve crowded scenes.
- **Single class.** The detector is restricted to giraffes (COCO id 23). Other classes are
  ignored; change `function.yaml`'s label spec and the code's default if you track something else.
- **Greedy association.** `_associate` uses greedy IoU matching, not optimal assignment; it
  is fine for sparse scenes but can be replaced with a Hungarian solver for dense ones.
- **GPU is opt-in and unverified on DGX Spark specifically.** The CPU path is guaranteed to
  run everywhere; the CUDA path depends on host CUDA/onnxruntime-gpu compatibility (documented
  above) and has not been exercised on an actual DGX Spark in this environment.
- **Detector class confusion.** The detector is a generic COCO YOLOv8n restricted to class
  23 (giraffe); it can still confuse giraffes with visually similar animals (horse, zebra,
  antelope). This is inherent to using an off-the-shelf detector and cannot be fixed by the
  tracker. Retrain or fine-tune YOLOv8n on a giraffe-specific dataset if precision matters.
- **No score used by the tracker.** `SortTracker` associates purely on geometry; detection
  confidence only gates which boxes enter tracking.

---

## Files

| Path | Purpose |
| --- | --- |
| `nuclio/main.py` | CVAT entry point: image decode, calls `ModelHandler.infer`, returns JSON. |
| `nuclio/model_handler.py` | Detection (`ModelHandler.detect`) + `SortTracker` + `KalmanFilter`; provider fallback. |
| `nuclio/function.yaml` | Nuclio spec: `type: tracker`, giraffe label, CPU deps + GPU variant comments. |
| `tests/test_tracker.py` | Pure-numpy unit tests for the tracker and Kalman filter. |
| `tests/test_detection.py` | Detection decode/rescale tests. |
