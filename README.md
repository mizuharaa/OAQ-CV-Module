# OAQ State Detection

Computer-vision module that reads the physical state of an O An Quan (OAQ) board
(piece counts per cell) from a camera image, for the Child Engagement Robot.

## Overall Inference Pipeline

```
Board Rectification -> Fine-tuned YOLO26n -> Per-cell Counting -> Uncertainty Gate
```

See [`src/oaq_state_detection/pipeline.py`](src/oaq_state_detection/pipeline.py).

## Setup

This project uses [uv](https://docs.astral.sh/uv/) for dependency management.

```bash
# install uv if you don't have it: https://docs.astral.sh/uv/getting-started/installation/
uv sync
```

## Usage

### Pre-CAD dataset workflow

The 12 IDs and normalized centers in `configs/board.yaml` are the current source
of truth. Nearest-center assignment remains enabled. Bounds are intentionally
not guessed before the physical CAD arrives.

#### 1. Capture raw and rectified images

Interactive capture (`S`/Space saves, `Q` quits):

```bash
uv run python scripts/capture_dataset.py --camera 0 --session board_v1_day1
```

Headless/automatic capture:

```bash
uv run python scripts/capture_dataset.py --camera 0 --session board_v1_day1 --count 100 --interval 1 --no-preview
```

Capture deliberate child-created edge/stack cases into a locked challenge role:

```bash
uv run python scripts/capture_dataset.py --camera 0 --session child_messy_day1 --dataset-role challenge
```

Each save creates:

- `data/raw/<session>/<image>.jpg`
- `data/rectified/<session>/<image>.jpg` when all markers are visible
- `data/annotations/pending/<image>.json` with all 12 cell IDs and zero-count placeholders

Edit each pending JSON with the correct counts, set `reviewed: true`, and set
`usable: false` for frames that must not be trained/evaluated.

An interactive count-entry helper avoids manual JSON editing:

```bash
uv run python scripts/label_board_state.py --annotation data/annotations/pending/board_v1_day1_000001.json
```

Record photographed edge conditions explicitly:

```bash
uv run python scripts/label_board_state.py --annotation data/annotations/pending/child_messy_day1_000001.json --dataset-role challenge --condition cube_on_outer_edge --condition vertical_stack
```

#### 2. Validate reviewed annotations

```bash
uv run python scripts/validate_dataset.py --annotations data/annotations/pending --require-reviewed
```

#### 3. Create session-separated manifests

```bash
uv run python scripts/create_dataset_splits.py --annotations data/annotations/pending
```

The generated train/val/test/challenge manifests keep every capture session in
only one role, preventing adjacent frames from leaking across evaluation
boundaries. `challenge` is never used for training. It is reserved for edge,
stack, occlusion, and child-disturbance stress tests.

After drawing YOLO boxes under `data/yolo_labels/<session>/<image>.txt`, create
the physical Ultralytics folders from the leakage-safe manifests:

```bash
uv run python scripts/materialize_yolo_dataset.py
```

The materializer refuses duplicate IDs, identical image content across splits,
sessions crossing splits, malformed YOLO labels, missing labels, or overwriting
a non-empty dataset split.

#### 4. Append predictions and evaluate exact board states

Inference prefers `models/best.pt` and may fall back to
`models/last_known_good.pt`, which must also be a custom OAQ checkpoint. Stock
COCO weights are never an inference fallback. Promote a newly trained model
while preserving the previous custom model with:

```bash
uv run python scripts/promote_model.py --candidate runs/detect/oaq_yolo26n/weights/best.pt
```

```bash
uv run python scripts/run_inference.py --image data/raw/board_v1_day1/frame.jpg --image-id board_v1_day1_000001 --output-jsonl data/predictions.jsonl
uv run python scripts/evaluate_predictions.py --ground-truth data/splits/test.jsonl --predictions data/predictions.jsonl --output data/evaluation-test.json
uv run python scripts/evaluate_predictions.py --ground-truth data/splits/challenge.jsonl --predictions data/predictions.jsonl --output data/evaluation-challenge.json
```

The evaluator reports exact-board accuracy, exact-cell accuracy, per-class count
MAE, missing predictions, failed cell IDs, uncertainty and custom-fallback rates,
operational acceptance, and p50/p95 total latency.

Edge-touching, nearly equidistant, low-confidence, and strongly overlapping
detections return `status: uncertain`, provisional counts, reason counts, and
`recommended_action: hold_state_and_rescan`. The temporary recovery contract is:
keep the last confirmed state, rescan three frames, then ask the child to move the
cube inside a cell or separate the stack if ambiguity remains. A fully hidden cube
in a vertical stack cannot be counted from one top RGB image; that case must remain
uncertain until depth/side-view/manipulation recovery is implemented.

### Run inference on an image

```bash
uv run python scripts/run_inference.py --image path/to/frame.jpg --config configs/inference.yaml
```

### Prepare a fine-tuning dataset

1. Drop raw camera captures in `data/raw/`.
2. Rectify them in bulk:

   ```bash
   uv run python scripts/rectify_dataset.py --config configs/board.yaml --input data/raw --output data/rectified
   ```

3. Label the rectified images in `data/rectified/` with YOLO-format, using the two classes
   defined in `configs/dataset.yaml`.
4. Move/split the labeled images + `.txt` labels into
   `data/dataset/images/{train,val,test}` and `data/dataset/labels/{train,val,test}`.

### Fine-tune object detection model

`configs/train.yaml` intentionally keeps `yolo26n.pt` as the transfer-learning
starting checkpoint. The stock model is valid for initializing training; it is
not valid as an OAQ inference result until fine-tuned.

```bash
uv run python scripts/train.py --config configs/train.yaml
```

### Grafana k6 latency testing

Start the optional HTTP service with one persistent, warmed model instance:

```bash
uv sync --extra api
uv run --extra api python scripts/serve_inference.py --config configs/inference.yaml
```

In another terminal, run Grafana k6 against a real raw board image:

```powershell
$env:IMAGE_PATH="data/raw/test_session/test.jpg"
$env:BASE_URL="http://127.0.0.1:8000"
$env:VUS="1"
$env:DURATION="30s"
k6 run tests/performance/k6_inference.js
```

The default thresholds are HTTP p95 under 300 ms, internal pipeline p95 under
250 ms, and request failure rate under 1%. Use `VUS=1` for perception latency;
higher VUS values deliberately measure queueing and overload behavior.

To send k6 metrics to a Grafana/Prometheus remote-write endpoint:

```powershell
$env:K6_PROMETHEUS_RW_SERVER_URL="http://localhost:9090/api/v1/write"
k6 run --out experimental-prometheus-rw tests/performance/k6_inference.js
```

### Export a trained checkpoint for on-device deployment

```bash
uv run python -m oaq_state_detection.training.export --weights runs/detect/train/weights/best.pt --format onnx
```

## Calibration note

`configs/board.yaml` ships with a **placeholder** cell layout (a generic
2x5 grid + 2 end cells, normalized to the rectified image size). Recalibrate
`cells:` against your actual rectified board image before relying on the
per-cell counts.
