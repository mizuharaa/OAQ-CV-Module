# OAQ State Detection

Computer-vision module that reads the physical state of an "Ô Ăn Quan" (OAQ) board
(piece counts per cell) from a camera image, for the Child Engagement Robot.

## Overall Inference Pipeline

```
Board Rectification -> Object Detection (YOLO26n, fine-tuned)-> Per-cell Counting
```

See [`src/oaq_state_detection/pipeline.py`](src/oaq_state_detection/pipeline.py).

## Setup

This project uses [uv](https://docs.astral.sh/uv/) for dependency management.

```bash
# install uv if you don't have it: https://docs.astral.sh/uv/getting-started/installation/
uv sync
```

## Usage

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
   `data/dataset/images/{train,val}` and `data/dataset/labels/{train,val}`.

### Fine-tune object detection model

```bash
uv run python scripts/train.py --config configs/train.yaml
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
