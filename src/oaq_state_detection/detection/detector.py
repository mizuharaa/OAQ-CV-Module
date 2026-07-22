"""Thin wrapper around an Ultralytics YOLO model for piece detection."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Detection:
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels
    center: tuple[float, float]
    class_id: int
    confidence: float


class PieceDetector:
    """Detects board pieces (ordinary/mandarin) in a rectified image."""

    def __init__(
        self,
        weights: str | Path,
        fallback_weights: str | Path | None = None,
        conf_threshold: float = 0.4,
        iou_threshold: float = 0.5,
        imgsz: int | tuple[int, int] | None = None,
        device: str | None = None,
    ) -> None:
        primary_path = Path(weights)
        fallback_path = Path(fallback_weights) if fallback_weights else None
        candidates: list[tuple[Path, bool]] = []
        if primary_path.is_file():
            candidates.append((primary_path, False))
        if (
            fallback_path is not None
            and fallback_path.is_file()
            and fallback_path.resolve() != primary_path.resolve()
        ):
            candidates.append((fallback_path, True))
        if not candidates:
            checked = f"primary={primary_path}"
            if fallback_path is not None:
                checked += f", custom fallback={fallback_path}"
            raise FileNotFoundError(
                f"Trained OAQ model not found ({checked}). "
                "Collect and label the dataset, train the model, then place the "
                "checkpoint at a configured path. Only a previous custom OAQ "
                "checkpoint is a valid inference fallback; stock YOLO weights are not."
            )
        # Keep dataset, geometry, and counting tools lightweight. Ultralytics is
        # imported only when a real trained checkpoint is actually loaded.
        from ultralytics import YOLO

        load_errors: list[tuple[Path, Exception]] = []
        for weights_path, is_fallback in candidates:
            try:
                self.model = YOLO(str(weights_path))
            except Exception as error:  # Ultralytics raises several checkpoint errors.
                load_errors.append((weights_path, error))
                continue
            self.weights_path = weights_path
            self.using_fallback = is_fallback
            break
        else:
            failed_paths = ", ".join(str(path) for path, _error in load_errors)
            raise RuntimeError(
                f"Could not load any configured custom OAQ checkpoint: {failed_paths}"
            ) from load_errors[-1][1]

        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.imgsz = imgsz
        self.device = device

    def detect(self, image: np.ndarray) -> list[Detection]:
        predict_args = {
            "conf": self.conf_threshold,
            "iou": self.iou_threshold,
            "device": self.device,
            "verbose": False,
        }
        if self.imgsz is not None:
            predict_args["imgsz"] = self.imgsz
        results = self.model.predict(image, **predict_args)[0]

        detections = []
        for box in results.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            detections.append(
                Detection(
                    bbox=(x1, y1, x2, y2),
                    center=((x1 + x2) / 2, (y1 + y2) / 2),
                    class_id=int(box.cls[0]),
                    confidence=float(box.conf[0]),
                )
            )
        return detections
