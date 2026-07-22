"""Debug visualization: draw detections and cell centers on an image."""
from __future__ import annotations

import cv2
import numpy as np

from oaq_state_detection.counting.cells import Cell
from oaq_state_detection.detection.detector import Detection


def draw_detections(
    image: np.ndarray, detections: list[Detection], class_names: dict[int, str]
) -> np.ndarray:
    canvas = image.copy()
    for det in detections:
        x1, y1, x2, y2 = (int(v) for v in det.bbox)
        label = f"{class_names.get(det.class_id, det.class_id)} {det.confidence:.2f}"
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(canvas, label, (x1, max(y1 - 5, 0)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    return canvas


def draw_cells(image: np.ndarray, cells: list[Cell]) -> np.ndarray:
    canvas = image.copy()
    for cell in cells:
        center = (int(cell.center[0]), int(cell.center[1]))
        cv2.drawMarker(canvas, center, (0, 0, 255), cv2.MARKER_CROSS, 12, 2)
        cv2.putText(canvas, cell.id, center, cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
    return canvas
