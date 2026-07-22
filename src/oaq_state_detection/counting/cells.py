"""Assign detected pieces to board cells and tally per-cell, per-class counts."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math

from oaq_state_detection.detection.detector import Detection


@dataclass
class Cell:
    id: str
    center: tuple[float, float]  # pixel coords in the rectified image


@dataclass
class RejectedDetection:
    detection: Detection
    reason: str


@dataclass
class AssignmentResult:
    assignments: dict[str, list[Detection]]
    rejected: list[RejectedDetection]

    @property
    def accepted_count(self) -> int:
        return sum(len(detections) for detections in self.assignments.values())


def load_cells(board_config: dict, image_size: tuple[int, int]) -> list[Cell]:
    """Build Cell objects with pixel centers, scaling the normalized [0, 1]
    centers in board_config to the given rectified image size."""
    width, height = image_size
    entries = board_config["cells"]
    ids = [entry["id"] for entry in entries]
    if len(ids) != len(set(ids)):
        raise ValueError("Board configuration contains duplicate cell IDs")

    cells = [
        Cell(id=entry["id"], center=(entry["center"][0] * width, entry["center"][1] * height))
        for entry in entries
    ]
    if not cells:
        raise ValueError("Board configuration must contain at least one cell")
    return cells


def assign_detections_to_cells(
    detections: list[Detection],
    cells: list[Cell],
    *,
    image_size: tuple[int, int] | None = None,
    valid_class_ids: set[int] | None = None,
    max_distance_px: float | None = None,
    reject_outside_image: bool = True,
) -> AssignmentResult:
    """Assign valid detections to the nearest configured center.

    Center assignment is intentionally retained for the pre-CAD pipeline. The
    optional checks prevent unknown classes, invalid points, off-image points,
    and (once calibrated) far-away detections from being forced into a cell.
    """
    if not cells:
        raise ValueError("Cannot assign detections without configured cells")
    if max_distance_px is not None and max_distance_px <= 0:
        raise ValueError("max_distance_px must be positive or null")

    assignments: dict[str, list[Detection]] = {cell.id: [] for cell in cells}
    rejected: list[RejectedDetection] = []

    for detection in detections:
        if valid_class_ids is not None and detection.class_id not in valid_class_ids:
            rejected.append(RejectedDetection(detection, "unknown_class"))
            continue

        x, y = detection.center
        if not math.isfinite(x) or not math.isfinite(y):
            rejected.append(RejectedDetection(detection, "invalid_center"))
            continue

        if image_size is not None and reject_outside_image:
            width, height = image_size
            if not (0 <= x < width and 0 <= y < height):
                rejected.append(RejectedDetection(detection, "outside_board_image"))
                continue

        nearest = min(cells, key=lambda cell: _sq_dist(detection.center, cell.center))
        squared_distance = _sq_dist(detection.center, nearest.center)
        if max_distance_px is not None and squared_distance > max_distance_px**2:
            rejected.append(RejectedDetection(detection, "too_far_from_cell"))
            continue
        assignments[nearest.id].append(detection)

    return AssignmentResult(assignments=assignments, rejected=rejected)


def assign_to_nearest_cell(
    detections: list[Detection], cells: list[Cell]
) -> dict[str, list[Detection]]:
    """Backward-compatible nearest-center assignment without rejection."""
    return assign_detections_to_cells(detections, cells).assignments


def count_per_cell(
    assignments: dict[str, list[Detection]],
    class_names: dict[int, str],
) -> dict[str, dict[str, int]]:
    """Tally piece-type counts per cell."""
    counts: dict[str, dict[str, int]] = {}
    for cell_id, dets in assignments.items():
        # Unknown classes are ignored safely. The main pipeline rejects them
        # before this stage, while this guard keeps direct callers robust.
        tally = Counter(class_names[d.class_id] for d in dets if d.class_id in class_names)
        counts[cell_id] = {name: tally.get(name, 0) for name in class_names.values()}
    return counts


def _sq_dist(a: tuple[float, float], b: tuple[float, float]) -> float:
    return (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2
