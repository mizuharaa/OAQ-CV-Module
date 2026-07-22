"""Detect ambiguous observations without guessing hidden cube counts."""

from __future__ import annotations

import math
from collections.abc import Mapping

from oaq_state_detection.counting import Cell
from oaq_state_detection.detection import Detection


def analyze_edge_cases(
    detections: list[Detection],
    cells: list[Cell],
    image_size: tuple[int, int],
    config: dict | None = None,
    rejected_by_reason: Mapping[str, int] | None = None,
) -> dict:
    """Return uncertainty signals for edge, boundary, confidence, and overlap cases."""
    config = config or {}
    edge_margin = float(config.get("edge_margin_px", 0))
    tie_margin = float(config.get("cell_tie_margin_px", 0))
    overlap_threshold = float(config.get("overlap_iou_threshold", 1.0))
    low_confidence_threshold = float(config.get("low_confidence_threshold", 0))
    width, height = image_size

    near_outer_edge = 0
    ambiguous_between_cells = 0
    low_confidence = 0
    for detection in detections:
        x1, y1, x2, y2 = detection.bbox
        if edge_margin > 0 and (
            x1 <= edge_margin
            or y1 <= edge_margin
            or x2 >= width - edge_margin
            or y2 >= height - edge_margin
        ):
            near_outer_edge += 1

        if tie_margin > 0 and len(cells) > 1:
            distances = sorted(math.dist(detection.center, cell.center) for cell in cells)
            if distances[1] - distances[0] <= tie_margin:
                ambiguous_between_cells += 1

        if detection.confidence < low_confidence_threshold:
            low_confidence += 1

    overlapping_pairs = sum(
        _bbox_iou(first.bbox, second.bbox) >= overlap_threshold
        for index, first in enumerate(detections)
        for second in detections[index + 1 :]
    )

    reason_counts: dict[str, int] = {
        "near_outer_edge": near_outer_edge,
        "ambiguous_between_cells": ambiguous_between_cells,
        "possible_stack_or_overlap": overlapping_pairs,
        "low_confidence": low_confidence,
    }
    for reason, count in (rejected_by_reason or {}).items():
        if count:
            reason_counts[f"rejected_{reason}"] = count
    active_reasons = {reason: count for reason, count in reason_counts.items() if count}
    uncertain = bool(active_reasons)
    rescan_frames = max(1, int(config.get("rescan_frames", 3)))
    return {
        "uncertain": uncertain,
        "reason_counts": active_reasons,
        "recommended_action": "hold_state_and_rescan" if uncertain else "accept",
        "fallback_plan": (
            [
                "keep_last_confirmed_board_state",
                f"capture_{rescan_frames}_rescan_frames",
                "ask_child_to_move_cube_inside_cell_or_separate_stack",
            ]
            if uncertain
            else []
        ),
        "fully_hidden_stack_count_is_observable": False,
    }


def _bbox_iou(
    first: tuple[float, float, float, float],
    second: tuple[float, float, float, float],
) -> float:
    x1 = max(first[0], second[0])
    y1 = max(first[1], second[1])
    x2 = min(first[2], second[2])
    y2 = min(first[3], second[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    first_area = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    second_area = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    union = first_area + second_area - intersection
    return intersection / union if union else 0.0
