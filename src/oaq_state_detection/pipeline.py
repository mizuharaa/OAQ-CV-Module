"""End-to-end inference pipeline: raw camera image -> per-cell piece counts."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import time

import numpy as np
import yaml

from oaq_state_detection.counting import (
    assign_detections_to_cells,
    count_per_cell,
    load_cells,
)
from oaq_state_detection.detection import PieceDetector
from oaq_state_detection.edge_cases import analyze_edge_cases
from oaq_state_detection.rectification import rectify_image


class BoardStatePipeline:
    def __init__(self, inference_config: dict) -> None:
        board_config_path = Path(inference_config["board_config"])
        self.board_config = yaml.safe_load(board_config_path.read_text())

        model_cfg = inference_config["model"]
        self.detector = PieceDetector(
            weights=model_cfg["weights"],
            fallback_weights=model_cfg.get("fallback_weights"),
            conf_threshold=model_cfg["conf_threshold"],
            iou_threshold=model_cfg["iou_threshold"],
            imgsz=model_cfg.get("imgsz"),
            device=model_cfg["device"],
        )
        self.class_names = {
            int(class_id): name for class_id, name in inference_config["class_names"].items()
        }
        self.output_size = tuple(self.board_config["rectification"]["output_size"])
        self.cells = load_cells(self.board_config, self.output_size)

        assignment_cfg = self.board_config.get("assignment", {})
        self.max_distance_px = assignment_cfg.get("max_distance_px")
        self.reject_outside_image = assignment_cfg.get("reject_outside_image", True)
        self.edge_case_config = inference_config.get("edge_cases", {})

    @classmethod
    def from_config_file(cls, config_path: str | Path) -> "BoardStatePipeline":
        config = yaml.safe_load(Path(config_path).read_text())
        return cls(config)

    def run(
        self,
        raw_image: np.ndarray,
        *,
        frame_id: int | str | None = None,
        capture_timestamp: float | None = None,
    ) -> dict:
        """Returns {"cells": {cell_id: {class_name: count}}}.

        Raises ValueError if the board's corner markers couldn't be located.
        """
        total_start = time.perf_counter()

        rectification_start = time.perf_counter()
        rectified = rectify_image(raw_image, self.board_config)
        rectification_end = time.perf_counter()
        if rectified is None:
            raise ValueError(
                "Could not detect all 4 board corner markers; check camera framing/lighting."
            )

        detection_start = time.perf_counter()
        detections = self.detector.detect(rectified)
        detection_end = time.perf_counter()

        counting_start = time.perf_counter()
        result = assign_detections_to_cells(
            detections,
            self.cells,
            image_size=self.output_size,
            valid_class_ids=set(self.class_names),
            max_distance_px=self.max_distance_px,
            reject_outside_image=self.reject_outside_image,
        )
        counts = count_per_cell(result.assignments, self.class_names)
        counting_end = time.perf_counter()

        rejected_by_reason = Counter(rejected.reason for rejected in result.rejected)
        accepted = [detection for items in result.assignments.values() for detection in items]
        edge_cases = analyze_edge_cases(
            detections,
            self.cells,
            self.output_size,
            self.edge_case_config,
            rejected_by_reason,
        )
        total_end = time.perf_counter()

        output = {
            "status": "uncertain" if edge_cases["uncertain"] else "ok",
            "counts_are_provisional": edge_cases["uncertain"],
            "cells": counts,
            "model": {
                "weights": str(self.detector.weights_path),
                "using_custom_fallback": self.detector.using_fallback,
            },
            "detections": {
                "total": len(detections),
                "accepted": result.accepted_count,
                "rejected": len(result.rejected),
                "rejected_by_reason": dict(rejected_by_reason),
                "mean_accepted_confidence": (
                    round(sum(d.confidence for d in accepted) / len(accepted), 4)
                    if accepted
                    else None
                ),
            },
            "latency_ms": {
                "rectification": _milliseconds(rectification_start, rectification_end),
                "detection": _milliseconds(detection_start, detection_end),
                "counting": _milliseconds(counting_start, counting_end),
                "total": _milliseconds(total_start, total_end),
            },
            "edge_cases": edge_cases,
        }
        if frame_id is not None:
            output["frame_id"] = frame_id
        if capture_timestamp is not None:
            output["capture_timestamp"] = capture_timestamp
        return output


def _milliseconds(start: float, end: float) -> float:
    return round((end - start) * 1000, 3)
