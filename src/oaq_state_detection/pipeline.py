"""End-to-end inference pipeline: raw camera image -> per-cell piece counts."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from oaq_state_detection.counting import assign_to_nearest_cell, count_per_cell, load_cells
from oaq_state_detection.detection import PieceDetector
from oaq_state_detection.rectification import rectify_image


class BoardStatePipeline:
    def __init__(self, inference_config: dict) -> None:
        board_config_path = Path(inference_config["board_config"])
        self.board_config = yaml.safe_load(board_config_path.read_text())

        model_cfg = inference_config["model"]
        self.detector = PieceDetector(
            weights=model_cfg["weights"],
            fallback_weights=model_cfg["fallback_weights"],
            conf_threshold=model_cfg["conf_threshold"],
            iou_threshold=model_cfg["iou_threshold"],
            device=model_cfg["device"],
        )
        self.class_names = inference_config["class_names"]

    @classmethod
    def from_config_file(cls, config_path: str | Path) -> "BoardStatePipeline":
        config = yaml.safe_load(Path(config_path).read_text())
        return cls(config)

    def run(self, raw_image: np.ndarray) -> dict:
        """Returns {"cells": {cell_id: {class_name: count}}}.

        Raises ValueError if the board's corner markers couldn't be located.
        """
        rectified = rectify_image(raw_image, self.board_config)
        if rectified is None:
            raise ValueError(
                "Could not detect all 4 board corner markers; check camera framing/lighting."
            )

        detections = self.detector.detect(rectified)

        output_size = tuple(self.board_config["rectification"]["output_size"])
        cells = load_cells(self.board_config, output_size)
        assignments = assign_to_nearest_cell(detections, cells)
        counts = count_per_cell(assignments, self.class_names)

        return {"cells": counts}
