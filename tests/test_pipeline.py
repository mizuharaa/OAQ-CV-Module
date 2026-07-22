import numpy as np

from oaq_state_detection.counting import Cell
from oaq_state_detection.detection import Detection
from oaq_state_detection.pipeline import BoardStatePipeline


class FakeDetector:
    weights_path = "models/test.pt"
    using_fallback = False

    def detect(self, _image):
        return [
            Detection((20, 20, 30, 30), (25, 25), 0, 0.9),
            Detection((20, 20, 30, 30), (25, 25), 99, 0.8),
        ]


def test_pipeline_reports_counts_rejections_and_stage_latency(monkeypatch):
    monkeypatch.setattr("oaq_state_detection.pipeline.rectify_image", lambda image, _config: image)
    pipeline = BoardStatePipeline.__new__(BoardStatePipeline)
    pipeline.board_config = {}
    pipeline.detector = FakeDetector()
    pipeline.class_names = {0: "ordinary_piece", 1: "mandarin_piece"}
    pipeline.output_size = (100, 100)
    pipeline.cells = [Cell("cell", (25, 25))]
    pipeline.max_distance_px = None
    pipeline.reject_outside_image = True
    pipeline.edge_case_config = {
        "edge_margin_px": 5,
        "cell_tie_margin_px": 1,
        "overlap_iou_threshold": 0.35,
        "low_confidence_threshold": 0.5,
    }

    result = pipeline.run(np.zeros((100, 100, 3), dtype=np.uint8), frame_id="frame-1")

    assert result["status"] == "uncertain"
    assert result["counts_are_provisional"] is True
    assert result["frame_id"] == "frame-1"
    assert result["cells"]["cell"] == {
        "ordinary_piece": 1,
        "mandarin_piece": 0,
    }
    assert result["detections"]["accepted"] == 1
    assert result["detections"]["rejected_by_reason"] == {"unknown_class": 1}
    assert result["edge_cases"]["reason_counts"]["rejected_unknown_class"] == 1
    assert result["model"]["using_custom_fallback"] is False
    assert set(result["latency_ms"]) == {
        "rectification",
        "detection",
        "counting",
        "total",
    }
