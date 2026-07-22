from oaq_state_detection.counting import Cell
from oaq_state_detection.detection import Detection
from oaq_state_detection.edge_cases import analyze_edge_cases


def test_edge_overlap_and_cell_tie_make_counts_provisional():
    cells = [Cell("left", (25, 50)), Cell("right", (75, 50))]
    detections = [
        Detection((0, 40, 55, 60), (49, 50), 0, 0.5),
        Detection((5, 42, 58, 62), (51, 52), 0, 0.9),
    ]

    result = analyze_edge_cases(
        detections,
        cells,
        (100, 100),
        {
            "edge_margin_px": 5,
            "cell_tie_margin_px": 5,
            "overlap_iou_threshold": 0.35,
            "low_confidence_threshold": 0.55,
            "rescan_frames": 3,
        },
        {"outside_image": 1},
    )

    assert result["uncertain"] is True
    assert result["recommended_action"] == "hold_state_and_rescan"
    assert result["reason_counts"] == {
        "near_outer_edge": 2,
        "ambiguous_between_cells": 2,
        "possible_stack_or_overlap": 1,
        "low_confidence": 1,
        "rejected_outside_image": 1,
    }
    assert result["fallback_plan"] == [
        "keep_last_confirmed_board_state",
        "capture_3_rescan_frames",
        "ask_child_to_move_cube_inside_cell_or_separate_stack",
    ]
    assert result["fully_hidden_stack_count_is_observable"] is False
