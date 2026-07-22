from oaq_state_detection.counting.cells import (
    Cell,
    assign_detections_to_cells,
    assign_to_nearest_cell,
    count_per_cell,
)
from oaq_state_detection.detection.detector import Detection


def test_assign_and_count():
    cells = [Cell(id="a", center=(0, 0)), Cell(id="b", center=(100, 100))]
    detections = [
        Detection(bbox=(0, 0, 2, 2), center=(1, 1), class_id=0, confidence=0.9),
        Detection(bbox=(98, 98, 102, 102), center=(100, 100), class_id=1, confidence=0.8),
        Detection(bbox=(97, 97, 101, 101), center=(99, 99), class_id=0, confidence=0.7),
    ]
    class_names = {0: "ordinary_piece", 1: "mandarin_piece"}

    assignments = assign_to_nearest_cell(detections, cells)
    counts = count_per_cell(assignments, class_names)

    assert counts["a"] == {"ordinary_piece": 1, "mandarin_piece": 0}
    assert counts["b"] == {"ordinary_piece": 1, "mandarin_piece": 1}


def test_safe_assignment_rejects_unknown_outside_and_far_detections():
    cells = [Cell(id="a", center=(25, 25)), Cell(id="b", center=(75, 25))]
    detections = [
        Detection(bbox=(20, 20, 30, 30), center=(25, 25), class_id=0, confidence=0.9),
        Detection(bbox=(20, 20, 30, 30), center=(25, 25), class_id=99, confidence=0.9),
        Detection(bbox=(-5, 20, 5, 30), center=(-1, 25), class_id=0, confidence=0.9),
        Detection(bbox=(45, 85, 55, 95), center=(50, 90), class_id=0, confidence=0.9),
    ]

    result = assign_detections_to_cells(
        detections,
        cells,
        image_size=(100, 100),
        valid_class_ids={0, 1},
        max_distance_px=40,
    )

    assert result.accepted_count == 1
    assert [rejected.reason for rejected in result.rejected] == [
        "unknown_class",
        "outside_board_image",
        "too_far_from_cell",
    ]


def test_counting_ignores_unknown_class_ids():
    detection = Detection(bbox=(0, 0, 2, 2), center=(1, 1), class_id=99, confidence=0.9)
    counts = count_per_cell({"a": [detection]}, {0: "ordinary_piece", 1: "mandarin_piece"})
    assert counts["a"] == {"ordinary_piece": 0, "mandarin_piece": 0}
