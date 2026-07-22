from oaq_state_detection.evaluation import evaluate_board_states


def _record(image_id, left, right, *, latency=None, uncertain=False):
    record = {
        "image_id": image_id,
        "cells": {
            "left": {"ordinary_piece": left, "mandarin_piece": 0},
            "right": {"ordinary_piece": right, "mandarin_piece": 1},
        },
    }
    if latency is not None:
        record["latency_ms"] = {"total": latency}
    if uncertain:
        record["status"] = "uncertain"
        record["counts_are_provisional"] = True
    return record


def test_exact_board_evaluation_counts_whole_board_failures():
    truth = [_record("a", 2, 3), _record("b", 1, 4)]
    predictions = [_record("a", 2, 3, latency=10), _record("b", 1, 5, latency=20)]

    report = evaluate_board_states(truth, predictions, ["left", "right"])

    assert report["exact_boards"] == 1
    assert report["exact_board_accuracy"] == 0.5
    assert report["exact_cells"] == 3
    assert report["exact_cell_accuracy"] == 0.75
    assert report["failed_images"] == [{"image_id": "b", "incorrect_cells": ["right"]}]
    assert report["latency_ms"]["p50"] == 15.0
    assert report["latency_ms"]["p95"] == 19.5


def test_uncertain_exact_count_is_not_operationally_accepted():
    truth = [_record("a", 2, 3)]
    predictions = [_record("a", 2, 3, uncertain=True)]

    report = evaluate_board_states(truth, predictions, ["left", "right"])

    assert report["exact_board_accuracy"] == 1.0
    assert report["operational_acceptance_accuracy"] == 0.0
    assert report["uncertain_prediction_rate"] == 1.0
