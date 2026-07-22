"""Exact-board evaluation for OAQ board-state predictions."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from oaq_state_detection.dataset import PIECE_CLASSES


def evaluate_board_states(
    ground_truth: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
    cell_ids: list[str],
) -> dict[str, Any]:
    """Compare complete board states; a board passes only when all cells match."""
    truth_by_id = _index_unique(ground_truth, "ground truth")
    prediction_by_id = _index_unique(predictions, "prediction")

    exact_boards = 0
    exact_cells = 0
    total_cells = len(truth_by_id) * len(cell_ids)
    absolute_error = defaultdict(int)
    count_samples = defaultdict(int)
    failed_images: list[dict[str, Any]] = []
    missing_predictions: list[str] = []
    latencies: list[float] = []
    uncertain_predictions = 0
    custom_fallback_predictions = 0
    operationally_accepted_boards = 0

    for image_id, truth in truth_by_id.items():
        prediction = prediction_by_id.get(image_id)
        if prediction is None:
            missing_predictions.append(image_id)
            failed_images.append({"image_id": image_id, "incorrect_cells": list(cell_ids)})
            continue

        is_uncertain = (
            prediction.get("status") == "uncertain"
            or prediction.get("counts_are_provisional") is True
        )
        if is_uncertain:
            uncertain_predictions += 1
        if prediction.get("model", {}).get("using_custom_fallback") is True:
            custom_fallback_predictions += 1

        latency = prediction.get("latency_ms", {}).get("total")
        if isinstance(latency, int | float) and not isinstance(latency, bool):
            latencies.append(float(latency))

        incorrect_cells: list[str] = []
        predicted_cells = prediction.get("cells", {})
        for cell_id in cell_ids:
            truth_counts = truth["cells"][cell_id]
            predicted_counts = predicted_cells.get(cell_id, {})
            cell_correct = True
            for class_name in PIECE_CLASSES:
                expected = truth_counts[class_name]
                actual = predicted_counts.get(class_name, 0)
                if isinstance(actual, bool) or not isinstance(actual, int | float):
                    actual = 0
                absolute_error[class_name] += abs(expected - actual)
                count_samples[class_name] += 1
                if actual != expected:
                    cell_correct = False
            if cell_correct:
                exact_cells += 1
            else:
                incorrect_cells.append(cell_id)

        if not incorrect_cells:
            exact_boards += 1
            if not is_uncertain:
                operationally_accepted_boards += 1
        else:
            failed_images.append({"image_id": image_id, "incorrect_cells": incorrect_cells})

    total_boards = len(truth_by_id)
    return {
        "total_boards": total_boards,
        "exact_boards": exact_boards,
        "exact_board_accuracy": _ratio(exact_boards, total_boards),
        "operationally_accepted_boards": operationally_accepted_boards,
        "operational_acceptance_accuracy": _ratio(operationally_accepted_boards, total_boards),
        "uncertain_predictions": uncertain_predictions,
        "uncertain_prediction_rate": _ratio(uncertain_predictions, total_boards),
        "custom_fallback_predictions": custom_fallback_predictions,
        "custom_fallback_prediction_rate": _ratio(custom_fallback_predictions, total_boards),
        "total_cells": total_cells,
        "exact_cells": exact_cells,
        "exact_cell_accuracy": _ratio(exact_cells, total_cells),
        "count_mae": {
            class_name: round(absolute_error[class_name] / count_samples[class_name], 4)
            if count_samples[class_name]
            else None
            for class_name in PIECE_CLASSES
        },
        "missing_predictions": sorted(missing_predictions),
        "unexpected_predictions": sorted(set(prediction_by_id) - set(truth_by_id)),
        "failed_images": failed_images,
        "latency_ms": {
            "samples": len(latencies),
            "p50": _percentile(latencies, 50),
            "p95": _percentile(latencies, 95),
            "maximum": round(max(latencies), 3) if latencies else None,
        },
    }


def _index_unique(records: list[dict[str, Any]], label: str) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    for record in records:
        image_id = record.get("image_id", record.get("frame_id"))
        if not isinstance(image_id, str | int):
            raise ValueError(f"{label} record is missing image_id")
        image_id = str(image_id)
        if image_id in indexed:
            raise ValueError(f"Duplicate {label} image_id: {image_id}")
        indexed[image_id] = record
    return indexed


def _ratio(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 4) if denominator else None


def _percentile(values: list[float], percentile: int) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile / 100
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    value = ordered[lower] * (1 - fraction) + ordered[upper] * fraction
    return round(value, 3)
