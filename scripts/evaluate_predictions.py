"""Evaluate predicted OAQ counts against reviewed exact-board ground truth."""

from __future__ import annotations

import argparse
import json

from oaq_state_detection.dataset import (
    load_cell_ids,
    load_records,
    validate_annotation_record,
)
from oaq_state_detection.evaluation import evaluate_board_states


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ground-truth", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--board-config", default="configs/board.yaml")
    parser.add_argument("--output", default=None, help="Optional JSON report path")
    args = parser.parse_args()

    cell_ids = load_cell_ids(args.board_config)
    ground_truth = load_records(args.ground_truth)
    predictions = load_records(args.predictions)

    reviewed_truth = [
        record
        for record in ground_truth
        if record.get("reviewed") is True and record.get("usable", True)
    ]
    skipped = len(ground_truth) - len(reviewed_truth)
    if skipped:
        print(f"Skipping {skipped} unreviewed or unusable ground-truth record(s)")
    if not reviewed_truth:
        raise SystemExit("No reviewed, usable ground-truth records found")

    errors: list[str] = []
    for record in reviewed_truth:
        record_errors, _ = validate_annotation_record(record, cell_ids, require_reviewed=True)
        errors.extend(record_errors)
    if errors:
        for error in errors:
            print(f"ERROR: {error}")
        raise SystemExit("Ground truth validation failed")
    report = evaluate_board_states(reviewed_truth, predictions, cell_ids)
    rendered = json.dumps(report, indent=2, ensure_ascii=False)
    print(rendered)
    if args.output:
        from pathlib import Path

        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
