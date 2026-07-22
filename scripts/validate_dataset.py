"""Validate OAQ board-state annotations and referenced image files."""

from __future__ import annotations

import argparse

from oaq_state_detection.dataset import (
    load_cell_ids,
    load_records,
    validate_annotation_record,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", default="data/annotations/pending")
    parser.add_argument("--board-config", default="configs/board.yaml")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--require-reviewed", action="store_true")
    args = parser.parse_args()

    cell_ids = load_cell_ids(args.board_config)
    records = load_records(args.annotations)
    errors: list[str] = []
    warnings: list[str] = []
    seen_ids: set[str] = set()

    for record in records:
        image_id = record.get("image_id")
        if image_id in seen_ids:
            errors.append(f"{image_id}: duplicate image_id")
        if isinstance(image_id, str):
            seen_ids.add(image_id)
        record_errors, record_warnings = validate_annotation_record(
            record,
            cell_ids,
            data_root=args.data_root,
            require_reviewed=args.require_reviewed,
        )
        errors.extend(record_errors)
        warnings.extend(record_warnings)

    for warning in warnings:
        print(f"WARNING: {warning}")
    for error in errors:
        print(f"ERROR: {error}")
    print(f"Validated {len(records)} records: {len(errors)} errors, {len(warnings)} warnings")
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
