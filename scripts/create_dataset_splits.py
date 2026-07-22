"""Create train/val/test image manifests grouped by capture session."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random

from oaq_state_detection.dataset import (
    load_cell_ids,
    load_records,
    validate_annotation_record,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--board-config", default="configs/board.yaml")
    parser.add_argument("--output", default="data/splits")
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if not 0 <= args.val_ratio < 1 or not 0 <= args.test_ratio < 1:
        parser.error("split ratios must be in [0, 1)")
    if args.val_ratio + args.test_ratio >= 1:
        parser.error("val-ratio + test-ratio must be less than 1")

    records = [
        record
        for record in load_records(args.annotations)
        if record.get("reviewed") is True
        and record.get("usable", True)
        and isinstance(record.get("image_path"), str)
    ]
    cell_ids = load_cell_ids(args.board_config)
    errors = [
        error
        for record in records
        for error in validate_annotation_record(record, cell_ids, require_reviewed=True)[0]
    ]
    if errors:
        for error in errors:
            print(f"ERROR: {error}")
        raise SystemExit("Reviewed annotations must be fixed before splitting")

    by_session: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        by_session[record["session_id"]].append(record)
    if not by_session:
        raise SystemExit("No reviewed, usable records with image paths found")

    split_sessions = {name: [] for name in ("train", "val", "test", "challenge")}
    automatic_sessions = []
    for session, session_records in sorted(by_session.items()):
        explicit_roles = {
            record.get("dataset_role", "auto")
            for record in session_records
            if record.get("dataset_role", "auto") != "auto"
        }
        if len(explicit_roles) > 1:
            raise SystemExit(
                f"Session {session} has conflicting dataset roles: {sorted(explicit_roles)}"
            )
        if explicit_roles:
            split_sessions[explicit_roles.pop()].append(session)
        else:
            automatic_sessions.append(session)

    random.Random(args.seed).shuffle(automatic_sessions)
    test_count, val_count = _split_counts(len(automatic_sessions), args.test_ratio, args.val_ratio)
    split_sessions["test"].extend(automatic_sessions[:test_count])
    split_sessions["val"].extend(automatic_sessions[test_count : test_count + val_count])
    split_sessions["train"].extend(automatic_sessions[test_count + val_count :])

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    manifest = {"seed": args.seed, "sessions": {}, "images": {}}
    for split_name in ("train", "val", "test", "challenge"):
        selected_sessions = sorted(split_sessions[split_name])
        selected_records = sorted(
            (record for session in selected_sessions for record in by_session[session]),
            key=lambda record: record["image_id"],
        )
        image_paths = [record["image_path"] for record in selected_records]
        (output / f"{split_name}.txt").write_text(
            "".join(f"{path}\n" for path in image_paths), encoding="utf-8"
        )
        (output / f"{split_name}.jsonl").write_text(
            "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in selected_records),
            encoding="utf-8",
        )
        manifest["sessions"][split_name] = selected_sessions
        manifest["images"][split_name] = len(image_paths)

    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


def _split_counts(total: int, test_ratio: float, val_ratio: float) -> tuple[int, int]:
    test = round(total * test_ratio)
    val = round(total * val_ratio)
    if test_ratio > 0 and total >= 3:
        test = max(test, 1)
    if val_ratio > 0 and total - test >= 2:
        val = max(val, 1)
    while test + val >= total and (test > 0 or val > 0):
        if val >= test and val > 0:
            val -= 1
        elif test > 0:
            test -= 1
    return test, val


if __name__ == "__main__":
    main()
