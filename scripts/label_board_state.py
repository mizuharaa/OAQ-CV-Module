"""Interactively enter exact ordinary/Mandarin counts for one captured board."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from oaq_state_detection.dataset import (
    DATASET_ROLES,
    EDGE_CONDITIONS,
    PIECE_CLASSES,
    load_cell_ids,
    write_json,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotation", required=True, help="Pending annotation JSON file")
    parser.add_argument("--board-config", default="configs/board.yaml")
    parser.add_argument("--dataset-role", choices=DATASET_ROLES, default=None)
    parser.add_argument(
        "--condition",
        action="append",
        choices=EDGE_CONDITIONS,
        default=[],
        help="Repeat for each photographed edge/stack/occlusion condition",
    )
    parser.add_argument(
        "--allow-unrectified",
        action="store_true",
        help="Allow labeling a capture whose ArUco rectification failed",
    )
    args = parser.parse_args()

    path = Path(args.annotation)
    record = json.loads(path.read_text(encoding="utf-8"))
    if args.dataset_role is not None:
        record["dataset_role"] = args.dataset_role
    for condition in args.condition:
        record.setdefault("conditions", {})[condition] = True
    cell_ids = load_cell_ids(args.board_config)
    if not record.get("rectification_ok", True) and not args.allow_unrectified:
        raise SystemExit(
            "This capture was not rectified. Use another capture or pass "
            "--allow-unrectified intentionally."
        )

    print(f"Image: {record.get('image_id')}")
    print("Enter: ordinary,mandarin. Press Enter to keep the displayed values.")
    print("Examples: 5,0   or   0,1")
    for cell_id in cell_ids:
        existing = record["cells"][cell_id]
        default = ",".join(str(existing[class_name]) for class_name in PIECE_CLASSES)
        while True:
            value = input(f"{cell_id} [{default}]: ").strip()
            if not value:
                break
            try:
                counts = [int(part.strip()) for part in value.split(",")]
            except ValueError:
                print("Use two non-negative integers, for example 5,0")
                continue
            if len(counts) != len(PIECE_CLASSES) or any(count < 0 for count in counts):
                print("Use two non-negative integers, for example 5,0")
                continue
            record["cells"][cell_id] = dict(zip(PIECE_CLASSES, counts))
            break

    ordinary_total = sum(record["cells"][cell_id]["ordinary_piece"] for cell_id in cell_ids)
    mandarin_total = sum(record["cells"][cell_id]["mandarin_piece"] for cell_id in cell_ids)
    print(f"Totals: ordinary={ordinary_total}, mandarin={mandarin_total}")
    if input("Mark this annotation reviewed and save? [y/N]: ").strip().lower() != "y":
        raise SystemExit("Not saved")

    record["reviewed"] = True
    record["usable"] = True
    record["reviewed_at_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(path, record)
    print(f"Saved reviewed annotation: {path}")


if __name__ == "__main__":
    main()
