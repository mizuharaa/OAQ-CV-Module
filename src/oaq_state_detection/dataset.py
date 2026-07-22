"""Dataset annotation contracts shared by capture, validation, and evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

PIECE_CLASSES = ("ordinary_piece", "mandarin_piece")
DATASET_ROLES = ("auto", "train", "val", "test", "challenge")
EDGE_CONDITIONS = (
    "cube_on_outer_edge",
    "cube_between_cells",
    "vertical_stack",
    "partially_occluded_cube",
    "uncertain_count",
)


def load_cell_ids(board_config_path: str | Path) -> list[str]:
    config = yaml.safe_load(Path(board_config_path).read_text(encoding="utf-8"))
    cell_ids = [entry["id"] for entry in config["cells"]]
    if not cell_ids:
        raise ValueError("Board configuration contains no cells")
    if len(cell_ids) != len(set(cell_ids)):
        raise ValueError("Board configuration contains duplicate cell IDs")
    return cell_ids


def empty_cell_counts(cell_ids: list[str]) -> dict[str, dict[str, int]]:
    return {cell_id: {class_name: 0 for class_name in PIECE_CLASSES} for cell_id in cell_ids}


def create_annotation_record(
    *,
    image_id: str,
    session_id: str,
    cell_ids: list[str],
    raw_image_path: str,
    rectified_image_path: str | None,
    rectification_ok: bool,
    dataset_role: str = "auto",
) -> dict[str, Any]:
    """Create a safe, explicitly unreviewed annotation template."""
    return {
        "schema_version": 1,
        "image_id": image_id,
        "session_id": session_id,
        "dataset_role": dataset_role,
        "raw_image_path": raw_image_path,
        "image_path": rectified_image_path,
        "rectification_ok": rectification_ok,
        "reviewed": False,
        "usable": rectification_ok,
        "conditions": {
            "lighting": "unknown",
            "child_hand_present": False,
            "robot_hand_present": False,
            "motion_present": False,
            "glare_present": False,
            "cube_on_outer_edge": False,
            "cube_between_cells": False,
            "vertical_stack": False,
            "partially_occluded_cube": False,
            "uncertain_count": False,
            "notes": "",
        },
        "cells": empty_cell_counts(cell_ids),
    }


def load_records(source: str | Path) -> list[dict[str, Any]]:
    """Load records from a JSON file, JSONL file, or directory of JSON files."""
    source = Path(source)
    if not source.exists():
        raise FileNotFoundError(f"Annotation source not found: {source}")
    if source.is_dir():
        records: list[dict[str, Any]] = []
        for path in sorted(source.rglob("*.json")):
            records.extend(_load_json_file(path))
        for path in sorted(source.rglob("*.jsonl")):
            records.extend(_load_jsonl_file(path))
        return records
    if source.suffix.lower() == ".jsonl":
        return _load_jsonl_file(source)
    if source.suffix.lower() == ".json":
        return _load_json_file(source)
    raise ValueError(f"Expected .json, .jsonl, or directory: {source}")


def validate_annotation_record(
    record: dict[str, Any],
    cell_ids: list[str],
    *,
    data_root: str | Path | None = None,
    require_reviewed: bool = False,
) -> tuple[list[str], list[str]]:
    """Return (errors, warnings) for one board-state annotation."""
    errors: list[str] = []
    warnings: list[str] = []
    image_id = record.get("image_id")
    prefix = str(image_id or "<missing image_id>")

    if not isinstance(image_id, str) or not image_id.strip():
        errors.append(f"{prefix}: image_id must be a non-empty string")
    if not isinstance(record.get("session_id"), str) or not record["session_id"].strip():
        errors.append(f"{prefix}: session_id must be a non-empty string")
    if record.get("dataset_role", "auto") not in DATASET_ROLES:
        errors.append(f"{prefix}: dataset_role must be one of {', '.join(DATASET_ROLES)}")

    reviewed = record.get("reviewed")
    if not isinstance(reviewed, bool):
        errors.append(f"{prefix}: reviewed must be true or false")
    elif not reviewed:
        message = f"{prefix}: annotation has not been reviewed"
        (errors if require_reviewed else warnings).append(message)

    cells = record.get("cells")
    if not isinstance(cells, dict):
        errors.append(f"{prefix}: cells must be an object")
    else:
        expected = set(cell_ids)
        actual = set(cells)
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        if missing:
            errors.append(f"{prefix}: missing cells: {', '.join(missing)}")
        if extra:
            errors.append(f"{prefix}: unknown cells: {', '.join(extra)}")
        for cell_id in sorted(expected & actual):
            counts = cells[cell_id]
            if not isinstance(counts, dict):
                errors.append(f"{prefix}: {cell_id} counts must be an object")
                continue
            missing_classes = set(PIECE_CLASSES) - set(counts)
            extra_classes = set(counts) - set(PIECE_CLASSES)
            if missing_classes:
                errors.append(
                    f"{prefix}: {cell_id} missing classes: {', '.join(sorted(missing_classes))}"
                )
            if extra_classes:
                errors.append(
                    f"{prefix}: {cell_id} unknown classes: {', '.join(sorted(extra_classes))}"
                )
            for class_name in PIECE_CLASSES:
                count = counts.get(class_name)
                if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                    errors.append(
                        f"{prefix}: {cell_id}.{class_name} must be a non-negative integer"
                    )

    if data_root is not None:
        data_root = Path(data_root)
        for key in ("raw_image_path", "image_path"):
            value = record.get(key)
            if value is None and key == "image_path" and not record.get("rectification_ok", True):
                continue
            if not isinstance(value, str) or not value:
                errors.append(f"{prefix}: {key} must be a path string")
            elif not (data_root / value).is_file():
                errors.append(f"{prefix}: file does not exist: {data_root / value}")

    return errors, warnings


def write_json(path: str | Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _load_json_file(path: Path) -> list[dict[str, Any]]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(value, list):
        return value
    if isinstance(value, dict):
        return [value]
    raise ValueError(f"JSON root must be an object or list: {path}")


def _load_jsonl_file(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"Expected JSON object at {path}:{line_number}")
        records.append(value)
    return records
