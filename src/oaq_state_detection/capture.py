"""Reusable raw/rectified dataset capture persistence."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import time

import cv2

from oaq_state_detection.dataset import create_annotation_record, write_json
from oaq_state_detection.rectification import rectify_image


def save_capture(
    *,
    frame,
    capture_timestamp: float,
    board_config: dict,
    data_root: Path,
    session_id: str,
    capture_index: int,
    cell_ids: list[str],
    camera_source: str,
    dataset_role: str = "auto",
) -> dict:
    image_id = f"{session_id}_{capture_index:06d}"
    filename = f"{image_id}.jpg"
    raw_relative = Path("raw") / session_id / filename
    rectified_relative = Path("rectified") / session_id / filename
    raw_path = data_root / raw_relative
    rectified_path = data_root / rectified_relative
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    rectified_path.parent.mkdir(parents=True, exist_ok=True)

    if not cv2.imwrite(str(raw_path), frame):
        raise RuntimeError(f"Could not write raw capture: {raw_path}")

    started = time.perf_counter()
    rectified = rectify_image(frame, board_config)
    rectification_ms = round((time.perf_counter() - started) * 1000, 3)
    rectification_ok = rectified is not None
    if rectification_ok and not cv2.imwrite(str(rectified_path), rectified):
        raise RuntimeError(f"Could not write rectified capture: {rectified_path}")

    record = create_annotation_record(
        image_id=image_id,
        session_id=session_id,
        cell_ids=cell_ids,
        raw_image_path=raw_relative.as_posix(),
        rectified_image_path=rectified_relative.as_posix() if rectification_ok else None,
        rectification_ok=rectification_ok,
        dataset_role=dataset_role,
    )
    record["capture"] = {
        "captured_at_utc": datetime.fromtimestamp(capture_timestamp, tz=timezone.utc).isoformat(),
        "camera_source": camera_source,
        "raw_width": int(frame.shape[1]),
        "raw_height": int(frame.shape[0]),
        "rectification_ms": rectification_ms,
    }
    annotation_path = data_root / "annotations" / "pending" / f"{image_id}.json"
    write_json(annotation_path, record)

    metadata_path = data_root / "annotations" / "capture_metadata.jsonl"
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    with metadata_path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


def next_capture_index(data_root: Path, session_id: str) -> int:
    directory = data_root / "annotations" / "pending"
    indices = []
    for path in directory.glob(f"{session_id}_*.json"):
        try:
            indices.append(int(path.stem.rsplit("_", 1)[1]))
        except (IndexError, ValueError):
            continue
    return max(indices, default=-1) + 1
