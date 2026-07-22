import json
import os
from pathlib import Path
import subprocess
import sys

from oaq_state_detection.dataset import create_annotation_record, load_cell_ids, write_json


def test_splitter_keeps_sessions_isolated_and_challenge_out_of_training(tmp_path):
    annotations = tmp_path / "annotations"
    output = tmp_path / "splits"
    cell_ids = load_cell_ids("configs/board.yaml")
    for session, role in (
        ("session_a", "auto"),
        ("session_b", "auto"),
        ("session_c", "auto"),
        ("messy_children", "challenge"),
    ):
        record = create_annotation_record(
            image_id=f"{session}_000001",
            session_id=session,
            cell_ids=cell_ids,
            raw_image_path=f"raw/{session}.jpg",
            rectified_image_path=f"rectified/{session}.jpg",
            rectification_ok=True,
            dataset_role=role,
        )
        record["reviewed"] = True
        write_json(annotations / f"{session}.json", record)

    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(Path.cwd() / "src")
    subprocess.run(
        [
            sys.executable,
            "scripts/create_dataset_splits.py",
            "--annotations",
            str(annotations),
            "--output",
            str(output),
        ],
        check=True,
        env=environment,
        capture_output=True,
        text=True,
    )

    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    split_sessions = manifest["sessions"]
    flattened = [session for sessions in split_sessions.values() for session in sessions]
    assert len(flattened) == len(set(flattened))
    assert split_sessions["challenge"] == ["messy_children"]
    assert "messy_children" not in split_sessions["train"]
