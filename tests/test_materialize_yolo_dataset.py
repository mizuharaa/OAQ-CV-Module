import json
import os
from pathlib import Path
import subprocess
import sys


def _record(image_id: str, session_id: str, image_path: str) -> dict:
    return {
        "image_id": image_id,
        "session_id": session_id,
        "image_path": image_path,
    }


def _write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )


def _run_materializer(tmp_path: Path) -> subprocess.CompletedProcess:
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(Path.cwd() / "src")
    return subprocess.run(
        [
            sys.executable,
            "scripts/materialize_yolo_dataset.py",
            "--splits",
            str(tmp_path / "splits"),
            "--data-root",
            str(tmp_path / "data"),
            "--label-root",
            str(tmp_path / "labels"),
            "--output",
            str(tmp_path / "dataset"),
        ],
        env=environment,
        capture_output=True,
        text=True,
    )


def test_materializer_builds_isolated_train_val_test_folders(tmp_path):
    records = {
        "train": [_record("train_1", "session_train", "rectified/train.jpg")],
        "val": [_record("val_1", "session_val", "rectified/val.jpg")],
        "test": [_record("test_1", "session_test", "rectified/test.jpg")],
    }
    for split, split_records in records.items():
        _write_jsonl(tmp_path / "splits" / f"{split}.jsonl", split_records)
        image = tmp_path / "data" / split_records[0]["image_path"]
        image.parent.mkdir(parents=True, exist_ok=True)
        image.write_bytes(f"unique-{split}".encode())
        label = tmp_path / "labels" / f"session_{split}" / f"{split}.txt"
        label.parent.mkdir(parents=True, exist_ok=True)
        label.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    result = _run_materializer(tmp_path)

    assert result.returncode == 0, result.stderr
    for split in records:
        assert (tmp_path / "dataset" / "images" / split / f"{split}_1.jpg").is_file()
        assert (tmp_path / "dataset" / "labels" / split / f"{split}_1.txt").is_file()


def test_materializer_rejects_identical_content_across_splits_before_copying(tmp_path):
    for split in ("train", "val", "test"):
        image_id = f"{split}_1"
        session_id = f"session_{split}"
        image_path = f"rectified/{split}.jpg"
        _write_jsonl(
            tmp_path / "splits" / f"{split}.jsonl",
            [_record(image_id, session_id, image_path)],
        )
        image = tmp_path / "data" / image_path
        image.parent.mkdir(parents=True, exist_ok=True)
        image.write_bytes(b"same-image" if split != "test" else b"different-image")
        label = tmp_path / "labels" / session_id / f"{split}.txt"
        label.parent.mkdir(parents=True, exist_ok=True)
        label.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    result = _run_materializer(tmp_path)

    assert result.returncode != 0
    assert "Data leakage: identical image content" in result.stderr
    assert not (tmp_path / "dataset" / "images" / "train" / "train_1.jpg").exists()
