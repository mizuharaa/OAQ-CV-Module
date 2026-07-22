"""Copy leakage-safe split manifests and YOLO labels into Ultralytics folders."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import shutil

from oaq_state_detection.dataset import load_records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", default="data/splits")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--label-root", default="data/yolo_labels")
    parser.add_argument("--output", default="data/dataset")
    args = parser.parse_args()

    split_root = Path(args.splits)
    data_root = Path(args.data_root)
    label_root = Path(args.label_root)
    output_root = Path(args.output)
    seen_images: set[str] = set()
    seen_content: dict[str, tuple[str, str]] = {}
    seen_sessions: dict[str, str] = {}
    prepared: dict[str, int] = {}
    copy_jobs: list[tuple[Path, Path, Path, Path]] = []

    for split in ("train", "val", "test"):
        records = load_records(split_root / f"{split}.jsonl")
        image_output = output_root / "images" / split
        label_output = output_root / "labels" / split
        _require_empty(image_output)
        _require_empty(label_output)

        for record in records:
            image_id = record["image_id"]
            session_id = record["session_id"]
            if image_id in seen_images:
                raise SystemExit(f"Data leakage: duplicate image_id across splits: {image_id}")
            previous_split = seen_sessions.get(session_id)
            if previous_split is not None and previous_split != split:
                raise SystemExit(
                    f"Data leakage: session {session_id} occurs in {previous_split} and {split}"
                )
            seen_images.add(image_id)
            seen_sessions[session_id] = split

            source_image = data_root / record["image_path"]
            source_label = label_root / session_id / f"{Path(record['image_path']).stem}.txt"
            if not source_image.is_file():
                raise SystemExit(f"Missing rectified image: {source_image}")
            if not source_label.is_file():
                raise SystemExit(f"Missing YOLO label: {source_label}")
            _validate_yolo_label(source_label)

            digest = _sha256(source_image)
            if digest in seen_content:
                previous_id, previous_split = seen_content[digest]
                raise SystemExit(
                    "Data leakage: identical image content occurs in "
                    f"{previous_split}/{previous_id} and {split}/{image_id}"
                )
            seen_content[digest] = (image_id, split)

            copy_jobs.append(
                (
                    source_image,
                    image_output / f"{image_id}{source_image.suffix.lower()}",
                    source_label,
                    label_output / f"{image_id}.txt",
                )
            )
        prepared[split] = len(records)

    for source_image, target_image, source_label, target_label in copy_jobs:
        target_image.parent.mkdir(parents=True, exist_ok=True)
        target_label.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_image, target_image)
        shutil.copy2(source_label, target_label)

    print(f"Prepared leakage-safe YOLO dataset: {prepared}")


def _require_empty(directory: Path) -> None:
    existing = [path for path in directory.glob("*") if path.name != ".gitkeep"]
    if existing:
        raise SystemExit(
            f"Refusing to mix or overwrite an existing split: {directory}. "
            "Archive/clear it explicitly first."
        )


def _validate_yolo_label(path: Path) -> None:
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 5:
            raise SystemExit(f"Invalid YOLO detection label at {path}:{line_number}")
        try:
            class_id = int(parts[0])
            x, y, width, height = (float(value) for value in parts[1:])
        except ValueError as error:
            raise SystemExit(f"Invalid number at {path}:{line_number}: {error}") from error
        if class_id not in (0, 1):
            raise SystemExit(f"Unknown class {class_id} at {path}:{line_number}")
        if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < width <= 1 and 0 < height <= 1):
            raise SystemExit(f"YOLO box outside normalized range at {path}:{line_number}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as image_file:
        for chunk in iter(lambda: image_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    main()
