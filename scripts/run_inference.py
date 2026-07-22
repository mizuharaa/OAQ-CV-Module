"""CLI: run the board-state inference pipeline on a single image."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from oaq_state_detection.pipeline import BoardStatePipeline


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, help="Path to a raw camera image")
    parser.add_argument(
        "--config", default="configs/inference.yaml", help="Path to inference config"
    )
    parser.add_argument("--image-id", default=None, help="ID used by the exact-board evaluator")
    parser.add_argument("--output-jsonl", default=None, help="Append the result to this JSONL file")
    args = parser.parse_args()

    image = cv2.imread(args.image)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {args.image}")

    pipeline = BoardStatePipeline.from_config_file(args.config)
    result = pipeline.run(image, frame_id=args.image_id or Path(args.image).stem)
    result["image_id"] = str(args.image_id or Path(args.image).stem)
    result["image_path"] = args.image

    print(json.dumps(result, indent=2))
    if args.output_jsonl:
        output = Path(args.output_jsonl)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("a", encoding="utf-8") as file:
            file.write(json.dumps(result, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
