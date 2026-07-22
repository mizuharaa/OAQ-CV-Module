"""Capture raw + rectified OAQ images and create pending count annotations."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import time

import cv2
import yaml

from oaq_state_detection.capture import next_capture_index, save_capture
from oaq_state_detection.dataset import DATASET_ROLES, load_cell_ids


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--board-config", default="configs/board.yaml")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--session", default=None, help="Default: UTC timestamp")
    parser.add_argument(
        "--dataset-role",
        choices=DATASET_ROLES,
        default="auto",
        help="Use challenge for deliberate child/edge/stack stress sessions",
    )
    parser.add_argument("--camera", default="0", help="Camera index or stream/device path")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument(
        "--count", type=int, default=0, help="Automatically save N frames; 0 is interactive"
    )
    parser.add_argument("--interval", type=float, default=1.0, help="Seconds between auto captures")
    parser.add_argument("--no-preview", action="store_true", help="Only valid with --count")
    args = parser.parse_args()

    if args.count < 0:
        parser.error("--count must be zero or positive")
    if args.no_preview and args.count == 0:
        parser.error("--no-preview requires --count greater than zero")

    board_config_path = Path(args.board_config)
    board_config = yaml.safe_load(board_config_path.read_text(encoding="utf-8"))
    cell_ids = load_cell_ids(board_config_path)
    data_root = Path(args.data_root)
    session_id = args.session or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    capture = cv2.VideoCapture(_camera_source(args.camera))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open camera: {args.camera}")
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    capture.set(cv2.CAP_PROP_FPS, args.fps)
    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    next_index = next_capture_index(data_root, session_id)
    saved = 0
    last_auto_capture = float("-inf")
    print(f"Session: {session_id}")
    if args.count == 0:
        print("Press S or Space to save; Q or Esc to quit.")

    try:
        while args.count == 0 or saved < args.count:
            ok, frame = capture.read()
            capture_timestamp = time.time()
            if not ok or frame is None:
                print("warning: camera returned no frame")
                time.sleep(0.02)
                continue

            should_save = False
            if args.count > 0:
                now = time.perf_counter()
                should_save = now - last_auto_capture >= args.interval
                if should_save:
                    last_auto_capture = now

            if not args.no_preview:
                preview = frame.copy()
                cv2.putText(
                    preview,
                    f"session={session_id} saved={saved}",
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2,
                )
                cv2.imshow("OAQ dataset capture", preview)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if args.count == 0 and key in (ord("s"), ord(" ")):
                    should_save = True

            if should_save:
                record = save_capture(
                    frame=frame,
                    capture_timestamp=capture_timestamp,
                    board_config=board_config,
                    data_root=data_root,
                    session_id=session_id,
                    capture_index=next_index,
                    cell_ids=cell_ids,
                    camera_source=args.camera,
                    dataset_role=args.dataset_role,
                )
                status = "rectified" if record["rectification_ok"] else "markers missing"
                print(f"saved {record['image_id']} ({status})")
                saved += 1
                next_index += 1
    finally:
        capture.release()
        cv2.destroyAllWindows()

    print(f"Saved {saved} capture(s) to {data_root}")


def _camera_source(value: str) -> int | str:
    return int(value) if value.isdigit() else value


if __name__ == "__main__":
    main()
