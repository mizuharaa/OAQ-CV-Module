from pathlib import Path

import cv2
import numpy as np
import yaml

from oaq_state_detection.capture import save_capture
from oaq_state_detection.dataset import load_cell_ids


def test_capture_writes_raw_rectified_and_pending_annotation(tmp_path):
    board_config_path = Path("configs/board.yaml")
    board_config = yaml.safe_load(board_config_path.read_text(encoding="utf-8"))
    image = np.full((300, 600, 3), 255, dtype=np.uint8)
    marker_positions = {
        0: (20, 20),
        1: (500, 20),
        2: (500, 200),
        3: (20, 200),
    }
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    for marker_id, (x, y) in marker_positions.items():
        marker = cv2.aruco.generateImageMarker(dictionary, marker_id, 80)
        image[y : y + 80, x : x + 80] = cv2.cvtColor(marker, cv2.COLOR_GRAY2BGR)

    record = save_capture(
        frame=image,
        capture_timestamp=0,
        board_config=board_config,
        data_root=tmp_path,
        session_id="test_session",
        capture_index=0,
        cell_ids=load_cell_ids(board_config_path),
        camera_source="test",
        dataset_role="challenge",
    )

    assert record["rectification_ok"] is True
    assert record["reviewed"] is False
    assert record["dataset_role"] == "challenge"
    assert len(record["cells"]) == 12
    assert (tmp_path / record["raw_image_path"]).is_file()
    assert (tmp_path / record["image_path"]).is_file()
    assert (tmp_path / "annotations" / "pending" / "test_session_000000.json").is_file()
