import json

from oaq_state_detection.dataset import (
    create_annotation_record,
    load_cell_ids,
    load_records,
    validate_annotation_record,
    write_json,
)


def test_board_config_keeps_expected_cell_ids():
    assert load_cell_ids("configs/board.yaml") == [
        "quan_trai",
        "dan_tren_1",
        "dan_tren_2",
        "dan_tren_3",
        "dan_tren_4",
        "dan_tren_5",
        "dan_duoi_1",
        "dan_duoi_2",
        "dan_duoi_3",
        "dan_duoi_4",
        "dan_duoi_5",
        "quan_phai",
    ]


def test_annotation_template_is_unreviewed_and_valid(tmp_path):
    cell_ids = ["left", "right"]
    (tmp_path / "raw.jpg").write_bytes(b"raw")
    (tmp_path / "rectified.jpg").write_bytes(b"rectified")
    record = create_annotation_record(
        image_id="session_001_000001",
        session_id="session_001",
        cell_ids=cell_ids,
        raw_image_path="raw.jpg",
        rectified_image_path="rectified.jpg",
        rectification_ok=True,
    )

    errors, warnings = validate_annotation_record(record, cell_ids, data_root=tmp_path)
    assert errors == []
    assert warnings == ["session_001_000001: annotation has not been reviewed"]
    assert record["dataset_role"] == "auto"
    assert record["conditions"]["vertical_stack"] is False

    record["reviewed"] = True
    path = tmp_path / "annotation.json"
    write_json(path, record)
    assert load_records(path) == [record]
    assert json.loads(path.read_text(encoding="utf-8"))["cells"]["left"] == {
        "ordinary_piece": 0,
        "mandarin_piece": 0,
    }
