from oaq_state_detection.deployment import promote_checkpoint


def test_model_promotion_preserves_previous_custom_checkpoint(tmp_path):
    models = tmp_path / "models"
    first = tmp_path / "first.pt"
    second = tmp_path / "second.pt"
    first.write_bytes(b"first custom model")
    second.write_bytes(b"second custom model")

    first_result = promote_checkpoint(first, models, validate_model=False)
    assert (models / "best.pt").read_bytes() == b"first custom model"
    assert first_result["last_known_good"] is None

    second_result = promote_checkpoint(second, models, validate_model=False)
    assert (models / "best.pt").read_bytes() == b"second custom model"
    assert (models / "last_known_good.pt").read_bytes() == b"first custom model"
    assert second_result["last_known_good"] == str(models / "last_known_good.pt")
