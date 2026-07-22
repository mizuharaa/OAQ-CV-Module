import sys
import types

import pytest

from oaq_state_detection.detection.detector import PieceDetector


def test_detector_requires_a_trained_oaq_checkpoint(tmp_path):
    with pytest.raises(FileNotFoundError, match="stock YOLO weights are not"):
        PieceDetector(tmp_path / "missing.pt")


def test_detector_uses_only_an_existing_custom_fallback(tmp_path, monkeypatch):
    fallback = tmp_path / "last_known_good.pt"
    fallback.write_bytes(b"custom checkpoint placeholder")

    class FakeYolo:
        def __init__(self, weights):
            self.weights = weights

    module = types.ModuleType("ultralytics")
    module.YOLO = FakeYolo
    monkeypatch.setitem(sys.modules, "ultralytics", module)

    detector = PieceDetector(
        tmp_path / "best.pt",
        fallback_weights=fallback,
    )

    assert detector.using_fallback is True
    assert detector.weights_path == fallback
    assert detector.model.weights == str(fallback)


def test_detector_uses_custom_fallback_when_primary_cannot_load(tmp_path, monkeypatch):
    primary = tmp_path / "best.pt"
    fallback = tmp_path / "last_known_good.pt"
    primary.write_bytes(b"broken primary")
    fallback.write_bytes(b"valid custom fallback")

    class FakeYolo:
        def __init__(self, weights):
            if weights == str(primary):
                raise ValueError("corrupt checkpoint")
            self.weights = weights

    module = types.ModuleType("ultralytics")
    module.YOLO = FakeYolo
    monkeypatch.setitem(sys.modules, "ultralytics", module)

    detector = PieceDetector(primary, fallback_weights=fallback)

    assert detector.using_fallback is True
    assert detector.weights_path == fallback
