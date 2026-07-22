import cv2
import numpy as np
import pytest

pytest.importorskip("fastapi")
testclient = pytest.importorskip("fastapi.testclient")
api_module = pytest.importorskip("oaq_state_detection.api")


class FakePipeline:
    class Detector:
        weights_path = "models/test.pt"
        using_fallback = False

    detector = Detector()

    @classmethod
    def from_config_file(cls, _config_path):
        return cls()

    def run(self, image, *, frame_id=None):
        return {
            "status": "ok",
            "frame_id": frame_id,
            "shape": list(image.shape),
            "latency_ms": {"total": 1.0, "detection": 0.5},
        }


def test_http_api_keeps_pipeline_loaded_and_accepts_encoded_image(monkeypatch):
    monkeypatch.setattr(api_module, "BoardStatePipeline", FakePipeline)
    app = api_module.create_app("unused.yaml")
    encoded_ok, encoded = cv2.imencode(".jpg", np.zeros((20, 30, 3), dtype=np.uint8))
    assert encoded_ok

    with testclient.TestClient(app) as client:
        health = client.get("/health")
        response = client.post(
            "/v1/board-state",
            content=encoded.tobytes(),
            headers={"X-Image-ID": "test-frame"},
        )

    assert health.status_code == 200
    assert response.status_code == 200
    assert response.json()["frame_id"] == "test-frame"
    assert response.json()["shape"] == [20, 30, 3]
