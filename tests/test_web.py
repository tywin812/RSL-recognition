import json
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient
from omegaconf import OmegaConf

import rsl.web.app as web_app
from rsl.web.app import create_app

CLASSES = ["привет", "пока", "да", "нет", "спасибо"]


class FakePredictor:
    classes = CLASSES
    has_rgb = False
    skeleton_providers = ["CPUExecutionProvider"]
    rgb_providers = None

    def __init__(self) -> None:
        self.calls: list[tuple[Path, str, int]] = []
        self.closed = False
        self.warmed = False

    def warmup(self) -> None:
        self.warmed = True

    def predict_video(self, path: str | Path, mode: str = "fast", top_k: int = 5) -> dict:
        self.calls.append((Path(path), mode, top_k))
        return {
            "top_k": [{"word": "привет", "prob": 0.9}][:top_k],
            "latency_ms": 1.0,
            "mode": mode,
            "hands_detected": True,
            "timings_ms": {},
        }

    def close(self) -> None:
        self.closed = True


class FakeStreamRecognizer:
    def __init__(self, predictor, mode: str = "fast", **kwargs) -> None:
        self.predictor = predictor
        self.mode = mode
        self.kwargs = kwargs
        self.pushes = 0
        self.resets = 0

    def push(self, frame: np.ndarray, timestamp_ms: int) -> dict:
        self.pushes += 1
        return {
            "status": "gesture",
            "word": "привет",
            "prob": 0.9,
            "new_word": self.pushes == 1,
            "top_k": [{"word": "привет", "prob": 0.9}],
            "latency_ms": 1.0,
        }

    def reset(self) -> None:
        self.resets += 1

    def close(self) -> None:
        pass


def _app(predictor_factory, ground_truth=None):
    truth = {} if ground_truth is None else ground_truth
    return create_app(
        predictor_factory=predictor_factory,
        config_loader=_config,
        ground_truth_loader=lambda: truth,
    )


def _config():
    return OmegaConf.create(
        {
            "model_dir": "models/onnx",
            "hand_landmarker": "models/mediapipe/hand_landmarker.task",
            "skeleton_name": "gru",
            "rgb_name": "rgb",
            "top_k": 5,
            "stream": {
                "window": 8,
                "min_frames": 2,
                "stride": 1,
                "threshold": 0.1,
                "ema": 0.5,
                "reset_gap": 1,
                "min_hand_frames": 0.0,
                "top_k": 5,
            },
        }
    )


def test_health_classes_and_shutdown():
    predictor = FakePredictor()
    app = _app(lambda cfg: predictor)
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json() == {
            "status": "ok",
            "skeleton": "gru",
            "rgb": False,
            "classes": len(CLASSES),
            "top_k": 5,
            "device": "cpu",
            "providers": {"skeleton": ["CPUExecutionProvider"], "rgb": None},
            "available_providers": web_app.ort.get_available_providers(),
        }
        classes = client.get("/classes")
        assert classes.status_code == 200
        assert classes.json()["classes"] == CLASSES
    assert predictor.warmed
    assert predictor.closed


def test_predict_upload_and_temp_cleanup():
    predictor = FakePredictor()
    app = _app(lambda cfg: predictor)
    with TestClient(app) as client:
        response = client.post(
            "/predict",
            files={"file": ("clip.mp4", b"not-a-real-video", "video/mp4")},
            data={"mode": "fast", "top_k": "3"},
        )
    assert response.status_code == 200
    body = response.json()
    assert body["top_k"] == [{"word": "привет", "prob": 0.9}]
    assert body["filename"] == "clip.mp4"
    assert body["ground_truth"] is None
    assert body["top1_correct"] is None
    path, mode, top_k = predictor.calls[0]
    assert (mode, top_k) == ("fast", 3)
    assert not path.exists()


def test_predict_reports_ground_truth():
    predictor = FakePredictor()
    app = _app(lambda cfg: predictor, {"clip": "привет", "other": "пока"})
    with TestClient(app) as client:
        matched = client.post(
            "/predict",
            files={"file": ("clip.mp4", b"x", "video/mp4")},
            data={"mode": "fast"},
        )
        mismatched = client.post(
            "/predict",
            files={"file": ("other.mp4", b"x", "video/mp4")},
            data={"mode": "fast"},
        )
    assert matched.json()["ground_truth"] == "привет"
    assert matched.json()["top1_correct"] is True
    assert mismatched.json()["ground_truth"] == "пока"
    assert mismatched.json()["top1_correct"] is False


def test_accurate_falls_back_without_rgb():
    predictor = FakePredictor()
    app = _app(lambda cfg: predictor)
    with TestClient(app) as client:
        response = client.post(
            "/predict",
            files={"file": ("clip.mp4", b"x", "video/mp4")},
            data={"mode": "accurate"},
        )
    assert response.status_code == 200
    assert response.json()["mode"] == "fast"
    assert response.json()["requested_mode"] == "accurate"
    assert predictor.calls[0][1] == "fast"


def test_predict_validation():
    app = _app(lambda cfg: FakePredictor())
    with TestClient(app) as client:
        bad_mode = client.post(
            "/predict",
            files={"file": ("clip.mp4", b"x", "video/mp4")},
            data={"mode": "slow"},
        )
        assert bad_mode.status_code == 400
        bad_top_k = client.post(
            "/predict",
            files={"file": ("clip.mp4", b"x", "video/mp4")},
            data={"mode": "fast", "top_k": "999"},
        )
        assert bad_top_k.status_code == 400


def test_model_unavailable():
    def boom(cfg):
        raise RuntimeError("no exported model")

    app = _app(boom)
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 503
        assert "no exported model" in health.json()["detail"]
        predict = client.post(
            "/predict",
            files={"file": ("clip.mp4", b"x", "video/mp4")},
            data={"mode": "fast"},
        )
        assert predict.status_code == 503


def test_websocket_stream(monkeypatch):
    monkeypatch.setattr(web_app, "StreamRecognizer", FakeStreamRecognizer)
    app = _app(lambda cfg: FakePredictor())
    ok, encoded = cv2.imencode(".jpg", np.zeros((8, 8, 3), np.uint8))
    assert ok
    with TestClient(app) as client, client.websocket_connect("/stream?mode=fast") as ws:
        assert ws.receive_json() == {"status": "ready", "mode": "fast"}
        ws.send_bytes(encoded.tobytes())
        result = ws.receive_json()
        assert result["status"] == "gesture" and result["word"] == "привет"
        ws.send_text(json.dumps({"action": "reset"}))
        assert ws.receive_json() == {"status": "reset"}
