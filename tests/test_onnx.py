import pytest

import rsl.export.onnx as onnx_export


class FakeSession:
    def __init__(self, path, sess_options=None, providers=None):
        self.path = path
        self.providers = list(providers or [])

    def get_providers(self):
        return self.providers


@pytest.fixture(autouse=True)
def no_preload(monkeypatch):
    monkeypatch.setattr(onnx_export, "_preload_onnxruntime_dlls", lambda: None)


def test_create_session_skips_unavailable_provider(monkeypatch):
    monkeypatch.setattr(onnx_export.ort, "get_available_providers", lambda: ["CPUExecutionProvider"])
    calls = []

    def fake_session(path, sess_options=None, providers=None):
        calls.append(providers)
        return FakeSession(path, sess_options, providers)

    monkeypatch.setattr(onnx_export.ort, "InferenceSession", fake_session)

    session = onnx_export.create_session("model.onnx", ["CUDAExecutionProvider", "CPUExecutionProvider"])

    assert calls == [["CPUExecutionProvider"]]
    assert session.get_providers() == ["CPUExecutionProvider"]


def test_create_session_falls_back_to_cpu(monkeypatch):
    monkeypatch.setattr(
        onnx_export.ort,
        "get_available_providers",
        lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    calls = []

    def fake_session(path, sess_options=None, providers=None):
        calls.append(providers)
        if "CUDAExecutionProvider" in providers:
            raise RuntimeError("CUDA initialization failed")
        return FakeSession(path, sess_options, providers)

    monkeypatch.setattr(onnx_export.ort, "InferenceSession", fake_session)

    session = onnx_export.create_session("model.onnx", ["CUDAExecutionProvider", "CPUExecutionProvider"])

    assert calls == [
        ["CUDAExecutionProvider", "CPUExecutionProvider"],
        ["CPUExecutionProvider"],
    ]
    assert session.get_providers() == ["CPUExecutionProvider"]
