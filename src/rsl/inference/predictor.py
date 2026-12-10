"""ONNX Runtime inference for a whole clip: MediaPipe -> skeleton branch, frames -> RGB branch, ensemble.

Typical use (e.g. from the FastAPI service):

    predictor = SignPredictor.from_config("configs/inference.yaml")
    predictor.predict_video("clip.mp4", mode="accurate", top_k=5)
    # {"top_k": [{"word": "привет", "prob": 0.83}, ...], "latency_ms": 120.4, "mode": "accurate"}
"""

import logging
import time
from pathlib import Path
from typing import Literal

import numpy as np
from omegaconf import DictConfig, OmegaConf

from rsl.data.landmarks.mediapipe_extractor import HandLandmarkExtractor
from rsl.data.landmarks.preprocessing import preprocess_landmarks
from rsl.data.video import preprocess_rgb_clip, read_video
from rsl.evaluation.ensemble import blend
from rsl.export.onnx import create_session
from rsl.utils.io import load_json

Mode = Literal["fast", "accurate"]
MODES = ("fast", "accurate")
log = logging.getLogger(__name__)


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


class SignPredictor:
    def __init__(
        self,
        model_dir: str | Path,
        hand_landmarker_path: str | Path,
        skeleton_name: str = "skeleton",
        rgb_name: str = "rgb",
        providers: list[str] | None = None,
        threads: int | None = None,
        top_k: int = 5,
        ensemble_weight: float | None = None,
        max_side: int | None = 640,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.skeleton_cfg = load_json(self.model_dir / f"{skeleton_name}.json")
        rgb_meta = self.model_dir / f"{rgb_name}.json"
        self.rgb_cfg = load_json(rgb_meta) if rgb_meta.exists() else None
        self.classes: list[str] = self.skeleton_cfg["classes"]
        if self.rgb_cfg is not None and self.rgb_cfg["classes"] != self.classes:
            raise ValueError("Skeleton and RGB models were trained with different label maps")
        ensemble_meta = self.model_dir / "ensemble.json"
        if ensemble_weight is None and ensemble_meta.exists():
            ensemble_weight = load_json(ensemble_meta)["weight"]
        self.top_k = top_k
        self.max_side = max_side
        self.providers = providers
        self.threads = threads
        self.ensemble_weight = 0.5 if ensemble_weight is None else float(ensemble_weight)
        self.skeleton = create_session(self.model_dir / self.skeleton_cfg["file"], providers, threads)
        self.skeleton_providers = self.skeleton.get_providers()
        self._rgb = None
        self.rgb_providers: list[str] | None = None
        log.info("Skeleton ONNX providers: %s", self.skeleton_providers)
        self.hand_landmarker_path = str(hand_landmarker_path)
        self.extractor = HandLandmarkExtractor(hand_landmarker_path, video_mode=True)

    @classmethod
    def from_config(cls, cfg: str | Path | DictConfig) -> "SignPredictor":
        if not isinstance(cfg, DictConfig):
            cfg = OmegaConf.load(cfg)
        return cls(
            model_dir=cfg.model_dir,
            hand_landmarker_path=cfg.hand_landmarker,
            skeleton_name=cfg.get("skeleton_name", "skeleton"),
            rgb_name=cfg.get("rgb_name", "rgb"),
            providers=list(cfg.providers) if cfg.get("providers") else None,
            threads=cfg.get("threads"),
            top_k=cfg.get("top_k", 5),
            ensemble_weight=cfg.get("ensemble_weight"),
            max_side=cfg.get("max_side", 640),
        )

    @property
    def device(self) -> str:
        return "cuda" if "CUDAExecutionProvider" in self.skeleton_providers else "cpu"

    @property
    def has_rgb(self) -> bool:
        return self.rgb_cfg is not None and (self.model_dir / self.rgb_cfg["file"]).exists()

    @property
    def rgb(self):
        if self._rgb is None:
            if not self.has_rgb:
                raise RuntimeError("RGB model is not exported; only mode='fast' is available")
            self._rgb = create_session(self.model_dir / self.rgb_cfg["file"], self.providers, self.threads)
            self.rgb_providers = self._rgb.get_providers()
            log.info("RGB ONNX providers: %s", self.rgb_providers)
        return self._rgb

    def skeleton_probs(
        self, points: np.ndarray, mask: np.ndarray, frame_size: tuple[int, int] | None
    ) -> np.ndarray:
        pre = self.skeleton_cfg["preprocess"]
        frame_size = frame_size if pre.get("use_frame_size", True) else None
        x, m = preprocess_landmarks(points, mask, pre["num_frames"], frame_size)
        logits = self.skeleton.run(None, {"x": x[None], "mask": m[None]})[0]
        return softmax(logits)[0]

    def rgb_probs(self, frames: np.ndarray) -> np.ndarray:
        c = self.rgb_cfg["preprocess"]
        clip = preprocess_rgb_clip(
            frames, c["num_frames"], c["interval"], c["size"], c["mean"], c["std"], c["pad_value"]
        )
        logits = self.rgb.run(None, {"video": clip[None]})[0]
        return softmax(logits)[0]

    def combine(self, p_skeleton: np.ndarray, p_rgb: np.ndarray | None) -> np.ndarray:
        return p_skeleton if p_rgb is None else blend(p_skeleton, p_rgb, self.ensemble_weight)

    def top(self, probs: np.ndarray, top_k: int | None = None) -> list[dict]:
        k = min(top_k or self.top_k, len(probs))
        idx = np.argsort(-probs)[:k]
        return [{"word": self.classes[i], "prob": round(float(probs[i]), 4)} for i in idx]

    def warmup(self) -> None:
        """Initialize ONNX Runtime kernels (and the lazy RGB session) with zero inputs."""
        try:
            shapes = self.skeleton_cfg.get("inputs") or {}
            if shapes:
                inputs = {name: np.zeros((1, *shape), np.float32) for name, shape in shapes.items()}
                self.skeleton.run(None, inputs)
            if self.has_rgb:
                shapes = self.rgb_cfg.get("inputs") or {}
                if shapes:
                    inputs = {name: np.zeros((1, *shape), np.float32) for name, shape in shapes.items()}
                    self.rgb.run(None, inputs)
        except Exception:
            log.exception("ONNX warmup failed; continuing without warmup")

    def predict_frames(
        self, frames: np.ndarray, fps: float = 30.0, mode: Mode = "fast", top_k: int | None = None
    ) -> dict:
        """frames: RGB uint8 [N, H, W, 3] of one gesture clip."""
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        start = time.perf_counter()
        timings = {}
        h, w = frames.shape[1:3]
        t0 = time.perf_counter()
        points, mask = self.extractor.extract(frames, fps)
        timings["mediapipe_ms"] = (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter()
        p_skel = self.skeleton_probs(points, mask, (w, h))
        timings["skeleton_ms"] = (time.perf_counter() - t0) * 1000
        p_rgb = None
        if mode == "accurate":
            t0 = time.perf_counter()
            p_rgb = self.rgb_probs(frames)
            timings["rgb_ms"] = (time.perf_counter() - t0) * 1000
        probs = self.combine(p_skel, p_rgb)
        return {
            "top_k": self.top(probs, top_k),
            "latency_ms": round((time.perf_counter() - start) * 1000, 1),
            "mode": mode,
            "hands_detected": bool(mask.any()),
            "timings_ms": {k: round(v, 1) for k, v in timings.items()},
        }

    def predict_video(self, path: str | Path, mode: Mode = "fast", top_k: int | None = None) -> dict:
        start = time.perf_counter()
        frames, fps = read_video(path, max_side=self.max_side)
        decode_ms = (time.perf_counter() - start) * 1000
        result = self.predict_frames(frames, fps, mode, top_k)
        result["timings_ms"]["decode_ms"] = round(decode_ms, 1)
        result["latency_ms"] = round((time.perf_counter() - start) * 1000, 1)
        return result

    def close(self) -> None:
        self.extractor.close()
