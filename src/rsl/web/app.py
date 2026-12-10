"""FastAPI service for isolated Russian Sign Language word recognition.

The service is a thin HTTP/WebSocket layer over :class:`rsl.inference.SignPredictor` and
:class:`rsl.inference.StreamRecognizer`:

* ``GET /health``   -- readiness, which skeleton branch is loaded, RGB availability;
* ``GET /classes``  -- the ordered list of words;
* ``POST /predict`` -- multipart video upload, one clip per request;
* ``WS /stream``    -- JPEG frames in, recognition states out;
* ``GET /``         -- a small browser UI (upload + webcam).

Only one predictor is created per process because MediaPipe is not thread-safe. Clip uploads are
serialized with a lock; every WebSocket connection gets its own StreamRecognizer.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import tempfile
import threading
import time
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

import cv2
import numpy as np
import onnxruntime as ort
from fastapi import APIRouter, FastAPI, File, Form, HTTPException, Request, UploadFile, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from omegaconf import DictConfig, OmegaConf

from rsl.data.annotations import load_annotations
from rsl.inference import SignPredictor, StreamRecognizer
from rsl.inference.predictor import MODES

log = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "inference" / "default.yaml"
DEFAULT_ANNOTATIONS = REPO_ROOT / "data" / "raw" / "slovo" / "annotations.csv"
STATIC_DIR = Path(__file__).resolve().parent / "static"
MAX_UPLOAD_BYTES = int(float(os.environ.get("RSL_MAX_UPLOAD_MB", "200")) * 1024 * 1024)
DEFAULT_TOP_K = 5
MAX_TOP_K = 20

ConfigLoader = Callable[[], DictConfig]
PredictorFactory = Callable[[DictConfig], SignPredictor]
GroundTruthLoader = Callable[[], dict[str, str]]

router = APIRouter()


def _resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else REPO_ROOT / path


def _pick_skeleton(model_dir: Path, preferred: str) -> str:
    """Use the configured branch when exported, otherwise fall back to another available one."""
    if (model_dir / f"{preferred}.onnx").exists():
        return preferred
    for name in ("skeleton", "gru"):
        if (model_dir / f"{name}.onnx").exists():
            log.warning("Model %s is not exported, falling back to %s", preferred, name)
            return name
    raise FileNotFoundError(
        f"No exported skeleton branch found in {model_dir}. "
        "Run `uv run dvc repro export@gru` (or export@skeleton) first."
    )


def load_inference_config() -> DictConfig:
    configured = Path(os.environ.get("RSL_INFERENCE_CONFIG", str(DEFAULT_CONFIG)))
    path = configured if configured.is_absolute() else REPO_ROOT / configured
    if not path.exists():
        raise FileNotFoundError(f"Inference config not found: {path}")
    cfg = OmegaConf.load(path)
    cfg.model_dir = str(_resolve_path(cfg.model_dir))
    cfg.hand_landmarker = str(_resolve_path(cfg.hand_landmarker))
    cfg.skeleton_name = _pick_skeleton(Path(cfg.model_dir), str(cfg.get("skeleton_name", "skeleton")))
    return cfg


def load_ground_truth() -> dict[str, str]:
    """Map attachment_id (video stem) to the annotated word; empty when annotations are unavailable."""
    configured = Path(os.environ.get("RSL_ANNOTATIONS", str(DEFAULT_ANNOTATIONS)))
    path = configured if configured.is_absolute() else REPO_ROOT / configured
    if not path.exists():
        log.warning("Ground-truth annotations not found: %s", path)
        return {}
    df = load_annotations(path)
    return dict(zip(df["attachment_id"].astype(str), df["text"].astype(str), strict=True))


def create_app(
    predictor_factory: PredictorFactory = SignPredictor.from_config,
    config_loader: ConfigLoader = load_inference_config,
    ground_truth_loader: GroundTruthLoader = load_ground_truth,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.lock = threading.Lock()
        app.state.predictor = None
        app.state.cfg = None
        app.state.error = None
        app.state.ground_truth = {}
        try:
            app.state.ground_truth = ground_truth_loader() or {}
            log.info("Loaded ground truth for %d videos", len(app.state.ground_truth))
        except Exception:
            app.state.ground_truth = {}
            log.exception("Could not load ground-truth annotations")
        try:
            cfg = config_loader()
            app.state.cfg = cfg
            app.state.predictor = predictor_factory(cfg)
            if cfg.get("warmup", True):
                warmup = getattr(app.state.predictor, "warmup", None)
                if callable(warmup):
                    warmup()
            log.info(
                "Loaded inference: skeleton=%s, rgb=%s, classes=%d, providers=%s",
                cfg.get("skeleton_name"),
                app.state.predictor.has_rgb,
                len(app.state.predictor.classes),
                getattr(app.state.predictor, "skeleton_providers", None),
            )
        except Exception as exc:  # keep the service up: /health reports the reason
            app.state.error = f"{type(exc).__name__}: {exc}"
            log.exception("Inference model is not available")
        yield
        predictor = app.state.predictor
        if predictor is not None:
            predictor.close()

    app = FastAPI(title="RSL recognition", version="0.1.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(router)
    if STATIC_DIR.exists():
        app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")
    return app


def _predictor(request: Request) -> SignPredictor:
    predictor = getattr(request.app.state, "predictor", None)
    if predictor is None:
        detail = getattr(request.app.state, "error", None) or "Inference model is not loaded"
        raise HTTPException(status_code=503, detail=detail)
    return predictor


def _validate_mode(mode: str) -> str:
    if mode not in MODES:
        raise HTTPException(status_code=400, detail=f"mode must be one of {MODES}")
    return mode


def _validate_top_k(top_k: int) -> int:
    if not 1 <= top_k <= MAX_TOP_K:
        raise HTTPException(status_code=400, detail=f"top_k must be in [1, {MAX_TOP_K}]")
    return top_k


@router.get("/health", response_model=None)
def health(request: Request) -> Any:
    state = request.app.state
    predictor = getattr(state, "predictor", None)
    if predictor is None:
        return JSONResponse(
            status_code=503,
            content={"status": "error", "detail": getattr(state, "error", "model is not loaded")},
        )
    cfg = state.cfg
    skeleton_providers = list(getattr(predictor, "skeleton_providers", []) or [])
    return {
        "status": "ok",
        "skeleton": str(cfg.get("skeleton_name", "skeleton")),
        "rgb": bool(predictor.has_rgb),
        "classes": len(predictor.classes),
        "top_k": int(cfg.get("top_k", DEFAULT_TOP_K)),
        "device": "cuda" if "CUDAExecutionProvider" in skeleton_providers else "cpu",
        "providers": {
            "skeleton": skeleton_providers,
            "rgb": getattr(predictor, "rgb_providers", None),
        },
        "available_providers": ort.get_available_providers(),
    }


@router.get("/classes")
def classes(request: Request) -> dict[str, list[str]]:
    return {"classes": _predictor(request).classes}


def _save_upload(file: UploadFile, chunk_size: int = 1024 * 1024) -> tuple[Path, int]:
    suffix = Path(file.filename or "").suffix.lower()
    if not suffix or len(suffix) > 10:
        suffix = ".mp4"
    fd, name = tempfile.mkstemp(prefix="rsl-upload-", suffix=suffix)
    size = 0
    try:
        with os.fdopen(fd, "wb") as out:
            while chunk := file.file.read(chunk_size):
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=f"File is larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB",
                    )
                out.write(chunk)
        if size == 0:
            raise HTTPException(status_code=400, detail="Uploaded file is empty")
    except Exception:
        Path(name).unlink(missing_ok=True)
        raise
    return Path(name), size


@router.post("/predict")
async def predict(
    request: Request,
    file: Annotated[UploadFile, File()],
    mode: Annotated[str, Form()] = "fast",
    top_k: Annotated[int, Form()] = DEFAULT_TOP_K,
) -> dict[str, Any]:
    predictor = _predictor(request)
    mode = _validate_mode(mode)
    top_k = _validate_top_k(top_k)
    requested_mode = mode
    if mode == "accurate" and not predictor.has_rgb:
        log.info("RGB model is not exported, falling back to fast mode")
        mode = "fast"
    state = request.app.state
    path, _ = await asyncio.to_thread(_save_upload, file)

    def run() -> dict[str, Any]:
        with state.lock:
            return predictor.predict_video(path, mode=mode, top_k=top_k)

    try:
        result = await asyncio.to_thread(run)
    except Exception as exc:
        log.exception("Failed to recognize uploaded video")
        raise HTTPException(status_code=400, detail=f"Could not process video: {exc}") from exc
    finally:
        path.unlink(missing_ok=True)

    result["filename"] = file.filename
    if requested_mode != mode:
        result["requested_mode"] = requested_mode
    truth = (getattr(state, "ground_truth", None) or {}).get(Path(file.filename or "").stem)
    result["ground_truth"] = truth
    result["top1_correct"] = result["top_k"][0]["word"] == truth if truth and result["top_k"] else None
    return result


@router.websocket("/stream")
async def stream(websocket: WebSocket) -> None:
    state = websocket.app.state
    predictor = getattr(state, "predictor", None)
    mode = websocket.query_params.get("mode", "fast")
    if predictor is None:
        await websocket.close(code=1011, reason="Inference model is not loaded")
        return
    if mode not in MODES:
        await websocket.close(code=1008, reason=f"mode must be one of {MODES}")
        return

    cfg = state.cfg
    stream_cfg = OmegaConf.to_container(cfg.get("stream", {}), resolve=True) if cfg else {}
    try:
        recognizer = StreamRecognizer(predictor, mode=mode, **stream_cfg)
    except Exception as exc:
        log.exception("Failed to create stream recognizer")
        await websocket.close(code=1011, reason=f"Stream recognizer failed: {exc}")
        return
    await websocket.accept()
    log.info("WebSocket stream opened: mode=%s", recognizer.mode)
    await websocket.send_json({"status": "ready", "mode": recognizer.mode})
    try:
        while True:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                break
            data = message.get("bytes")
            if data is not None:
                frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                if frame is None:
                    continue
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                timestamp_ms = int(time.time() * 1000)
                state_now = await asyncio.to_thread(recognizer.push, frame, timestamp_ms)
                if state_now is not None:
                    await websocket.send_json(state_now)
                continue
            text = message.get("text")
            if not text:
                continue
            try:
                payload = json.loads(text)
            except json.JSONDecodeError:
                continue
            if payload.get("action") == "reset":
                recognizer.reset()
                await websocket.send_json({"status": "reset"})
            elif payload.get("action") == "ping":
                await websocket.send_json({"status": "pong"})
    except Exception:
        log.exception("WebSocket stream failed")
    finally:
        recognizer.close()
        log.info("WebSocket stream closed")


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "rsl.web.app:app",
        host=os.environ.get("RSL_WEB_HOST", "0.0.0.0"),
        port=int(os.environ.get("RSL_WEB_PORT", "8000")),
    )
