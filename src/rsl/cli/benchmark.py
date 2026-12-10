"""Stage `benchmark`: latency per clip and streaming FPS for the fast (skeleton) and accurate (ensemble) modes."""

import logging
import time
from pathlib import Path

import hydra
import mlflow
import numpy as np
from omegaconf import DictConfig

from rsl.cli._video_index import index_videos
from rsl.data.annotations import load_annotations
from rsl.data.video import read_video
from rsl.inference.predictor import SignPredictor
from rsl.inference.stream import StreamRecognizer
from rsl.utils.config import CONFIG_DIR
from rsl.utils.io import save_json
from rsl.utils.tracking import mlflow_run

log = logging.getLogger(__name__)


def _stats(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values)
    return {
        "mean": float(arr.mean()),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
    }


@hydra.main(version_base=None, config_path=CONFIG_DIR, config_name="benchmark")
def main(cfg: DictConfig) -> None:
    ann = load_annotations(cfg.paths.annotations, cfg.exclude_classes)
    index = index_videos(cfg.video_dir)
    ids = [vid for vid in ann.loc[~ann["train"], "attachment_id"] if vid in index][: cfg.num_videos]
    if not ids:
        raise SystemExit(f"No test videos found in {cfg.video_dir}")
    clips = [read_video(index[vid], max_side=cfg.inference.max_side) for vid in ids]

    predictor = SignPredictor.from_config(cfg.inference)
    modes = ["fast"] + (["accurate"] if predictor.has_rgb else [])
    results: dict[str, dict] = {"num_videos": len(clips)}
    for mode in modes:
        for frames, fps in clips[: cfg.warmup]:
            predictor.predict_frames(frames, fps, mode)
        latency, mediapipe_ms, model_ms = [], [], []
        for frames, fps in clips:
            out = predictor.predict_frames(frames, fps, mode)
            latency.append(out["latency_ms"])
            mediapipe_ms.append(out["timings_ms"]["mediapipe_ms"])
            model_ms.append(out["latency_ms"] - out["timings_ms"]["mediapipe_ms"])

        stream = StreamRecognizer(predictor, mode=mode, **cfg.stream)
        n_frames, start = 0, time.perf_counter()
        for frames, _ in clips:
            stream.reset()
            for frame in frames:
                stream.push(frame)
                n_frames += 1
        stream_fps = n_frames / (time.perf_counter() - start)
        stream.close()

        results[mode] = {
            "clip_latency_ms": _stats(latency),
            "mediapipe_ms": _stats(mediapipe_ms),
            "models_ms": _stats(model_ms),
            "stream_fps": stream_fps,
        }
        log.info("%s: %s", mode, results[mode])
    results["device"] = predictor.device
    results["providers"] = {
        "skeleton": predictor.skeleton_providers,
        "rgb": predictor.rgb_providers,
    }
    predictor.close()

    save_json(results, Path(cfg.paths.metrics_dir) / "latency.json")
    with mlflow_run(cfg, "benchmark"):
        for mode in modes:
            r = results[mode]
            mlflow.log_metrics(
                {
                    f"{mode}/latency_mean_ms": r["clip_latency_ms"]["mean"],
                    f"{mode}/latency_p95_ms": r["clip_latency_ms"]["p95"],
                    f"{mode}/models_mean_ms": r["models_ms"]["mean"],
                    f"{mode}/stream_fps": r["stream_fps"],
                }
            )


if __name__ == "__main__":
    main()
