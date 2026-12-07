"""Stage `ensemble`: choose the blend weight w on validation only, report val/test for every branch."""

import logging
from pathlib import Path

import hydra
import mlflow
import pandas as pd
from omegaconf import DictConfig

from rsl.evaluation.ensemble import blend, fit_weight
from rsl.evaluation.metrics import classification_metrics
from rsl.evaluation.predictions import Predictions
from rsl.utils.config import CONFIG_DIR
from rsl.utils.io import ensure_dir, save_json
from rsl.utils.tracking import mlflow_run

log = logging.getLogger(__name__)


def _load(cfg: DictConfig, branch: str, split: str) -> Predictions:
    return Predictions.load(Path(cfg.paths.predictions_dir) / f"{branch}_{split}.npz")


@hydra.main(version_base=None, config_path=CONFIG_DIR, config_name="ensemble")
def main(cfg: DictConfig) -> None:
    skel_val, rgb_val = _load(cfg, cfg.skeleton, "val"), _load(cfg, cfg.rgb, "val")
    rgb_val = rgb_val.aligned_to(skel_val)
    w, curve = fit_weight(skel_val.probs, rgb_val.probs, skel_val.labels, cfg.grid_step, cfg.metric)
    log.info("Best ensemble weight on val: w=%.2f", w)

    results: dict[str, dict] = {"weight": w}
    for split in ("val", "test"):
        skel, rgb = _load(cfg, cfg.skeleton, split), _load(cfg, cfg.rgb, split)
        rgb = rgb.aligned_to(skel)
        results[split] = {
            cfg.skeleton: classification_metrics(skel.probs, skel.labels),
            cfg.rgb: classification_metrics(rgb.probs, rgb.labels),
            "ensemble": classification_metrics(blend(skel.probs, rgb.probs, w), skel.labels),
        }
        Predictions(skel.ids, skel.labels, blend(skel.probs, rgb.probs, w), skel.class_names).save(
            Path(cfg.paths.predictions_dir) / f"ensemble_{split}.npz"
        )

    save_json(results, Path(cfg.paths.metrics_dir) / "ensemble.json")
    save_json(
        {"weight": w, "skeleton": cfg.skeleton, "rgb": cfg.rgb},
        Path(ensure_dir(cfg.paths.onnx_dir)) / "ensemble.json",
    )
    curve_path = Path(ensure_dir(cfg.paths.reports_dir)) / "ensemble_weight_curve.csv"
    pd.DataFrame(curve).to_csv(curve_path, index=False)

    with mlflow_run(cfg, "ensemble"):
        mlflow.log_param("ensemble_weight", w)
        for split in ("val", "test"):
            for model, metrics in results[split].items():
                mlflow.log_metrics({f"{split}/{model}/{k}": v for k, v in metrics.items()})
        for row in curve:
            mlflow.log_metric("val_top1_by_w", row["top1"], step=int(round(row["w"] * 100)))
        mlflow.log_artifact(str(curve_path))


if __name__ == "__main__":
    main()
