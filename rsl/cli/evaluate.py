"""Stage `evaluate@<branch>`: predictions and metrics on val and test, confusion analysis, MLflow logging."""

import logging
from pathlib import Path

import hydra
import mlflow
import numpy as np
from omegaconf import DictConfig

from rsl.cli._common import branch_dir, build_datamodule, eval_trainer, load_module, read_run_id
from rsl.evaluation.metrics import classification_metrics, most_confused_pairs, worst_classes
from rsl.evaluation.predictions import Predictions
from rsl.utils.config import CONFIG_DIR
from rsl.utils.io import ensure_dir, save_json
from rsl.utils.tracking import mlflow_run

log = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path=CONFIG_DIR, config_name="config")
def main(cfg: DictConfig) -> None:
    module = load_module(branch_dir(cfg) / "best.ckpt")
    dm = build_datamodule(cfg)
    if module.class_names != dm.class_names:
        raise ValueError("Checkpoint label map differs from the data label map")
    trainer = eval_trainer(cfg)
    reports_dir = ensure_dir(cfg.paths.reports_dir)

    results = {}
    with mlflow_run(cfg, f"evaluate-{cfg.name}", run_id=read_run_id(cfg)):
        for split in cfg.eval.splits:
            outputs = trainer.predict(module, dataloaders=dm.loader(split))
            preds = Predictions(
                ids=np.asarray([i for o in outputs for i in o["id"]]),
                labels=np.concatenate([o["label"].numpy() for o in outputs]),
                probs=np.concatenate([o["probs"].numpy() for o in outputs]),
                class_names=dm.class_names,
            )
            preds.save(Path(cfg.paths.predictions_dir) / f"{cfg.name}_{split}.npz")
            metrics = classification_metrics(preds.probs, preds.labels)
            results[split] = metrics
            log.info("%s %s: %s", cfg.name, split, metrics)
            mlflow.log_metrics({f"final_{split}/{k}": v for k, v in metrics.items()})

            confused = reports_dir / f"{cfg.name}_{split}_confused_pairs.csv"
            worst = reports_dir / f"{cfg.name}_{split}_worst_classes.csv"
            most_confused_pairs(preds.probs, preds.labels, dm.class_names).to_csv(confused, index=False)
            worst_classes(preds.probs, preds.labels, dm.class_names).to_csv(worst, index=False)
            mlflow.log_artifact(str(confused), artifact_path="reports")
            mlflow.log_artifact(str(worst), artifact_path="reports")

    save_json(results, Path(cfg.paths.metrics_dir) / f"{cfg.name}.json")


if __name__ == "__main__":
    main()
