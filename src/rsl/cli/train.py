"""Stage `train@<branch>`: train one classifier branch with Lightning, log everything to MLflow."""

import logging
import shutil

import hydra
import lightning as L
import mlflow
from lightning.pytorch.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import MLFlowLogger
from omegaconf import DictConfig, OmegaConf

from rsl.cli._common import branch_dir, build_datamodule
from rsl.models.lit_module import ClassificationModule
from rsl.utils.config import CONFIG_DIR
from rsl.utils.io import ensure_dir, write_lines
from rsl.utils.seed import seed_everything
from rsl.utils.tracking import flatten, run_tags

log = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path=CONFIG_DIR, config_name="config")
def main(cfg: DictConfig) -> float:
    seed_everything(cfg.seed, cfg.deterministic)
    L.seed_everything(cfg.seed, workers=True)
    run_dir = hydra.core.hydra_config.HydraConfig.get().runtime.output_dir

    dm = build_datamodule(cfg)
    log.info("Classes: %d, train/val/test: %s", dm.num_classes, {k: len(v) for k, v in dm.records.items()})
    module = ClassificationModule(
        net=OmegaConf.to_container(cfg.model, resolve=True),
        num_classes=dm.num_classes,
        class_names=dm.class_names,
        optimizer=OmegaConf.to_container(cfg.optimizer, resolve=True),
        scheduler=OmegaConf.to_container(cfg.scheduler, resolve=True),
        label_smoothing=cfg.loss.label_smoothing,
        head_lr_mult=cfg.head_lr_mult,
    )

    logger = MLFlowLogger(
        experiment_name=cfg.logger.experiment_name,
        tracking_uri=cfg.logger.tracking_uri,
        run_name=f"train-{cfg.name}",
        tags=run_tags(cfg, {"branch": cfg.name}),
        log_model=False,
    )
    logger.log_hyperparams(flatten(OmegaConf.to_container(cfg, resolve=True)))

    checkpoint = ModelCheckpoint(
        dirpath=f"{run_dir}/checkpoints",
        filename="epoch{epoch:03d}",
        monitor=cfg.checkpoint.monitor,
        mode=cfg.checkpoint.mode,
        save_last=True,
        auto_insert_metric_name=False,
    )
    callbacks = [checkpoint, LearningRateMonitor(logging_interval="step")]
    if cfg.early_stopping.enabled:
        callbacks.append(
            EarlyStopping(
                cfg.checkpoint.monitor, mode=cfg.checkpoint.mode, patience=cfg.early_stopping.patience
            )
        )

    trainer = L.Trainer(
        **OmegaConf.to_container(cfg.trainer, resolve=True), logger=logger, callbacks=callbacks
    )
    trainer.fit(module, datamodule=dm)

    best_path = checkpoint.best_model_path or checkpoint.last_model_path
    out_dir = ensure_dir(branch_dir(cfg))
    shutil.copy(best_path, out_dir / "best.ckpt")
    write_lines(dm.class_names, out_dir / "classes.txt")
    (out_dir / "mlflow_run_id.txt").write_text(logger.run_id)
    OmegaConf.save(cfg, out_dir / "config.yaml", resolve=True)

    best_score = (
        float(checkpoint.best_model_score) if checkpoint.best_model_score is not None else float("nan")
    )
    client = logger.experiment
    client.log_metric(logger.run_id, f"best_{cfg.checkpoint.monitor.replace('/', '_')}", best_score)
    client.log_artifact(logger.run_id, str(out_dir / "config.yaml"))
    client.log_artifact(logger.run_id, str(out_dir / "classes.txt"))
    if cfg.logger.log_checkpoint:
        client.log_artifact(logger.run_id, str(out_dir / "best.ckpt"), artifact_path="checkpoints")
    log.info("Best %s = %.4f, checkpoint: %s", cfg.checkpoint.monitor, best_score, best_path)
    mlflow.end_run()
    return best_score


if __name__ == "__main__":
    main()
