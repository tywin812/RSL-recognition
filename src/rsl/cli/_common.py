from pathlib import Path

import hydra
import lightning as L
import torch
from omegaconf import DictConfig

from rsl.data.datamodule import SlovoDataModule
from rsl.models.lit_module import ClassificationModule


def build_datamodule(cfg: DictConfig) -> SlovoDataModule:
    return hydra.utils.instantiate(cfg.data, _convert_="all")


def branch_dir(cfg: DictConfig) -> Path:
    return Path(cfg.paths.models_dir) / cfg.name


def load_module(ckpt_path: str | Path) -> ClassificationModule:
    """Load a trained branch without re-downloading pretrained backbone weights."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    net_cfg = dict(ckpt["hyper_parameters"]["net"])
    if "pretrained" in net_cfg:
        net_cfg["pretrained"] = False
    return ClassificationModule.load_from_checkpoint(ckpt_path, map_location="cpu", net=net_cfg)


def read_run_id(cfg: DictConfig) -> str | None:
    path = branch_dir(cfg) / "mlflow_run_id.txt"
    return path.read_text().strip() if path.exists() else None


def eval_trainer(cfg: DictConfig) -> L.Trainer:
    return L.Trainer(
        accelerator=cfg.trainer.get("accelerator", "auto"),
        devices=1,
        precision=cfg.trainer.get("precision", "32-true"),
        logger=False,
        enable_checkpointing=False,
    )
