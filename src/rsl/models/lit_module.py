"""Generic LightningModule for every branch (skeleton, RGB and the GRU baseline).

The wrapped network receives the batch entries except 'label' and 'id' as keyword arguments:
skeleton models get forward(x, mask), RGB models get forward(video).
"""

import math
from typing import Any

import hydra
import lightning as L
import torch
from omegaconf import DictConfig, OmegaConf
from torch import nn
from torchmetrics import MetricCollection
from torchmetrics.classification import MulticlassAccuracy, MulticlassF1Score

NON_INPUT_KEYS = ("label", "id")


def build_net(net_cfg: dict | DictConfig, num_classes: int) -> nn.Module:
    return hydra.utils.instantiate(net_cfg, num_classes=num_classes, _convert_="all")


class ClassificationModule(L.LightningModule):
    def __init__(
        self,
        net: dict,
        num_classes: int,
        class_names: list[str],
        optimizer: dict,
        scheduler: dict,
        label_smoothing: float = 0.1,
        head_lr_mult: float = 1.0,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()
        self.net = build_net(net, num_classes)
        self.class_names = class_names
        self.criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        metrics = MetricCollection(
            {
                "top1": MulticlassAccuracy(num_classes, top_k=1, average="micro"),
                "top5": MulticlassAccuracy(num_classes, top_k=min(5, num_classes), average="micro"),
                "macro_f1": MulticlassF1Score(num_classes, average="macro"),
            }
        )
        self.val_metrics = metrics.clone(prefix="val/")
        self.test_metrics = metrics.clone(prefix="test/")

    @staticmethod
    def inputs(batch: dict) -> dict[str, torch.Tensor]:
        return {k: v for k, v in batch.items() if k not in NON_INPUT_KEYS}

    def forward(self, **inputs: torch.Tensor) -> torch.Tensor:
        return self.net(**inputs)

    def training_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        logits = self(**self.inputs(batch))
        loss = self.criterion(logits, batch["label"])
        acc = (logits.argmax(-1) == batch["label"]).float().mean()
        self.log("train/loss", loss, on_step=True, on_epoch=True, prog_bar=True, batch_size=len(logits))
        self.log("train/top1", acc, on_step=False, on_epoch=True, batch_size=len(logits))
        return loss

    def _eval_step(self, batch: dict, metrics: MetricCollection, prefix: str) -> None:
        logits = self(**self.inputs(batch))
        loss = nn.functional.cross_entropy(logits, batch["label"])
        metrics.update(logits, batch["label"])
        self.log(f"{prefix}/loss", loss, on_epoch=True, prog_bar=True, batch_size=len(logits), sync_dist=True)

    def validation_step(self, batch: dict, batch_idx: int) -> None:
        self._eval_step(batch, self.val_metrics, "val")

    def on_validation_epoch_end(self) -> None:
        self.log_dict(self.val_metrics.compute(), prog_bar=True, sync_dist=True)
        self.val_metrics.reset()

    def test_step(self, batch: dict, batch_idx: int) -> None:
        self._eval_step(batch, self.test_metrics, "test")

    def on_test_epoch_end(self) -> None:
        self.log_dict(self.test_metrics.compute(), sync_dist=True)
        self.test_metrics.reset()

    def predict_step(self, batch: dict, batch_idx: int) -> dict[str, Any]:
        logits = self(**self.inputs(batch))
        return {
            "probs": logits.float().softmax(-1).cpu(),
            "label": batch["label"].cpu(),
            "id": list(batch["id"]),
        }

    def _param_groups(self) -> list[dict]:
        opt = self.hparams.optimizer
        head_ids = set()
        if self.hparams.head_lr_mult != 1.0 and hasattr(self.net, "head_parameters"):
            head_ids = {id(p) for p in self.net.head_parameters()}
        groups: dict[tuple[bool, bool], list[nn.Parameter]] = {}
        for name, p in self.net.named_parameters():
            if not p.requires_grad:
                continue
            no_decay = p.ndim <= 1 or name.endswith(".bias") or "pos_embed" in name or "rel_pos" in name
            groups.setdefault((id(p) in head_ids, no_decay), []).append(p)
        return [
            {
                "params": params,
                "lr": opt["lr"] * (self.hparams.head_lr_mult if is_head else 1.0),
                "weight_decay": 0.0 if no_decay else opt.get("weight_decay", 0.0),
            }
            for (is_head, no_decay), params in groups.items()
        ]

    def configure_optimizers(self) -> dict:
        opt_cfg = dict(self.hparams.optimizer)
        name = opt_cfg.pop("name", "adamw").lower()
        opt_cfg.pop("lr")
        opt_cfg.pop("weight_decay", None)
        groups = self._param_groups()
        if name == "adamw":
            optimizer = torch.optim.AdamW(groups, **opt_cfg)
        elif name == "sgd":
            optimizer = torch.optim.SGD(groups, **opt_cfg)
        else:
            raise ValueError(f"Unknown optimizer {name}")

        sched = self.hparams.scheduler
        total = self.trainer.estimated_stepping_batches
        warmup = int(total * sched.get("warmup_fraction", 0.05))
        min_ratio = sched.get("min_lr_ratio", 0.01)

        def lr_lambda(step: int) -> float:
            if step < warmup:
                return (step + 1) / max(1, warmup)
            progress = (step - warmup) / max(1, total - warmup)
            return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}


def net_config_to_dict(cfg: DictConfig) -> dict:
    return OmegaConf.to_container(cfg, resolve=True)
