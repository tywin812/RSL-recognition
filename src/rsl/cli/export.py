"""Stage `export@<branch>`: ONNX export + parity check with ONNX Runtime + metadata for the service."""

import logging
from pathlib import Path

import hydra
import mlflow
import torch
from omegaconf import DictConfig, OmegaConf

from rsl.cli._common import branch_dir, build_datamodule, load_module, read_run_id
from rsl.export.onnx import check_parity, export_to_onnx
from rsl.models.lit_module import NON_INPUT_KEYS
from rsl.utils.config import CONFIG_DIR
from rsl.utils.io import ensure_dir, save_json
from rsl.utils.tracking import mlflow_run

log = logging.getLogger(__name__)
NON_PREPROCESS_KEYS = {"_target_", "_partial_", "augment", "landmarks_path", "video_dir", "extension"}


@hydra.main(version_base=None, config_path=CONFIG_DIR, config_name="config")
def main(cfg: DictConfig) -> None:
    module = load_module(branch_dir(cfg) / "best.ckpt")
    net = module.net.float().eval()
    dm = build_datamodule(cfg)
    dataset = dm.build("val")
    items = [dataset[i % len(dataset)] for i in range(cfg.export.example_batch)]
    inputs = {k: torch.stack([it[k] for it in items]) for k in items[0] if k not in NON_INPUT_KEYS}

    out_dir = ensure_dir(cfg.paths.onnx_dir)
    onnx_path = out_dir / f"{cfg.name}.onnx"
    export_to_onnx(net, inputs, onnx_path, opset=cfg.export.opset, dynamo=cfg.export.dynamo)
    diff = check_parity(net, inputs, onnx_path, atol=cfg.export.atol)
    log.info("Exported %s, max |onnx - torch| = %.2e", onnx_path, diff)

    preprocess = {
        k: v
        for k, v in OmegaConf.to_container(cfg.data.dataset, resolve=True).items()
        if k not in NON_PREPROCESS_KEYS
    }
    meta = {
        "name": cfg.name,
        "file": onnx_path.name,
        "inputs": {k: list(v.shape[1:]) for k, v in inputs.items()},
        "preprocess": preprocess,
        "classes": module.class_names,
        "parity_max_abs_diff": diff,
    }
    meta_path = Path(out_dir) / f"{cfg.name}.json"
    save_json(meta, meta_path)

    with mlflow_run(cfg, f"export-{cfg.name}", run_id=read_run_id(cfg)):
        mlflow.log_metric("onnx_parity_max_abs_diff", diff)
        if cfg.export.log_to_mlflow:
            mlflow.log_artifact(str(onnx_path), artifact_path="onnx")
            mlflow.log_artifact(str(meta_path), artifact_path="onnx")


if __name__ == "__main__":
    main()
