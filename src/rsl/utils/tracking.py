import hashlib
import logging
import os
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import mlflow
import yaml
from omegaconf import DictConfig, OmegaConf

log = logging.getLogger(__name__)


def git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def file_md5(path: str | Path, chunk: int = 1 << 20) -> str | None:
    path = Path(path)
    if not path.is_file():
        return None
    digest = hashlib.md5()
    with path.open("rb") as f:
        while block := f.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def dvc_lock_versions(lock_path: str | Path = "dvc.lock") -> dict[str, str]:
    lock_path = Path(lock_path)
    if not lock_path.is_file():
        return {}
    lock = yaml.safe_load(lock_path.read_text()) or {}
    versions: dict[str, str] = {}
    for stage_name, stage in (lock.get("stages") or {}).items():
        for out in stage.get("outs", []) or []:
            md5 = out.get("md5")
            if md5:
                versions[f"dvc.{stage_name}.{out['path']}"] = md5
    return versions


def flatten(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in d.items():
        name = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, dict):
            out.update(flatten(value, name))
        else:
            out[name] = value
    return out


def setup_mlflow(cfg: DictConfig) -> None:
    mlflow.set_tracking_uri(cfg.logger.tracking_uri)
    mlflow.set_experiment(cfg.logger.experiment_name)


def run_tags(cfg: DictConfig, extra: dict[str, str] | None = None) -> dict[str, str]:
    tags = {"stage": str(cfg.get("stage", "unknown"))}
    commit = git_commit()
    if commit:
        tags["git_commit"] = commit
    split_file = cfg.paths.get("split_file")
    if split_file:
        md5 = file_md5(split_file)
        if md5:
            tags["data.split_md5"] = md5
    tags.update(dvc_lock_versions())
    if os.environ.get("DVC_EXP_NAME"):
        tags["dvc_exp_name"] = os.environ["DVC_EXP_NAME"]
    if extra:
        tags.update(extra)
    return tags


@contextmanager
def mlflow_run(cfg: DictConfig, run_name: str, run_id: str | None = None) -> Iterator[mlflow.ActiveRun]:
    setup_mlflow(cfg)
    if run_id:
        run = mlflow.start_run(run_id=run_id)
    else:
        run = mlflow.start_run(run_name=run_name, tags=run_tags(cfg))
        params = flatten(OmegaConf.to_container(cfg, resolve=True))
        mlflow.log_params({k: str(v)[:500] for k, v in params.items()})
    try:
        yield run
    finally:
        mlflow.end_run()
