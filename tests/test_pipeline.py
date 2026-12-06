"""End-to-end run of every pipeline stage on a tiny synthetic dataset (CPU, a few minutes)."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import REPO_ROOT

pytestmark = pytest.mark.slow

COMMON = [
    "trainer.accelerator=cpu",
    "trainer.precision=32-true",
    "data.num_workers=0",
    "data.pin_memory=false",
]
SKELETON = [
    "experiment=skeleton",
    *COMMON,
    "trainer.max_epochs=3",
    "data.batch_size=16",
    "data.dataset.num_frames=16",
    "model.dim=32",
    "model.depth=1",
    "model.num_heads=4",
]
RGB = [
    "experiment=rgb",
    *COMMON,
    "trainer.max_epochs=2",
    "trainer.accumulate_grad_batches=1",
    "data.batch_size=4",
    "model.arch=r3d_18",
    "model.pretrained=false",
    "data.dataset.num_frames=8",
    "data.dataset.interval=1",
    "data.dataset.size=64",
]


def run(module: str, *overrides: str, cwd: Path) -> str:
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env.update(
        RSL_CONFIG_DIR=str(REPO_ROOT / "configs"),
        MLFLOW_TRACKING_URI=f"sqlite:///{cwd}/mlflow.db",
        MLFLOW_DISABLE_AGENT_HINT="1",
    )
    proc = subprocess.run(
        [sys.executable, "-m", module, *overrides],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=1200,
    )
    assert proc.returncode == 0, f"{module} failed:\n{proc.stdout[-3000:]}\n{proc.stderr[-6000:]}"
    return proc.stdout


def test_full_pipeline(synthetic_root, hand_landmarker_path):
    root = synthetic_root
    run("rsl.cli.split", cwd=root)
    split = json.loads((root / "metrics/split.json").read_text())
    assert split["user_overlap"] == 0 and split["val_classes"] == split["classes"]

    run("rsl.cli.prepare_landmarks", cwd=root)
    run("rsl.cli.prepare_videos", "num_workers=2", cwd=root)
    assert (root / "data/processed/landmarks.npz").exists()

    for overrides in (SKELETON, RGB):
        run("rsl.cli.train", *overrides, cwd=root)
        run("rsl.cli.evaluate", *overrides, cwd=root)
        run("rsl.cli.export", *overrides, cwd=root)
    for name in ("skeleton", "rgb"):
        metrics = json.loads((root / f"metrics/{name}.json").read_text())
        assert set(metrics) == {"val", "test"} and 0 <= metrics["test"]["top1"] <= 1
        assert (root / f"models/onnx/{name}.onnx").exists()

    run("rsl.cli.ensemble", cwd=root)
    ens = json.loads((root / "metrics/ensemble.json").read_text())
    assert 0 <= ens["weight"] <= 1 and "ensemble" in ens["test"]

    if hand_landmarker_path is None:
        pytest.skip("MediaPipe hand_landmarker.task not available (set RSL_HAND_LANDMARKER)")
    video = next((root / "data/raw/slovo/test").glob("*.mp4"))
    inference = [
        f"inference.hand_landmarker={hand_landmarker_path}",
        "inference.providers=[CPUExecutionProvider]",
    ]
    for mode in ("fast", "accurate"):
        out = run("rsl.cli.predict", f"video={video}", f"mode={mode}", *inference, cwd=root)
        result = json.loads(out[out.index("{") :])
        assert len(result["top_k"]) == 5 and result["mode"] == mode
    run("rsl.cli.benchmark", "num_videos=3", "warmup=1", "video_dir=data/raw/slovo", *inference, cwd=root)
    latency = json.loads((root / "metrics/latency.json").read_text())
    assert latency["fast"]["stream_fps"] > 0 and "accurate" in latency
