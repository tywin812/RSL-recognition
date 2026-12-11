"""Export trained branches to ONNX and check numerical parity with ONNX Runtime."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import onnxruntime as ort

if TYPE_CHECKING:
    import torch
    from torch import nn

log = logging.getLogger(__name__)
for _noisy in ("onnx_ir", "onnxscript", "torch.onnx"):
    logging.getLogger(_noisy).setLevel(logging.WARNING)

_PRELOADED = False


def _preload_onnxruntime_dlls() -> None:
    """Load CUDA/cuDNN libraries from pip packages before creating a GPU session."""
    global _PRELOADED
    if _PRELOADED:
        return
    _PRELOADED = True
    preload = getattr(ort, "preload_dlls", None)
    if preload is None:
        return
    try:
        preload()
    except Exception:
        log.warning("onnxruntime.preload_dlls() failed; relying on system CUDA libraries", exc_info=True)


def export_to_onnx(
    net: nn.Module,
    example_inputs: dict[str, torch.Tensor],
    path: str | Path,
    opset: int = 18,
    dynamic_batch: bool = True,
    dynamo: bool = True,
) -> Path:
    import torch

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    net = net.eval()
    names = list(example_inputs)
    args = tuple(example_inputs[n] for n in names)
    kwargs = dict(input_names=names, output_names=["logits"], opset_version=opset)
    if dynamo:
        batch = torch.export.Dim("batch", min=1, max=1024)
        shapes = {n: {0: batch} for n in names} if dynamic_batch else None
        try:
            torch.onnx.export(
                net, args, str(path), dynamo=True, dynamic_shapes=shapes, external_data=False, **kwargs
            )
            return path
        except Exception as e:
            log.warning("Dynamo ONNX export failed (%s); falling back to the TorchScript exporter", e)
    axes = {n: {0: "batch"} for n in [*names, "logits"]} if dynamic_batch else None
    torch.onnx.export(net, args, str(path), dynamo=False, dynamic_axes=axes, **kwargs)
    return path


def create_session(
    path: str | Path, providers: list[str] | None = None, threads: int | None = None
) -> ort.InferenceSession:
    _preload_onnxruntime_dlls()
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if threads:
        opts.intra_op_num_threads = threads
    available = ort.get_available_providers()
    requested = [
        p for p in (providers or ["CUDAExecutionProvider", "CPUExecutionProvider"]) if p in available
    ]
    requested = requested or ["CPUExecutionProvider"]
    try:
        session = ort.InferenceSession(str(path), sess_options=opts, providers=requested)
    except Exception:
        if requested == ["CPUExecutionProvider"]:
            raise
        log.exception("ONNX session failed with providers %s; falling back to CPU", requested)
        session = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
    actual = session.get_providers()
    log.info("ONNX session %s providers: %s", Path(path).name, actual)
    if "CUDAExecutionProvider" in requested and "CUDAExecutionProvider" not in actual:
        log.warning("CUDA was requested but ONNX Runtime is using %s", actual)
    return session


def check_parity(
    net: nn.Module, example_inputs: dict[str, torch.Tensor], path: str | Path, atol: float = 1e-3
) -> float:
    import torch

    with torch.no_grad():
        ref = net.eval()(**example_inputs).float().numpy()
    sess = create_session(path, providers=["CPUExecutionProvider"])
    out = sess.run(None, {k: v.numpy() for k, v in example_inputs.items()})[0]
    diff = float(np.abs(out - ref).max())
    if diff > atol:
        raise RuntimeError(f"ONNX output differs from PyTorch by {diff:.2e} > {atol:.0e}")
    return diff
