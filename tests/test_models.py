import numpy as np
import pytest
import torch

from rsl.data.augment.skeleton import SkeletonAugment
from rsl.export.onnx import check_parity, export_to_onnx
from rsl.models.gru_baseline import GRUBaseline
from rsl.models.skeleton_transformer import SkeletonTransformer
from rsl.models.video_classifier import VideoClassifier


def _skeleton_inputs(b=2, t=32):
    x = torch.randn(b, t, 42, 3)
    mask = (torch.rand(b, t, 42) > 0.3).float()
    mask[:, -5:] = 0
    return {"x": x, "mask": mask}


def test_skeleton_forward_and_masking():
    model = SkeletonTransformer(num_classes=10, max_frames=32, dim=64, depth=2, num_heads=4).eval()
    inputs = _skeleton_inputs()
    out = model(**inputs)
    assert out.shape == (2, 10) and torch.isfinite(out).all()
    empty = {"x": torch.zeros(1, 32, 42, 3), "mask": torch.zeros(1, 32, 42)}
    assert torch.isfinite(model(**empty)).all()
    x2 = inputs["x"].clone()
    x2[inputs["mask"] == 0] = 100.0
    assert torch.allclose(model(**inputs), model(x=x2, mask=inputs["mask"]), atol=1e-5)


def test_skeleton_onnx_parity(tmp_path):
    model = SkeletonTransformer(num_classes=10, max_frames=32, dim=64, depth=2, num_heads=4).eval()
    inputs = _skeleton_inputs()
    path = export_to_onnx(model, inputs, tmp_path / "s.onnx")
    assert check_parity(model, inputs, path) < 1e-3
    single = {k: v[:1] for k, v in inputs.items()}
    assert check_parity(model, single, path) < 1e-3


def test_gru_forward_and_masking():
    model = GRUBaseline(num_classes=10, hidden_size=32, num_layers=1).eval()
    inputs = _skeleton_inputs()
    out = model(**inputs)
    assert out.shape == (2, 10) and torch.isfinite(out).all()
    empty = {"x": torch.zeros(1, 32, 42, 3), "mask": torch.zeros(1, 32, 42)}
    assert torch.isfinite(model(**empty)).all()
    x2 = inputs["x"].clone()
    x2[inputs["mask"] == 0] = 100.0
    assert torch.allclose(model(**inputs), model(x=x2, mask=inputs["mask"]), atol=1e-5)


def test_gru_onnx_parity(tmp_path):
    model = GRUBaseline(num_classes=10, hidden_size=32, num_layers=1).eval()
    inputs = _skeleton_inputs()
    path = export_to_onnx(model, inputs, tmp_path / "g.onnx")
    assert check_parity(model, inputs, path) < 1e-3
    single = {k: v[:1] for k, v in inputs.items()}
    assert check_parity(model, single, path) < 1e-3


def test_skeleton_augment_contract():
    aug = SkeletonAugment(p_flip=1.0)
    rng = np.random.default_rng(0)
    pts, mask = np.random.rand(40, 42, 3).astype(np.float32), np.ones((40, 42), bool)
    pts, mask = aug.temporal(pts, mask, rng)
    assert pts.shape[0] == mask.shape[0]
    out, m = aug.spatial(np.random.rand(16, 42, 3).astype(np.float32), np.ones((16, 42), np.float32), rng)
    assert out.shape == (16, 42, 3) and (out[m == 0] == 0).all()


def test_video_classifier_head_replaced():
    model = VideoClassifier(num_classes=7, arch="r3d_18", pretrained=False).eval()
    out = model(torch.randn(1, 3, 8, 64, 64))
    assert out.shape == (1, 7)


@pytest.mark.slow
def test_mvit_v2_s_32_frames_and_onnx(tmp_path):
    model = VideoClassifier(num_classes=5, arch="mvit_v2_s", pretrained=False, num_frames=32).eval()
    video = torch.randn(2, 3, 32, 224, 224)
    with torch.no_grad():
        assert model(video).shape == (2, 5)
    path = export_to_onnx(model, {"video": video}, tmp_path / "m.onnx")
    assert check_parity(model, {"video": video}, path, atol=1e-2) < 1e-2


def test_mvit_temporal_adaptation_keeps_spatial_weights():
    from torchvision.models import get_model

    from rsl.models.video_classifier import adapt_mvit_temporal_size

    src = get_model("mvit_v2_s", weights=None)
    before = {k: v.clone() for k, v in src.state_dict().items()}
    model = adapt_mvit_temporal_size(src, 32)
    after = model.state_dict()
    changed = [k for k in before if before[k].shape != after[k].shape]
    assert changed and all("rel_pos_t" in k for k in changed)
    assert all(after[k].shape[0] == 31 for k in changed)
    assert torch.equal(before["conv_proj.weight"], after["conv_proj.weight"])
