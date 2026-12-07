"""RGB branch: torchvision video model (MViTv2-S by default) pretrained on Kinetics-400 with a new head.

torchvision builds MViT for a fixed clip length (16 frames for the Kinetics weights). For other lengths
(e.g. 32 frames as in the Slovo paper) the pretrained model is adapted to `num_frames`: the token grid
size is updated and the temporal relative position tables are linearly interpolated to the new size.
"""

import logging

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import get_model, get_model_weights

log = logging.getLogger(__name__)


def _replace_last_linear(module: nn.Module, num_classes: int, dropout: float | None) -> nn.Linear:
    parent, name, last = None, None, None
    for mod_name, mod in module.named_modules():
        if isinstance(mod, nn.Linear):
            parent_name, _, child = mod_name.rpartition(".")
            parent, name, last = module.get_submodule(parent_name) if parent_name else module, child, mod
    if last is None:
        raise ValueError("No nn.Linear head found")
    new_head = nn.Linear(last.in_features, num_classes)
    nn.init.trunc_normal_(new_head.weight, std=0.02)
    nn.init.zeros_(new_head.bias)
    setattr(parent, name, new_head)
    if dropout is not None:
        for mod in parent.modules():
            if isinstance(mod, nn.Dropout):
                mod.p = dropout
    return new_head


def _resize_table(table: torch.Tensor, length: int) -> torch.Tensor:
    return F.interpolate(table.T.unsqueeze(0), size=length, mode="linear", align_corners=False).squeeze(0).T


def adapt_mvit_temporal_size(model: nn.Module, num_frames: int) -> nn.Module:
    """Rebuild the temporal parts of a torchvision MViT for a new clip length, keeping pretrained weights."""
    pos = model.pos_encoding
    old_tokens = pos.temporal_size
    new_tokens = num_frames // model.conv_proj.stride[0]
    if new_tokens == old_tokens:
        return model
    pos.temporal_size = new_tokens
    if getattr(pos, "temporal_pos", None) is not None:
        pos.temporal_pos = nn.Parameter(_resize_table(pos.temporal_pos.data, new_tokens))
    for module in model.modules():
        table = getattr(module, "rel_pos_t", None)
        if isinstance(table, nn.Parameter):
            new_len = (table.shape[0] + 1) * new_tokens // old_tokens - 1
            module.rel_pos_t = nn.Parameter(_resize_table(table.data, new_len))
    log.info("MViT adapted from %d to %d temporal tokens", old_tokens, new_tokens)
    return model


def build_backbone(arch: str, pretrained: bool, weights: str, num_frames: int | None, **kwargs) -> nn.Module:
    w = get_model_weights(arch)[weights] if pretrained else None
    model = get_model(arch, weights=w, **kwargs)
    if arch.startswith("mvit") and num_frames is not None:
        model = adapt_mvit_temporal_size(model, num_frames)
    return model


class VideoClassifier(nn.Module):
    def __init__(
        self,
        num_classes: int,
        arch: str = "mvit_v2_s",
        pretrained: bool = True,
        weights: str = "DEFAULT",
        num_frames: int | None = None,
        head_dropout: float | None = 0.5,
        stochastic_depth_prob: float | None = 0.2,
    ) -> None:
        super().__init__()
        kwargs = {}
        if stochastic_depth_prob is not None and arch.startswith(("mvit", "swin3d")):
            kwargs["stochastic_depth_prob"] = stochastic_depth_prob
        self.backbone = build_backbone(arch, pretrained, weights, num_frames, **kwargs)
        self.head = _replace_last_linear(self.backbone, num_classes, head_dropout)

    def head_parameters(self) -> list[nn.Parameter]:
        return list(self.head.parameters())

    def forward(self, video: torch.Tensor) -> torch.Tensor:
        return self.backbone(video)
