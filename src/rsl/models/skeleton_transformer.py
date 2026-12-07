"""Transformer classifier over hand keypoint sequences.

Input: x [B, T, 42, 3] normalized coordinates, mask [B, T, 42] (1 = point detected).
Per-frame features are computed inside the model (so ONNX export contains them and the service only has
to provide normalized points): global coordinates, wrist-relative coordinates scaled by hand size,
velocities, pairwise in-hand distances and the mask itself. A stack of Conv1d+Transformer blocks
(Conformer-like, as in top Kaggle ASL Signs solutions) models time; masked mean pooling + linear head.
Attention is written with plain matmuls so the model exports cleanly to ONNX.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn

from rsl.data.landmarks.hands import MIDDLE_MCP, NUM_HAND_POINTS, NUM_HANDS, NUM_POINTS, WRIST

NEG_INF = -1e4


class DropPath(nn.Module):
    def __init__(self, p: float = 0.0) -> None:
        super().__init__()
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.p == 0.0:
            return x
        keep = torch.rand(x.shape[0], *([1] * (x.ndim - 1)), device=x.device) >= self.p
        return x * keep.to(x.dtype) / (1.0 - self.p)


class HandFeatures(nn.Module):
    def __init__(self, use_local: bool = True, use_velocity: bool = True, use_distances: bool = True) -> None:
        super().__init__()
        self.use_local = use_local
        self.use_velocity = use_velocity
        self.use_distances = use_distances
        iu = torch.triu_indices(NUM_HAND_POINTS, NUM_HAND_POINTS, offset=1)
        self.register_buffer("pair_i", iu[0], persistent=False)
        self.register_buffer("pair_j", iu[1], persistent=False)
        self.num_pairs = iu.shape[1]

    @property
    def dim(self) -> int:
        d = NUM_POINTS * 3 + NUM_POINTS
        if self.use_local:
            d += NUM_POINTS * 3
        if self.use_velocity:
            d += NUM_POINTS * 3
        if self.use_distances:
            d += NUM_HANDS * self.num_pairs
        return d

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        b, t = x.shape[:2]
        m = mask.unsqueeze(-1)
        x = x * m
        feats = [x.reshape(b, t, -1), mask]
        hands = x.reshape(b, t, NUM_HANDS, NUM_HAND_POINTS, 3)
        hand_mask = mask.reshape(b, t, NUM_HANDS, NUM_HAND_POINTS)
        hand_visible = hand_mask.amax(dim=-1, keepdim=True)
        hand_size = (
            (hands[..., MIDDLE_MCP, :2] - hands[..., WRIST, :2]).norm(dim=-1, keepdim=True).clamp_min(1e-3)
        )

        if self.use_local:
            local = (hands - hands[..., WRIST : WRIST + 1, :]) / hand_size.unsqueeze(-1)
            local = local * hand_mask.unsqueeze(-1)
            feats.append(local.reshape(b, t, -1))
        if self.use_velocity:
            vel = x[:, 1:] - x[:, :-1]
            vel = vel * (m[:, 1:] * m[:, :-1])
            vel = torch.cat([torch.zeros_like(x[:, :1]), vel], dim=1)
            feats.append(vel.reshape(b, t, -1))
        if self.use_distances:
            diff = hands[..., self.pair_i, :2] - hands[..., self.pair_j, :2]
            dist = torch.sqrt((diff**2).sum(-1) + 1e-8) / hand_size
            dist = dist * hand_visible
            feats.append(dist.reshape(b, t, -1))
        return torch.cat(feats, dim=-1)


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, attn_bias: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        qkv = self.qkv(x).reshape(b, t, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim) + attn_bias
        attn = self.attn_drop(scores.softmax(dim=-1))
        out = (attn @ v).transpose(1, 2).reshape(b, t, d)
        return self.proj(out)


class ConvModule(nn.Module):
    def __init__(self, dim: int, kernel_size: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.pw1 = nn.Linear(dim, dim * 2)
        self.dw = nn.Conv1d(dim, dim, kernel_size, padding=kernel_size // 2, groups=dim)
        self.bn = nn.BatchNorm1d(dim)
        self.pw2 = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, frame_mask: torch.Tensor) -> torch.Tensor:
        y = F.glu(self.pw1(self.norm(x)), dim=-1) * frame_mask
        y = self.dw(y.transpose(1, 2))
        y = F.silu(self.bn(y)).transpose(1, 2)
        return self.drop(self.pw2(y))


class Block(nn.Module):
    def __init__(
        self, dim: int, num_heads: int, mlp_ratio: float, dropout: float, drop_path: float, conv_kernel: int
    ) -> None:
        super().__init__()
        self.conv = ConvModule(dim, conv_kernel, dropout) if conv_kernel > 0 else None
        self.norm1 = nn.LayerNorm(dim)
        self.attn = MultiHeadSelfAttention(dim, num_heads, dropout)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, dim)
        )
        self.drop = nn.Dropout(dropout)
        self.drop_path = DropPath(drop_path)

    def forward(self, x: torch.Tensor, frame_mask: torch.Tensor, attn_bias: torch.Tensor) -> torch.Tensor:
        if self.conv is not None:
            x = x + self.drop_path(self.conv(x, frame_mask))
        x = x + self.drop_path(self.drop(self.attn(self.norm1(x), attn_bias)))
        x = x + self.drop_path(self.drop(self.mlp(self.norm2(x))))
        return x * frame_mask


class SkeletonTransformer(nn.Module):
    def __init__(
        self,
        num_classes: int,
        max_frames: int = 64,
        dim: int = 256,
        depth: int = 6,
        num_heads: int = 8,
        mlp_ratio: float = 2.0,
        dropout: float = 0.2,
        drop_path: float = 0.1,
        head_dropout: float = 0.3,
        conv_kernel: int = 7,
        use_local: bool = True,
        use_velocity: bool = True,
        use_distances: bool = True,
    ) -> None:
        super().__init__()
        self.features = HandFeatures(use_local, use_velocity, use_distances)
        self.embed = nn.Sequential(
            nn.Linear(self.features.dim, dim * 2),
            nn.LayerNorm(dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
        )
        self.pos_embed = nn.Parameter(torch.zeros(1, max_frames, dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        rates = torch.linspace(0, drop_path, depth).tolist()
        self.blocks = nn.ModuleList(
            [Block(dim, num_heads, mlp_ratio, dropout, rates[i], conv_kernel) for i in range(depth)]
        )
        self.norm = nn.LayerNorm(dim)
        self.head_drop = nn.Dropout(head_dropout)
        self.head = nn.Linear(dim, num_classes)

    def head_parameters(self) -> list[nn.Parameter]:
        return list(self.head.parameters())

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        t = x.shape[1]
        frame_mask = mask.amax(dim=-1)
        no_valid = (frame_mask.sum(dim=1, keepdim=True) == 0).to(frame_mask.dtype)
        first = torch.zeros_like(frame_mask)
        first[:, 0] = 1.0
        frame_mask = torch.clamp(frame_mask + no_valid * first, max=1.0)

        h = self.embed(self.features(x, mask)) + self.pos_embed[:, :t]
        fm = frame_mask.unsqueeze(-1)
        h = h * fm
        attn_bias = ((1.0 - frame_mask) * NEG_INF)[:, None, None, :]
        for block in self.blocks:
            h = block(h, fm, attn_bias)
        h = self.norm(h)
        pooled = (h * fm).sum(dim=1) / fm.sum(dim=1).clamp_min(1.0)
        return self.head(self.head_drop(pooled))
