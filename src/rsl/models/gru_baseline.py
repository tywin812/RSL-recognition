"""GRU baseline over MediaPipe hand keypoint sequences.

Input: x [B, T, 42, 3] normalized coordinates, mask [B, T, 42] (1 = point detected).
The sequence of per-frame keypoints is projected to `hidden_size`, passed through a (bi)GRU and
pooled over time with the frame mask. The mask can be appended to the per-frame features so the
recurrent network sees which points were actually detected. Masked frames are zeroed before the
projection, so values under mask=0 never affect the prediction. Masked mean pooling keeps the model
fully exportable to ONNX (no pack_padded_sequence).
"""

import torch
from torch import nn

from rsl.data.landmarks.hands import NUM_POINTS


class GRUBaseline(nn.Module):
    def __init__(
        self,
        num_classes: int,
        hidden_size: int = 256,
        num_layers: int = 2,
        dropout: float = 0.3,
        bidirectional: bool = True,
        input_dropout: float = 0.1,
        use_mask_features: bool = True,
    ) -> None:
        super().__init__()
        self.use_mask_features = use_mask_features
        input_dim = NUM_POINTS * 3 + (NUM_POINTS if use_mask_features else 0)
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
            nn.Dropout(input_dropout),
        )
        self.gru = nn.GRU(
            hidden_size,
            hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        out_dim = hidden_size * (2 if bidirectional else 1)
        self.norm = nn.LayerNorm(out_dim)
        self.head_drop = nn.Dropout(dropout)
        self.head = nn.Linear(out_dim, num_classes)

    def head_parameters(self) -> list[nn.Parameter]:
        return list(self.head.parameters())

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        frame_mask = mask.amax(dim=-1, keepdim=True)
        x = x * mask.unsqueeze(-1)
        feats = x.flatten(2)
        if self.use_mask_features:
            feats = torch.cat([feats, mask * frame_mask], dim=-1)
        h = self.input_proj(feats)
        h, _ = self.gru(h)
        pooled = (h * frame_mask).sum(dim=1) / frame_mask.sum(dim=1).clamp_min(1.0)
        return self.head(self.head_drop(self.norm(pooled)))
