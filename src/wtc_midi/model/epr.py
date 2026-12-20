"""Step 3a: Mode B Score-Only Expressive Performance Renderer (`EPRNet`).

Maps a sequence of symbolic score features `X` of shape `(B, N, 8)`
to expressive performance targets `Y_hat` of shape `(B, N, 4)`:
  0: vel_norm         -> (velocity - 64.0) / 32.0
  1: log_local_bpm    -> log(local_bpm / 90.0)
  2: onset_offset_sec -> micro-timing offset in seconds
  3: log_dur_ratio    -> log(played_dur_sec / expected_dur_sec)
"""

from __future__ import annotations

import torch
from torch import nn

from wtc_midi.model.dataset import TARGET_NAMES
from wtc_midi.model.features import FEATURE_NAMES


class EPRNet(nn.Module):
    """Bidirectional GRU sequence model for score-only expressive rendering."""

    def __init__(
        self,
        in_features: int = len(FEATURE_NAMES),   # 8
        hidden_size: int = 64,
        num_layers: int = 2,
        out_features: int = len(TARGET_NAMES),   # 4
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        
        self.input_proj = nn.Linear(in_features, hidden_size)

        # Bidirectional GRU over the note sequence

        self.gru = nn.GRU(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        # Output head: bidirectional GRU emits (forward + backward) = hidden_size * 2
        self.head = nn.Linear(hidden_size * 2, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: `(B, N, 8)` -> `(B, N, 4)`."""
        h = torch.relu(self.input_proj(x))
        seq_out, _ = self.gru(h)
        return self.head(seq_out)
