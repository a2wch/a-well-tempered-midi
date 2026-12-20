"""Step 3b: Training & evaluation loop for Mode B `EPRNet`.

Trains `EPRNet` on aligned `(MusicXML, Performance MIDI)` pairs using:
  - Masked Huber loss (ignores `rescued=True` fallback targets)
  - Pairwise Voice-Balance loss (preserves melody-over-accompaniment contrast)
  - Temporal Smoothness loss on `log_local_bpm` (prevents erratic BPM spikes)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from wtc_midi.model.dataset import (
    PieceExample,
    build_piece_example,
    load_pair_manifest,
    split_by_piece,
)
from wtc_midi.model.epr import EPRNet


def compute_epr_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    onset_beats: torch.Tensor,
    voice_balance_weight: float = 0.25,
    tempo_smooth_weight: float = 0.5,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute composite Mode B loss for a single piece `(1, N, 4)`."""
    valid = mask.bool()
    if not valid.any():
        zero = pred.sum() * 0.0
        return zero, {"huber": 0.0, "voice": 0.0, "smooth": 0.0}

    pred_v = pred[0, valid]      # (M, 4)
    target_v = target[0, valid]  # (M, 4)

    huber = nn.functional.huber_loss(pred_v, target_v, delta=1.0)

    # Pairwise voice-balance loss on simultaneous chord notes (same onset beat).
    vel_pred = pred[0, :, 0]
    vel_true = target[0, :, 0]
    same_onset = (onset_beats.unsqueeze(0) - onset_beats.unsqueeze(1)).abs() < 1e-3
    pair_mask = torch.triu(same_onset, diagonal=1) & valid.unsqueeze(0) & valid.unsqueeze(1)
    if pair_mask.any():
        diff_pred = vel_pred.unsqueeze(1) - vel_pred.unsqueeze(0)
        diff_true = vel_true.unsqueeze(1) - vel_true.unsqueeze(0)
        voice_loss = nn.functional.l1_loss(diff_pred[pair_mask], diff_true[pair_mask])
    else:
        voice_loss = pred.sum() * 0.0

    # Tempo smoothness penalty on consecutive local-BPM predictions.
    if pred.shape[1] > 1:
        bpm_pred = pred[0, :, 1]
        smooth_loss = (bpm_pred[1:] - bpm_pred[:-1]).pow(2).mean()
    else:
        smooth_loss = pred.sum() * 0.0

    total = huber + voice_balance_weight * voice_loss + tempo_smooth_weight * smooth_loss
    return total, {
        "huber": float(huber.detach().item()),
        "voice": float(voice_loss.detach().item()),
        "smooth": float(smooth_loss.detach().item()),
    }


@torch.no_grad()
def evaluate_example(model: EPRNet, ex: PieceExample) -> dict[str, float]:
    """Compute human-readable Velocity MAE and Timing MAE (ms) on one piece."""
    model.eval()
    x = torch.from_numpy(ex.score_features.X).unsqueeze(0)
    pred = model(x)[0].cpu().numpy()
    mask = ex.mask if ex.mask.any() else np.ones(len(pred), dtype=bool)

    vel_pred = np.clip(pred[mask, 0] * 32.0 + 64.0, 1.0, 127.0)
    vel_true = np.clip(ex.Y[mask, 0] * 32.0 + 64.0, 1.0, 127.0)
    vel_mae = float(np.abs(vel_pred - vel_true).mean())

    onset_err_ms = float(
        np.abs(pred[mask, 2] - ex.Y[mask, 2]).mean() * 1000.0
    )
    return {"vel_mae": vel_mae, "onset_mae_ms": onset_err_ms}


def train_epr(
    train_examples: list[PieceExample],
    val_examples: list[PieceExample],
    out_weights: Path,
    epochs: int = 80,
    lr: float = 2e-3,
    hidden_size: int = 64,
    num_layers: int = 2,
    seed: int = 42,
) -> tuple[EPRNet, dict[str, float]]:
    """Train `EPRNet` on `train_examples` and save checkpoint to `out_weights`."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = EPRNet(hidden_size=hidden_size, num_layers=num_layers)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    last_loss = 0.0
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        for ex in train_examples:
            x = torch.from_numpy(ex.score_features.X).unsqueeze(0)
            y = torch.from_numpy(ex.Y).unsqueeze(0)
            m = torch.from_numpy(ex.mask)
            onsets = torch.from_numpy(ex.score_features.onset_beats)

            pred = model(x)
            loss, _ = compute_epr_loss(pred, y, m, onsets)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            epoch_loss += float(loss.item())

        last_loss = epoch_loss / max(1, len(train_examples))
        if epoch == 1 or epoch % 20 == 0 or epoch == epochs:
            print(f"Epoch {epoch:3d}/{epochs} | train_loss={last_loss:.4f}")

    out_weights = Path(out_weights)
    out_weights.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "hidden_size": hidden_size,
            "num_layers": num_layers,
        },
        out_weights,
    )

    metrics = {"train_loss": last_loss}
    for ex in val_examples:
        eval_m = evaluate_example(model, ex)
        metrics[f"{ex.piece_id}_vel_mae"] = eval_m["vel_mae"]
        metrics[f"{ex.piece_id}_onset_mae_ms"] = eval_m["onset_mae_ms"]
    return model, metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Mode B EPRNet.")
    parser.add_argument("--manifest", type=Path, required=True, help="JSON pair manifest.")
    parser.add_argument("--out", type=Path, default=Path("weights/epr_base.pt"))
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--test-piece", action="append", default=[])
    args = parser.parse_args()

    pairs = load_pair_manifest(args.manifest)
    examples = [build_piece_example(pid, sp, mp) for pid, sp, mp in pairs]
    train_ex, _, test_ex = split_by_piece(examples, test_piece_ids=set(args.test_piece))
    _, metrics = train_epr(train_ex, test_ex, args.out, epochs=args.epochs, lr=args.lr)
    print("Saved:", args.out)
    print("Metrics:", {k: round(v, 3) for k, v in metrics.items()})


if __name__ == "__main__":
    main()
