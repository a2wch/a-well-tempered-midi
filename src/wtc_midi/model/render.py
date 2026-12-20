"""Step 4: Score-only expressive MIDI renderer using a trained `EPRNet`.

Loads a `.pt` checkpoint, runs `EPRNet` in `eval()` / `torch.no_grad()` on any
unseen `.musicxml` score (zero target MP3), applies same-voice monotonicity
projection so rapid runs never invert note order, and writes a Type-1 MIDI.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pretty_midi
import torch

from wtc_midi.model.dataset import (
    MAX_BPM,
    MAX_DUR_RATIO,
    MAX_ONSET_OFFSET_SEC,
    MIN_BPM,
    MIN_DUR_RATIO,
    REF_BPM,
)
from wtc_midi.model.epr import EPRNet
from wtc_midi.model.features import extract_score_features
from wtc_midi.postprocess import (
    DEFAULT_HEADROOM_CEILING,
    DEFAULT_TARGET_P95,
    apply_velocity_curve,
    compute_auto_headroom_scale,
)
from wtc_midi.types import VelocityCurveName


def load_epr_checkpoint(weights_path: Path) -> EPRNet:
    """Instantiate `EPRNet` from a checkpoint saved by `train_epr.py`."""
    ckpt = torch.load(Path(weights_path), map_location="cpu", weights_only=True)
    model = EPRNet(
        hidden_size=int(ckpt["hidden_size"]),
        num_layers=int(ckpt["num_layers"]),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def _enforce_same_voice_monotonicity(
    onsets_sec: np.ndarray,
    voices: np.ndarray,
    min_gap_sec: float = 1e-3,
) -> np.ndarray:
    """Guarantee strictly increasing onsets within each distinct voice."""
    fixed = onsets_sec.copy()
    last_time_by_voice: dict[int, float] = {}
    for i in range(len(fixed)):
        v = int(voices[i])
        t = max(0.0, float(fixed[i]))
        if v in last_time_by_voice and t < last_time_by_voice[v] + min_gap_sec:
            t = last_time_by_voice[v] + min_gap_sec
        fixed[i] = t
        last_time_by_voice[v] = t
    return fixed


@torch.no_grad()
def render_score_to_midi(
    score_path: Path,
    weights_path: Path,
    out_midi_path: Path,
    expressivity: float = 1.0,
    base_bpm: float | None = None,
    vel_curve: VelocityCurveName = "linear",
    auto_normalize: bool = True,
    target_p95: float = DEFAULT_TARGET_P95,
    headroom_ceiling: float = DEFAULT_HEADROOM_CEILING,
) -> dict[str, float]:
    """Render an unseen MusicXML score directly to an expressive MIDI file."""
    sf = extract_score_features(Path(score_path))
    model = load_epr_checkpoint(Path(weights_path))

    x = torch.from_numpy(sf.X).unsqueeze(0)
    pred = model(x)[0].cpu().numpy()

    # Decode raw velocities, then reuse Stage 3 postprocess curve + auto-headroom gain.
    raw_velocities = np.clip(
        64.0 + (pred[:, 0] * 32.0) * expressivity, 1.0, 127.0
    )
    curved_velocities = np.array(
        [apply_velocity_curve(float(v), vel_curve) for v in raw_velocities],
        dtype=np.float64,
    )
    auto_scale = (
        compute_auto_headroom_scale(
            curved_velocities.tolist(),
            target_p95=target_p95,
            headroom_ceiling=headroom_ceiling,
        )
        if auto_normalize
        else 1.0
    )
    velocities = np.clip(np.round(curved_velocities * auto_scale), 1, 127).astype(int)

    log_bpm = pred[:, 1] * expressivity
    local_bpm = np.clip(REF_BPM * np.exp(log_bpm), MIN_BPM, MAX_BPM)
    if base_bpm is not None:
        local_bpm = np.clip(local_bpm * (base_bpm / np.median(local_bpm)), MIN_BPM, MAX_BPM)

    # Integrate beat-by-beat tempo curve into cumulative seconds.
    onset_beats = sf.onset_beats.astype(np.float64)
    beat_secs = np.zeros(len(onset_beats), dtype=np.float64)
    for i in range(1, len(onset_beats)):
        d_beat = max(0.0, onset_beats[i] - onset_beats[i - 1])
        avg_bpm = 0.5 * (local_bpm[i] + local_bpm[i - 1])
        beat_secs[i] = beat_secs[i - 1] + d_beat * (60.0 / avg_bpm)

    timing_offset = np.clip(
        pred[:, 2] * expressivity, -MAX_ONSET_OFFSET_SEC, MAX_ONSET_OFFSET_SEC
    )
    onsets_sec = _enforce_same_voice_monotonicity(
        (beat_secs + timing_offset).astype(np.float64), sf.voices
    )

    dur_ratio = np.clip(
        np.exp(pred[:, 3] * expressivity), MIN_DUR_RATIO, MAX_DUR_RATIO
    )
    durations_sec = np.maximum(
        sf.duration_beats * (60.0 / local_bpm) * dur_ratio, 0.04
    )

    midi = pretty_midi.PrettyMIDI(initial_tempo=float(np.median(local_bpm)))
    piano = pretty_midi.Instrument(program=0, name="Acoustic Grand Piano")
    for i in range(len(sf.note_ids)):
        start = float(onsets_sec[i])
        end = start + float(durations_sec[i])
        piano.notes.append(
            pretty_midi.Note(
                velocity=int(velocities[i]),
                pitch=int(sf.pitches[i]),
                start=start,
                end=end,
            )
        )
    midi.instruments.append(piano)

    out_midi_path = Path(out_midi_path)
    out_midi_path.parent.mkdir(parents=True, exist_ok=True)
    midi.write(str(out_midi_path))

    return {
        "n_notes": float(len(sf.note_ids)),
        "vel_min": float(velocities.min()),
        "vel_max": float(velocities.max()),
        "vel_p95": float(np.percentile(velocities, 95)),
        "vel_std": float(velocities.std()),
        "auto_scale": float(auto_scale),
        "bpm_median": float(np.median(local_bpm)),
        "bpm_min": float(local_bpm.min()),
        "bpm_max": float(local_bpm.max()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Render an expressive MIDI from score only.")
    parser.add_argument("--score", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=Path("weights/epr_base.pt"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--expressivity", type=float, default=1.0)
    parser.add_argument("--base-bpm", type=float, default=None)
    args = parser.parse_args()

    stats = render_score_to_midi(
        args.score,
        args.weights,
        args.out,
        expressivity=args.expressivity,
        base_bpm=args.base_bpm,
    )
    print("Rendered:", args.out)
    print("Stats:", {k: round(v, 2) for k, v in stats.items()})


if __name__ == "__main__":
    main()
