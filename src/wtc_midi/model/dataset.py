
from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from wtc_midi.align import align_performance_to_score
from wtc_midi.model.features import ScoreFeatures, extract_score_features

TARGET_NAMES: tuple[str, ...] = (
    "vel_norm",
    "log_local_bpm",
    "onset_offset_sec",
    "log_dur_ratio",
)

MIN_BPM = 30.0
MAX_BPM = 240.0
REF_BPM = 90.0
MAX_ONSET_OFFSET_SEC = 0.15
MIN_DUR_RATIO = 0.2
MAX_DUR_RATIO = 2.5


@dataclass(slots=True)
class PieceExample:
    """One aligned `(score, performance)` piece ready for Mode B training."""

    piece_id: str
    score_features: ScoreFeatures
    Y: np.ndarray        # shape (N, 4), float32 — finite targets
    mask: np.ndarray     # shape (N,), bool — True only for matched (non-rescued) notes
    match_rate: float


def _match_aligned_notes_to_score(
    sf: ScoreFeatures,
    aligned_notes: list,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Map aligned performance notes onto the exact sorted order of `sf`.

    Matches by `score_id` when possible, falling back to `(round(beat, 3), pitch)`
    when a score had missing/reassigned MusicXML IDs.
    """
    n_notes = len(sf.note_ids)
    velocities = np.full(n_notes, 64.0, dtype=np.float32)
    onsets_sec = np.zeros(n_notes, dtype=np.float32)
    durations_sec = np.full(n_notes, 0.5, dtype=np.float32)
    matched_mask = np.zeros(n_notes, dtype=bool)

    by_id = {note.score_id: note for note in aligned_notes}
    by_beat_pitch: dict[tuple[float, int], list] = defaultdict(list)
    for note in aligned_notes:
        key = (round(float(note.beat_onset), 3), int(note.pitch))
        by_beat_pitch[key].append(note)

    for i in range(n_notes):
        nid = sf.note_ids[i]
        note = by_id.get(nid)
        if note is None:
            key = (round(float(sf.onset_beats[i]), 3), int(sf.pitches[i]))
            candidates = by_beat_pitch.get(key)
            if candidates:
                note = candidates.pop(0)

        if note is None:
            continue

        velocities[i] = float(note.velocity)
        onsets_sec[i] = float(note.onset_sec)
        durations_sec[i] = max(1e-3, float(note.offset_sec) - float(note.onset_sec))
        matched_mask[i] = not bool(note.rescued)

    return velocities, onsets_sec, durations_sec, matched_mask


def _estimate_tempo_curve(
    onset_beats: np.ndarray,
    onsets_sec: np.ndarray,
    matched_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate smooth local BPM and expected beat-level onset time in seconds."""
    n_notes = len(onset_beats)
    if int(matched_mask.sum()) < 2:
        default_spb = 60.0 / REF_BPM
        return (
            np.full(n_notes, REF_BPM, dtype=np.float32),
            (onset_beats * default_spb).astype(np.float32),
        )

    # Collapse simultaneous chord notes to one median onset time per beat position.
    beat_times: dict[float, list[float]] = defaultdict(list)
    for beat, sec, is_matched in zip(onset_beats, onsets_sec, matched_mask):
        if is_matched:
            beat_times[round(float(beat), 3)].append(float(sec))

    sorted_beats = np.array(sorted(beat_times.keys()), dtype=np.float64)
    anchor_secs = np.array(
        [np.median(beat_times[b]) for b in sorted_beats], dtype=np.float64
    )

    if len(sorted_beats) < 2:
        default_spb = 60.0 / REF_BPM
        return (
            np.full(n_notes, REF_BPM, dtype=np.float32),
            (onset_beats * default_spb).astype(np.float32),
        )

    # Compute local sec/beat via finite differences between adjacent beat anchors.
    d_beat = np.maximum(np.diff(sorted_beats), 1e-3)
    d_sec = np.diff(anchor_secs)
    seg_spb = np.clip(d_sec / d_beat, 60.0 / MAX_BPM, 60.0 / MIN_BPM)

    # Assign each anchor the average of its adjacent segment slopes (smooth endpoints).
    anchor_spb = np.empty_like(sorted_beats)
    anchor_spb[0] = seg_spb[0]
    anchor_spb[-1] = seg_spb[-1]
    if len(sorted_beats) > 2:
        anchor_spb[1:-1] = 0.5 * (seg_spb[:-1] + seg_spb[1:])

    note_spb = np.interp(onset_beats, sorted_beats, anchor_spb)
    local_bpm = np.clip(60.0 / note_spb, MIN_BPM, MAX_BPM).astype(np.float32)
    expected_onset_sec = np.interp(onset_beats, sorted_beats, anchor_secs).astype(
        np.float32
    )
    return local_bpm, expected_onset_sec


def build_piece_example(
    piece_id: str,
    score_path: Path,
    midi_path: Path,
) -> PieceExample:
    """Align one `(MusicXML, Performance MIDI)` pair and compute `(X, Y, mask)`."""
    sf = extract_score_features(Path(score_path))
    alignment = align_performance_to_score(Path(score_path), Path(midi_path))

    velocities, onsets_sec, durations_sec, matched_mask = _match_aligned_notes_to_score(
        sf, alignment.notes
    )
    local_bpm, expected_onset_sec = _estimate_tempo_curve(
        sf.onset_beats, onsets_sec, matched_mask
    )

    vel_norm = ((velocities - 64.0) / 32.0).astype(np.float32)
    log_local_bpm = np.log(local_bpm / REF_BPM).astype(np.float32)
    onset_offset_sec = np.clip(
        onsets_sec - expected_onset_sec, -MAX_ONSET_OFFSET_SEC, MAX_ONSET_OFFSET_SEC
    ).astype(np.float32)

    expected_dur_sec = np.maximum(
        sf.duration_beats * (60.0 / local_bpm), 1e-3
    )
    dur_ratio = np.clip(
        durations_sec / expected_dur_sec, MIN_DUR_RATIO, MAX_DUR_RATIO
    )
    log_dur_ratio = np.log(dur_ratio).astype(np.float32)

    Y = np.column_stack(
        [vel_norm, log_local_bpm, onset_offset_sec, log_dur_ratio]
    ).astype(np.float32)

    assert Y.shape == (len(sf.note_ids), len(TARGET_NAMES))
    assert np.isfinite(Y).all(), f"Target matrix contains NaN/Inf for {piece_id}!"

    return PieceExample(
        piece_id=piece_id,
        score_features=sf,
        Y=Y,
        mask=matched_mask,
        match_rate=float(alignment.match_rate),
    )


def load_pair_manifest(manifest_path: Path) -> list[tuple[str, Path, Path]]:
    """Load a JSON list of `{piece_id, score_path, midi_path}` records."""
    raw = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    pairs: list[tuple[str, Path, Path]] = []
    for entry in raw:
        pairs.append(
            (
                str(entry["piece_id"]),
                Path(entry["score_path"]),
                Path(entry["midi_path"]),
            )
        )
    return pairs


def split_by_piece(
    examples: list[PieceExample],
    val_piece_ids: set[str] | None = None,
    test_piece_ids: set[str] | None = None,
) -> tuple[list[PieceExample], list[PieceExample], list[PieceExample]]:
    """Split examples strictly by `piece_id` to prevent train/val/test data leakage."""
    val_ids = val_piece_ids or set()
    test_ids = test_piece_ids or set()
    overlap = val_ids & test_ids
    if overlap:
        raise ValueError(f"Piece IDs appear in both val and test splits: {overlap}")

    train, val, test = [], [], []
    for ex in examples:
        if ex.piece_id in test_ids:
            test.append(ex)
        elif ex.piece_id in val_ids:
            val.append(ex)
        else:
            train.append(ex)
    return train, val, test


def summarize_examples(examples: list[PieceExample]) -> dict[str, dict]:
    """Return compact shape/distribution diagnostics for sanity-checking a dataset."""
    summary: dict[str, dict] = {}
    for ex in examples:
        valid_y = ex.Y[ex.mask] if ex.mask.any() else ex.Y
        summary[ex.piece_id] = {
            "n_notes": int(len(ex.score_features.note_ids)),
            "matched_notes": int(ex.mask.sum()),
            "match_rate": round(ex.match_rate, 3),
            "X_shape": tuple(int(d) for d in ex.score_features.X.shape),
            "Y_shape": tuple(int(d) for d in ex.Y.shape),
            "target_mean": {
                name: round(float(val), 3)
                for name, val in zip(TARGET_NAMES, valid_y.mean(axis=0))
            },
            "target_std": {
                name: round(float(val), 3)
                for name, val in zip(TARGET_NAMES, valid_y.std(axis=0))
            },
        }
    return summary
