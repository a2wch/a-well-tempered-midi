from dataclasses import dataclass
from pathlib import Path
import numpy as np
from collections import defaultdict
import partitura

FEATURE_NAMES: tuple[str, ...] = (
    "pitch_norm",
    "log_duration",
    "is_downbeat",
    "beat_phase",
    "is_melody",
    "is_bass",
    "polyphony",
    "melodic_interval",
)

@dataclass(slots=True)
class ScoreFeatures:
    note_ids: list[str]
    onset_beats: np.ndarray      # shape (N,), float32
    duration_beats: np.ndarray   # shape (N,), float32
    pitches: np.ndarray          # shape (N,), int32
    voices: np.ndarray           # shape (N,), int32
    X: np.ndarray                # shape (N, 8), float32 — no NaNs/Infs!
    


def extract_score_features(score_path: Path) -> ScoreFeatures:
    # ------------------------------------------------------------------
    # BLOCK 1: Load & Guard (plumbing — completed)
    # ------------------------------------------------------------------
    resolved_path = Path(score_path)
    if not resolved_path.is_file():
        raise FileNotFoundError(f"Score MusicXML file not found: {resolved_path}")

    score = partitura.load_musicxml(str(resolved_path))
    note_array = score.note_array()

    if len(note_array) == 0:
        return ScoreFeatures(
            note_ids=[],
            onset_beats=np.empty(0, dtype=np.float32),
            duration_beats=np.empty(0, dtype=np.float32),
            pitches=np.empty(0, dtype=np.int32),
            voices=np.empty(0, dtype=np.int32),
            X=np.empty((0, len(FEATURE_NAMES)), dtype=np.float32),
        )

    beats_per_bar = 4.0
    parts = getattr(score, "parts", [score])
    if parts and getattr(parts[0], "time_sigs", None):
        ts_beats = float(parts[0].time_sigs[0].beats)
        if ts_beats > 0.0:
            beats_per_bar = ts_beats


    # BLOCK 2: Sort Chronologically & Normalize Metadata (plumbing — completed)
    onsets_raw = note_array["onset_beat"].astype(np.float32)
    pitches_raw = note_array["pitch"].astype(np.int32)
    order = np.lexsort((pitches_raw, onsets_raw))
    note_array = note_array[order]

    onset_beats = note_array["onset_beat"].astype(np.float32)
    duration_beats = np.maximum(note_array["duration_beat"].astype(np.float32), 0.0)
    pitches = note_array["pitch"].astype(np.int32)
    voices = note_array["voice"].astype(np.int32)
    voices = np.where(voices >= 0, voices, -1).astype(np.int32)

    raw_ids = [str(val) for val in note_array["id"]]
    has_invalid_ids = len(set(raw_ids)) != len(raw_ids) or any(
        nid in ("", "None") for nid in raw_ids
    )
    note_ids = [f"n{i:04d}" for i in range(len(note_array))] if has_invalid_ids else raw_ids

    n_notes = len(note_ids)

    # BLOCK 3: Compute the 8 ML Feature Columns (YOUR TURN!)
    # Available variables:
    #   n_notes        : int
    #   beats_per_bar  : float (e.g. 3.0 for 3/4, 4.0 for 4/4)
    #   onset_beats    : np.ndarray, shape (N,), float32
    #   duration_beats : np.ndarray, shape (N,), float32 (already >= 0.0)
    #   pitches        : np.ndarray, shape (N,), int32
    #   voices         : np.ndarray, shape (N,), int32 (-1 if unknown)
    #
    # Target: create 8 1D float32 arrays of shape (n_notes,):
    #   Col 0: pitch_norm       -> (pitches - 60.0) / 24.0
    #   Col 1: log_duration     -> np.log1p(duration_beats)
    #   Col 2: is_downbeat      -> 1.0 if (onset_beats % beats_per_bar) < 1e-3 else 0.0
    #   Col 3: beat_phase       -> (onset_beats % beats_per_bar) / beats_per_bar
    #   Col 4: is_melody        -> group indices by round(float(onset), 3); 1.0 at max pitch
    #   Col 5: is_bass          -> same onset groups; 1.0 at min pitch
    #   Col 6: polyphony        -> (size of note's onset group) / 4.0
    #   Col 7: melodic_interval -> np.clip((pitch - prev_pitch_in_voice) / 12.0, -2.0, 2.0)
    # ------------------------------------------------------------------
    pitch_norm = (pitches - 60.0) / 24.0
    log_duration = np.log1p(duration_beats)
    bar_pos = onset_beats % beats_per_bar
    is_downbeat = np.where((onset_beats % beats_per_bar) < 1e-3, 1.0, 0.0).astype(np.float32)
    beat_phase = bar_pos / beats_per_bar

    is_melody = np.zeros(n_notes, dtype=np.float32)
    is_bass = np.zeros(n_notes, dtype=np.float32)
    polyphony = np.zeros(n_notes, dtype=np.float32)

    # Hash map: rounded beat time -> list of note indices played together
    onset_groups: dict[float, list[int]] = defaultdict(list)
    for idx, onset in enumerate(onset_beats):
        onset_groups[round(float(onset), 3)].append(idx)

    for indices in onset_groups.values():
        max_p = max(pitches[i] for i in indices)
        min_p = min(pitches[i] for i in indices)
        group_size = len(indices) / 4.0
        for i in indices:
            if pitches[i] == max_p:
                is_melody[i] = 1.0
            if pitches[i] == min_p:
                is_bass[i] = 1.0
            polyphony[i] = group_size

    melodic_interval = np.zeros(n_notes, dtype=np.float32)

    # Hash map: voice number -> most recent MIDI pitch seen in that voice
    last_pitch_by_voice: dict[int, int] = {}
    for i in range(n_notes):
        v = int(voices[i])
        if v in last_pitch_by_voice:
            melodic_interval[i] = np.clip(
                (pitches[i] - last_pitch_by_voice[v]) / 12.0, -2.0, 2.0
            )
        last_pitch_by_voice[v] = int(pitches[i])

    # BLOCK 4: Stack Into X, Assert Contract, Return ScoreFeatures
    array1 = np.column_stack([
        pitch_norm,
        log_duration,
        is_downbeat,
        beat_phase,
        is_melody,
        is_bass,
        polyphony,
        melodic_interval,
    ]).astype(np.float32)

    assert array1.shape == (n_notes, len(FEATURE_NAMES))
    assert np.isfinite(array1).all(), "Feature matrix contains NaN or Inf!"
    return ScoreFeatures(
        note_ids=note_ids,
        onset_beats=onset_beats,
        duration_beats=duration_beats,
        pitches=pitches,
        voices=voices,
        X=array1,
    )
