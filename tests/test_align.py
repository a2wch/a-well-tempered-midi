"""Unit tests for Stage 2 score-to-performance alignment and diagnostics."""

from __future__ import annotations

import logging
import math
import random
from collections import Counter
from pathlib import Path

import mido
import numpy as np
import partitura as pt
import pretty_midi
import pytest

from wtc_midi.align import (
    _enforce_monotonic_pava,
    align_performance_to_score,
    detect_schwencke_cluster,
    extract_pedal_events,
)

SCORE_PATH = (
    Path(__file__).resolve().parents[1] / "data" / "scores" / "bwv846_prelude.musicxml"
)


def _load_canonical_score_notes() -> np.ndarray:
    """Load BWV 846 Urtext note array with guaranteed unique IDs."""
    score = pt.load_musicxml(str(SCORE_PATH))
    pt.score.assign_note_ids(score.parts, keep=True)
    return score.note_array(include_grace_notes=True)


def _synthesize_bwv846_midi(
    out_midi_path: Path,
    *,
    base_sec_per_beat: float = 0.72,
    deleted_indices: set[int] | None = None,
    ghost_notes: list[tuple[float, int, int]] | None = None,
    schwencke_bar_pitches: list[int] | None = None,
    pedal_pairs: list[tuple[float, float]] | None = None,
    velocity_fn=None,
    jitter_seed: int = 846,
) -> tuple[np.ndarray, list[int]]:
    """Synthesize a deterministic synthetic MIDI performance from BWV 846 MusicXML.

    Returns the score note array and the list of expected Urtext pitches.
    """
    score_notes = _load_canonical_score_notes()
    deleted = deleted_indices or set()
    rng = random.Random(jitter_seed)

    def default_vel(idx: int, beat: float, pitch: int) -> int:
        swell = 18.0 * math.sin(2.0 * math.pi * beat / 32.0)
        return max(25, min(115, int(round(68.0 + swell + 0.15 * (pitch - 60)))))

    vel_callable = velocity_fn or default_vel

    schwencke_shift_beats = 4.0 if schwencke_bar_pitches else 0.0

    def beat_to_sec(beat: float, *, apply_schwencke_shift: bool = True) -> float:
        effective_beat = beat
        if apply_schwencke_shift and beat >= 88.0:
            effective_beat += schwencke_shift_beats
        # Smooth, strictly monotonic rubato curve.
        return 0.10 + effective_beat * base_sec_per_beat + 0.12 * math.sin(effective_beat / 18.0)

    midi = pretty_midi.PrettyMIDI(initial_tempo=120.0)
    piano = pretty_midi.Instrument(program=0, name="Synthetic Piano")

    expected_pitches: list[int] = []
    synthesized_notes: list[pretty_midi.Note] = []
    for idx, row in enumerate(score_notes):
        pitch = int(row["pitch"])
        expected_pitches.append(pitch)
        if idx in deleted:
            continue

        onset_beat = float(row["onset_beat"])
        duration_beat = float(row["duration_beat"])
        jitter_on = rng.uniform(-0.008, 0.008)
        jitter_off = rng.uniform(-0.010, 0.010)
        onset_sec = max(0.005, beat_to_sec(onset_beat) + jitter_on)
        offset_sec = max(
            onset_sec + 0.05,
            beat_to_sec(onset_beat + duration_beat) + jitter_off,
        )
        velocity = max(1, min(127, int(vel_callable(idx, onset_beat, pitch))))

        synthesized_notes.append(
            pretty_midi.Note(
                velocity=velocity,
                pitch=pitch,
                start=onset_sec,
                end=offset_sec,
            )
        )

    if schwencke_bar_pitches:
        step = 4.0 / float(len(schwencke_bar_pitches))
        for k, schw_pitch in enumerate(schwencke_bar_pitches):
            b_start = 88.0 + k * step
            b_end = b_start + step
            t_start = beat_to_sec(b_start, apply_schwencke_shift=False)
            t_end = max(t_start + 0.08, beat_to_sec(b_end, apply_schwencke_shift=False))
            synthesized_notes.append(
                pretty_midi.Note(
                    velocity=66,
                    pitch=int(schw_pitch),
                    start=t_start,
                    end=t_end,
                )
            )

    for beat, ghost_pitch, ghost_vel in ghost_notes or []:
        t_start = beat_to_sec(beat)
        synthesized_notes.append(
            pretty_midi.Note(
                velocity=int(ghost_vel),
                pitch=int(ghost_pitch),
                start=t_start,
                end=t_start + 0.09,
            )
        )

    # Ensure repeated same-pitch notes release before the next strike so MIDI readers
    # never pair an earlier note-off against a later note-on of the same pitch.
    last_by_pitch: dict[int, pretty_midi.Note] = {}
    for note in sorted(synthesized_notes, key=lambda item: item.start):
        prev = last_by_pitch.get(note.pitch)
        if prev is not None and prev.end >= note.start - 0.015:
            prev.end = max(prev.start + 0.03, note.start - 0.015)
        last_by_pitch[note.pitch] = note
    piano.notes.extend(synthesized_notes)

    for down_sec, up_sec in pedal_pairs or []:
        piano.control_changes.append(pretty_midi.ControlChange(number=64, value=127, time=down_sec))
        piano.control_changes.append(pretty_midi.ControlChange(number=64, value=0, time=up_sec))

    midi.instruments.append(piano)
    out_midi_path.parent.mkdir(parents=True, exist_ok=True)
    midi.write(str(out_midi_path))
    return score_notes, expected_pitches


def test_extract_pedal_events_filters_and_preserves_tie_order(tmp_path: Path) -> None:
    midi_path = tmp_path / "pedals.mid"
    midi = pretty_midi.PrettyMIDI(initial_tempo=120.0)

    track_a = pretty_midi.Instrument(program=0, name="RH")
    track_a.notes.append(pretty_midi.Note(velocity=64, pitch=60, start=0.0, end=3.0))
    # Simultaneous release then re-press at t=1.50 must preserve stream order (0 before 127).
    track_a.control_changes.extend(
        [
            pretty_midi.ControlChange(number=64, value=0, time=1.50),
            pretty_midi.ControlChange(number=64, value=127, time=1.50),
            pretty_midi.ControlChange(number=1, value=90, time=0.50),
            pretty_midi.ControlChange(number=67, value=100, time=0.80),
        ]
    )

    track_b = pretty_midi.Instrument(program=0, name="LH")
    track_b.notes.append(pretty_midi.Note(velocity=64, pitch=48, start=0.0, end=3.0))
    track_b.control_changes.extend(
        [
            pretty_midi.ControlChange(number=64, value=127, time=0.10),
            pretty_midi.ControlChange(number=64, value=0, time=2.80),
        ]
    )

    midi.instruments.extend([track_a, track_b])
    midi.write(str(midi_path))

    cc64 = extract_pedal_events(midi_path)
    assert [(round(e.time_sec, 3), e.value, e.control) for e in cc64] == [
        (0.10, 127, 64),
        (1.50, 0, 64),
        (1.50, 127, 64),
        (2.80, 0, 64),
    ]

    cc67 = extract_pedal_events(midi_path, control=67)
    assert len(cc67) == 1
    assert cc67[0].control == 67
    assert cc67[0].value == 100
    assert cc67[0].time_sec == pytest.approx(0.80, abs=0.01)

    with pytest.raises(FileNotFoundError):
        extract_pedal_events(tmp_path / "does_not_exist.mid")


def test_detect_schwencke_cluster_positive_and_negative_cases() -> None:
    # Clustered >=4 insertions in mm. 22-23 (~62% of 100s) plus scattered noise elsewhere.
    insertions = [8.5, 61.2, 61.6, 62.0, 62.4, 62.8, 91.0]
    warning, cluster = detect_schwencke_cluster(insertions, total_duration_sec=100.0)
    assert warning is not None
    assert "Schwencke" in warning
    assert "mm. 22-23" in warning
    assert cluster == [61.2, 61.6, 62.0, 62.4, 62.8]

    # Fewer than 4 insertions in window -> no warning.
    assert detect_schwencke_cluster([61.5, 62.0, 62.5], total_duration_sec=100.0) == (None, [])

    # Cluster located outside mm. 22-23 window (~20% or ~86%) -> no warning.
    assert detect_schwencke_cluster([19.0, 19.2, 19.4, 19.6, 19.8], total_duration_sec=100.0) == (
        None,
        [],
    )
    assert detect_schwencke_cluster([85.0, 85.2, 85.4, 85.6], total_duration_sec=100.0) == (
        None,
        [],
    )

    # 4 insertions inside 55%-78% region, but too sparse (> 8s apart) to be a bar cluster.
    assert detect_schwencke_cluster([56.0, 65.0, 73.5, 77.5], total_duration_sec=100.0) == (
        None,
        [],
    )

    # Zero/negative duration -> no warning.
    assert detect_schwencke_cluster([61.0, 61.2, 61.4, 61.6], total_duration_sec=0.0) == (
        None,
        [],
    )


def test_align_bwv846_clean_rubato_and_urtext_pitch_locking(tmp_path: Path) -> None:
    draft_midi_path = tmp_path / "bwv846_clean.mid"
    pedals = [(0.12 + i * 2.8, 2.75 + i * 2.8) for i in range(10)]
    score_notes, expected_pitches = _synthesize_bwv846_midi(
        draft_midi_path,
        pedal_pairs=pedals,
    )

    result = align_performance_to_score(SCORE_PATH, draft_midi_path)

    assert result.total_score_notes == len(score_notes) == 549
    assert result.matched_count == 549
    assert result.rescued_count == 0
    assert result.stripped_insertion_count == 0
    assert result.insertion_times_sec == []
    assert result.match_rate == pytest.approx(1.0)
    assert result.schwencke_warning is None
    assert len(result.notes) == 549
    assert all(not note.rescued for note in result.notes)

    assert Counter(note.pitch for note in result.notes) == Counter(expected_pitches)
    assert all(note.voice in {1, 2, 5, 6} for note in result.notes)
    assert all(note.offset_sec > note.onset_sec for note in result.notes)
    assert all(1 <= note.velocity <= 127 for note in result.notes)

    sort_keys = [(note.onset_sec, note.pitch) for note in result.notes]
    assert sort_keys == sorted(sort_keys)

    assert len(result.pedal_events) == 20
    assert [p.value for p in result.pedal_events[:2]] == [127, 0]


def test_align_bwv846_strips_ghosts_and_rescues_deletions(tmp_path: Path) -> None:
    draft_midi_path = tmp_path / "bwv846_ghosts_deletions.mid"

    # Delete start (0), soft interior (beat ~15 -> idx 60), loud interior (beat ~75 -> idx 300),
    # and an end-chord note (idx 545 at beat 136.0).
    deleted_indices = {0, 60, 300, 545}

    def piecewise_dynamic_vel(idx: int, beat: float, pitch: int) -> int:
        # Soft passage around beat 12..20 (vel ~42), loud passage around beat 70..80 (vel ~104).
        if 12.0 <= beat <= 20.0:
            return 42
        if 70.0 <= beat <= 80.0:
            return 104
        return 72

    # Inject 3 scattered high-register overtone ghosts (not clustered in mm. 22-23).
    ghost_specs = [
        (12.2, 93, 27),
        (52.7, 96, 31),
        (118.4, 99, 25),
    ]
    ghost_pitches = {pitch for _, pitch, _ in ghost_specs}

    score_notes, expected_pitches = _synthesize_bwv846_midi(
        draft_midi_path,
        deleted_indices=deleted_indices,
        ghost_notes=ghost_specs,
        velocity_fn=piecewise_dynamic_vel,
    )
    pt.score.assign_note_ids(pt.load_musicxml(str(SCORE_PATH)).parts, keep=True)
    deleted_score_ids = {str(score_notes[idx]["id"]) for idx in deleted_indices}

    result = align_performance_to_score(SCORE_PATH, draft_midi_path)

    assert result.total_score_notes == 549
    assert len(result.notes) == 549
    assert result.rescued_count == len(deleted_indices)
    assert result.matched_count == 549 - len(deleted_indices)
    assert result.match_rate == pytest.approx((549 - len(deleted_indices)) / 549.0)
    assert result.stripped_insertion_count == 3
    assert len(result.insertion_times_sec) == 3
    assert result.schwencke_warning is None

    # Urtext pitch locking & ghost removal.
    assert Counter(note.pitch for note in result.notes) == Counter(expected_pitches)
    assert ghost_pitches.isdisjoint({note.pitch for note in result.notes})

    notes_by_id = {note.score_id: note for note in result.notes}
    rescued_notes = [note for note in result.notes if note.rescued]
    assert {note.score_id for note in rescued_notes} == deleted_score_ids

    # Monotonic beat-to-time verification for rescued start, interior, and final-chord notes.
    note_0 = notes_by_id[str(score_notes[0]["id"])]
    note_1 = notes_by_id[str(score_notes[1]["id"])]
    assert 0.0 <= note_0.onset_sec < note_1.onset_sec

    note_59 = notes_by_id[str(score_notes[59]["id"])]
    note_60 = notes_by_id[str(score_notes[60]["id"])]
    note_61 = notes_by_id[str(score_notes[61]["id"])]
    assert note_59.onset_sec < note_60.onset_sec < note_61.onset_sec

    note_544 = notes_by_id[str(score_notes[544]["id"])]  # beat 136.0
    note_545 = notes_by_id[str(score_notes[545]["id"])]  # beat 136.0 (rescued)
    assert abs(note_545.onset_sec - note_544.onset_sec) < 0.05

    # Local neighbor velocity interpolation verification (soft ~42 vs loud ~104).
    note_300 = notes_by_id[str(score_notes[300]["id"])]
    assert 36 <= note_60.velocity <= 48
    assert 98 <= note_300.velocity <= 110
    assert all(
        1 <= note.velocity <= 127 and note.offset_sec > note.onset_sec for note in rescued_notes
    )

    sort_keys = [(note.onset_sec, note.pitch) for note in result.notes]
    assert sort_keys == sorted(sort_keys)


def test_align_bwv846_detects_schwencke_bar_cluster(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    draft_midi_path = tmp_path / "bwv846_schwencke.mid"
    # Authentic-style 16-note extra Schwencke bar between mm. 22 and 23 (diminished harmony).
    schwencke_bar = [42, 48, 54, 60, 64, 54, 60, 64] * 2

    _, expected_pitches = _synthesize_bwv846_midi(
        draft_midi_path,
        schwencke_bar_pitches=schwencke_bar,
    )

    with caplog.at_level(logging.WARNING, logger="wtc_midi.align"):
        result = align_performance_to_score(SCORE_PATH, draft_midi_path)

    assert result.total_score_notes == 549
    assert len(result.notes) == 549
    assert Counter(note.pitch for note in result.notes) == Counter(expected_pitches)
    assert result.match_rate >= 0.95
    assert result.stripped_insertion_count >= 4
    assert result.schwencke_warning is not None
    assert "Schwencke" in result.schwencke_warning
    assert "mm. 22-23" in result.schwencke_warning
    assert "Schwencke" in caplog.text


def test_align_empty_and_zero_match_midi_rescue_and_velocity_clamping(
    tmp_path: Path,
) -> None:
    empty_midi_path = tmp_path / "empty_perf.mid"
    mid = mido.MidiFile(ticks_per_beat=480)
    track = mido.MidiTrack()
    track.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(120.0), time=0))
    mid.tracks.append(track)
    mid.save(str(empty_midi_path))

    result = align_performance_to_score(SCORE_PATH, empty_midi_path, default_velocity=77)
    assert result.total_score_notes == 549
    assert result.matched_count == 0
    assert result.rescued_count == 549
    assert result.match_rate == 0.0
    assert result.stripped_insertion_count == 0
    assert result.schwencke_warning is None
    assert result.pedal_events == []
    assert len(result.notes) == 549
    assert all(note.rescued and note.velocity == 77 for note in result.notes)
    assert all(note.offset_sec > note.onset_sec for note in result.notes)

    clamped_high = align_performance_to_score(SCORE_PATH, empty_midi_path, default_velocity=200)
    assert all(note.velocity == 127 for note in clamped_high.notes)

    clamped_low = align_performance_to_score(SCORE_PATH, empty_midi_path, default_velocity=0)
    assert all(note.velocity == 1 for note in clamped_low.notes)

    # Zero-match non-empty MIDI (single out-of-range pitch + CC64 pedal) rescues all score notes.
    zero_match_path = tmp_path / "zero_match.mid"
    midi = pretty_midi.PrettyMIDI(initial_tempo=120.0)
    piano = pretty_midi.Instrument(program=0)
    piano.notes.append(pretty_midi.Note(velocity=50, pitch=21, start=1.0, end=1.5))
    piano.control_changes.append(pretty_midi.ControlChange(number=64, value=127, time=0.25))
    midi.instruments.append(piano)
    midi.write(str(zero_match_path))

    zero_match_res = align_performance_to_score(SCORE_PATH, zero_match_path, default_velocity=68)
    assert zero_match_res.matched_count == 0
    assert zero_match_res.rescued_count == 549
    assert zero_match_res.stripped_insertion_count == 1
    assert len(zero_match_res.pedal_events) == 1
    assert all(note.rescued and note.velocity == 68 for note in zero_match_res.notes)


def test_align_locks_matched_pitch_to_urtext_score(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    midi_path = tmp_path / "wrong_pitch.mid"
    midi = pretty_midi.PrettyMIDI(initial_tempo=120.0)
    piano = pretty_midi.Instrument(program=0)
    # Performance note has pitch 99 (not in BWV 846) and velocity 88.
    piano.notes.append(pretty_midi.Note(velocity=88, pitch=99, start=0.2, end=0.9))
    midi.instruments.append(piano)
    midi.write(str(midi_path))

    class _WrongPitchMatcher:
        def __call__(self, score_na: np.ndarray, perf_na: np.ndarray) -> list[dict[str, str]]:
            out: list[dict[str, str]] = [
                {
                    "label": "match",
                    "score_id": str(score_na[0]["id"]),
                    "performance_id": str(perf_na[0]["id"]),
                }
            ]
            for row in score_na[1:]:
                out.append({"label": "deletion", "score_id": str(row["id"])})
            return out

    monkeypatch.setattr("wtc_midi.align.parangonar.DualDTWNoteMatcher", _WrongPitchMatcher)

    result = align_performance_to_score(SCORE_PATH, midi_path)
    first_note = next(note for note in result.notes if not note.rescued)
    assert first_note.pitch == 60  # Locked to Urtext C4, NOT performance pitch 99.
    assert first_note.velocity == 88
    assert first_note.onset_sec == pytest.approx(0.2, abs=0.01)


def test_pava_monotonic_projection_and_missing_inputs(tmp_path: Path) -> None:
    assert np.allclose(
        _enforce_monotonic_pava(np.array([1.0, 3.0, 2.0, 4.0])),
        np.array([1.0, 2.5, 2.5, 4.0]),
    )
    assert np.allclose(
        _enforce_monotonic_pava(np.array([0.5, 1.0, 1.5])),
        np.array([0.5, 1.0, 1.5]),
    )

    valid_midi = tmp_path / "tiny.mid"
    pretty_midi.PrettyMIDI().write(str(valid_midi))

    with pytest.raises(FileNotFoundError):
        align_performance_to_score(tmp_path / "missing.musicxml", valid_midi)

    with pytest.raises(FileNotFoundError):
        align_performance_to_score(SCORE_PATH, tmp_path / "missing.mid")
