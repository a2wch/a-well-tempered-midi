"""End-to-end smoke verification for Stages 2-4, pipeline orchestration, and CLI."""

from __future__ import annotations

import math
import random
from collections import Counter
from pathlib import Path

import partitura as pt
import pretty_midi
import pytest

from wtc_midi import pipeline
from wtc_midi.cli import build_parser, main
from wtc_midi.pipeline import (
    format_report,
    resolve_score_path,
    run_alignment_export_stages,
    run_pipeline,
)
from wtc_midi.types import CalibrationConfig, PipelineConfig, TranscriptionResult

SCORE_PATH = (
    Path(__file__).resolve().parents[1] / "data" / "scores" / "bwv846_prelude.musicxml"
)


def _synthesize_perturbed_bwv846_midi(
    score_path: Path,
    out_midi_path: Path,
) -> tuple[list[int], set[int], list[tuple[float, int]]]:
    """Synthesize a humanized draft MIDI from BWV 846 MusicXML with controlled perturbations.

    Returns:
        score_pitches: Canonical ordered pitches from the MusicXML note array.
        ghost_pitches: Distinct high overtone pitches injected as 3 ghost notes.
        expected_cc64: List of (time_sec, value) sustain pedal events written to the draft MIDI.
    """
    rng = random.Random(846)
    score = pt.load_musicxml(str(score_path))
    note_array = score.note_array()
    total_notes = len(note_array)

    # Drop 3 interior arpeggio notes spread across different sections of the Prelude.
    dropped_indices = {42, 260, 442}
    assert all(0 < idx < total_notes - 5 for idx in dropped_indices)

    base_sec_per_beat = 0.78  # ~76.9 BPM

    def beat_to_sec(beat: float) -> float:
        # Smooth, strictly monotonic rubato contour (~4% phrase breathing).
        return beat * base_sec_per_beat + 0.15 * math.sin(beat / 16.0) + 0.25

    midi = pretty_midi.PrettyMIDI(initial_tempo=120.0)
    piano = pretty_midi.Instrument(program=0, name="Draft Piano")

    score_pitches: list[int] = []
    last_note_by_pitch: dict[int, pretty_midi.Note] = {}
    for idx, row in enumerate(note_array):
        pitch = int(row["pitch"])
        score_pitches.append(pitch)
        if idx in dropped_indices:
            continue

        onset_beat = float(row["onset_beat"])
        duration_beat = float(row["duration_beat"])
        onset_sec = beat_to_sec(onset_beat) + rng.uniform(-0.010, 0.010)
        offset_sec = beat_to_sec(onset_beat + duration_beat) + rng.uniform(-0.012, 0.012)
        onset_sec = max(0.01, onset_sec)
        offset_sec = max(onset_sec + 0.06, offset_sec)

        # Avoid overlapping same-pitch notes; piano keys require release before re-strike.
        prev_same_pitch = last_note_by_pitch.get(pitch)
        if prev_same_pitch is not None and prev_same_pitch.end >= onset_sec - 0.008:
            prev_same_pitch.end = max(prev_same_pitch.start + 0.04, onset_sec - 0.008)

        phrase_swell = 18.0 * math.sin(2.0 * math.pi * onset_beat / 32.0)
        register_tilt = 0.2 * (pitch - 60)
        velocity = int(round(68.0 + phrase_swell + register_tilt + rng.randint(-4, 4)))
        velocity = max(25, min(115, velocity))

        note = pretty_midi.Note(
            velocity=velocity,
            pitch=pitch,
            start=onset_sec,
            end=offset_sec,
        )
        piano.notes.append(note)
        last_note_by_pitch[pitch] = note

    # Inject 3 high overtone ghost notes (well above max score pitch 81, spread across bars).
    ghost_specs = [
        (16.35, 91, 28),   # bar 5 G6 overtone
        (64.60, 95, 31),   # bar 17 B6 overtone
        (112.40, 98, 29),  # bar 29 D7 overtone
    ]
    ghost_pitches = {pitch for _, pitch, _ in ghost_specs}
    assert ghost_pitches.isdisjoint(set(score_pitches))

    for beat, ghost_pitch, ghost_vel in ghost_specs:
        start_sec = beat_to_sec(beat)
        piano.notes.append(
            pretty_midi.Note(
                velocity=ghost_vel,
                pitch=ghost_pitch,
                start=start_sec,
                end=start_sec + 0.09,
            )
        )

    # Inject clean measure-by-measure CC64 sustain pedal down/up pairs.
    expected_cc64: list[tuple[float, int]] = []
    for bar_idx in range(34):
        bar_start_beat = bar_idx * 4.0
        down_time = beat_to_sec(bar_start_beat) + 0.03
        up_time = beat_to_sec(bar_start_beat + 4.0) - 0.04
        expected_cc64.append((down_time, 127))
        expected_cc64.append((up_time, 0))
    # Final measure sustain and release.
    expected_cc64.append((beat_to_sec(136.0) + 0.03, 127))
    expected_cc64.append((beat_to_sec(140.0) - 0.04, 0))

    for cc_time, cc_value in expected_cc64:
        piano.control_changes.append(
            pretty_midi.ControlChange(number=64, value=cc_value, time=cc_time)
        )

    midi.instruments.append(piano)
    out_midi_path.parent.mkdir(parents=True, exist_ok=True)
    midi.write(str(out_midi_path))
    return score_pitches, ghost_pitches, expected_cc64


def test_resolve_score_path_defaults_and_errors(tmp_path: Path) -> None:
    resolved = resolve_score_path("846-prelude")
    assert resolved.is_file()
    assert resolved.name == "bwv846_prelude.musicxml"

    assert resolve_score_path("BWV846") == resolved

    with pytest.raises(ValueError, match="Unsupported BWV"):
        resolve_score_path("999-unknown")

    missing = tmp_path / "missing.musicxml"
    with pytest.raises(FileNotFoundError):
        resolve_score_path("846-prelude", score_path=missing)


def test_e2e_stages_2_to_4_smoke_bwv846(tmp_path: Path) -> None:
    draft_midi_path = tmp_path / "draft_bwv846.mid"
    out_midi_path = tmp_path / "out" / "bwv846_matched.mid"

    score_pitches, ghost_pitches, expected_cc64 = _synthesize_perturbed_bwv846_midi(
        SCORE_PATH, draft_midi_path
    )

    report = run_alignment_export_stages(
        draft_midi_path=draft_midi_path,
        out_path=out_midi_path,
        score_path=SCORE_PATH,
        mode="fixed",
        calibration=CalibrationConfig(vel_curve="pianoteq", vel_scale=1.0, vel_bias=0.0),
    )

    assert report.output_path == out_midi_path
    assert out_midi_path.is_file()
    assert report.score_notes == len(score_pitches)
    assert report.rescued_deletions == 3
    assert report.stripped_ghosts == 3
    assert report.matched_notes == len(score_pitches) - 3
    assert 1 <= report.vel_min <= report.vel_mean <= report.vel_max <= 127

    summary = format_report(report)
    assert "wtc-match Summary" in summary
    assert "Rescued deletions: 3" in summary
    assert "Stripped ghosts:   3" in summary

    reloaded = pretty_midi.PrettyMIDI(str(out_midi_path))
    reloaded_notes = [
        note
        for inst in reloaded.instruments
        if not inst.is_drum
        for note in inst.notes
    ]
    reloaded_pitches = [note.pitch for note in reloaded_notes]

    # 100% of score notes present with exact pitches; all 3 ghosts stripped; 3 deletions rescued.
    assert len(reloaded_notes) == len(score_pitches)
    assert Counter(reloaded_pitches) == Counter(score_pitches)
    assert ghost_pitches.isdisjoint(set(reloaded_pitches))

    for note in reloaded_notes:
        assert 1 <= note.velocity <= 127
        assert note.end > note.start

    # Verify CC64 sustain pedal events preserved.
    reloaded_cc64 = sorted(
        (
            cc
            for inst in reloaded.instruments
            if not inst.is_drum
            for cc in inst.control_changes
            if cc.number == 64
        ),
        key=lambda cc: cc.time,
    )
    assert len(reloaded_cc64) == len(expected_cc64)
    for actual_cc, (exp_time, exp_val) in zip(reloaded_cc64, expected_cc64, strict=True):
        assert actual_cc.value == exp_val
        assert abs(actual_cc.time - exp_time) < 0.02


def test_run_pipeline_and_cli_with_mocked_transcriber(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    audio_path = tmp_path / "dummy.wav"
    audio_path.write_bytes(b"RIFF0000WAVE")
    draft_midi_path = tmp_path / "cached_draft.mid"
    out_midi_path = tmp_path / "cli_out.mid"

    score_pitches, _, _ = _synthesize_perturbed_bwv846_midi(SCORE_PATH, draft_midi_path)

    def fake_transcribe(
        audio_path: Path,
        cache_dir: Path | None = None,
        device: str = "cpu",
        force: bool = False,
    ) -> TranscriptionResult:
        assert device == "cpu"
        return TranscriptionResult(
            audio_path=audio_path,
            draft_midi_path=draft_midi_path,
            cached=True,
            device=device,
        )

    monkeypatch.setattr(pipeline, "transcribe_audio", fake_transcribe)

    config = PipelineConfig(audio_path=audio_path, out_path=out_midi_path)
    direct_report = run_pipeline(config)
    assert direct_report.cached_transcription is True
    assert direct_report.score_notes == len(score_pitches)
    assert out_midi_path.is_file()

    cli_out = tmp_path / "cli_main_out.mid"
    exit_code = main(
        [
            "--audio",
            str(audio_path),
            "--bwv",
            "846-prelude",
            "--out",
            str(cli_out),
            "--mode",
            "fixed",
            "--vel-curve",
            "linear",
            "--vel-scale",
            "1.0",
            "--vel-bias",
            "0",
            "--expressivity",
            "1.0",
            "--device",
            "cpu",
        ]
    )
    assert exit_code == 0
    captured = capsys.readouterr()
    assert "=== wtc-match Summary ===" in captured.out
    assert cli_out.is_file()


def test_cli_parser_defaults() -> None:
    parser = build_parser()
    args = parser.parse_args(["--audio", "sample.wav"])
    assert args.bwv == "846-prelude"
    assert args.device == "cpu"
    assert args.mode == "fixed"
    assert args.vel_curve == "linear"
    assert args.vel_scale == 1.0
    assert args.vel_bias == 0.0
    assert args.expressivity == 1.0
    assert args.force is False
    assert args.score is None
