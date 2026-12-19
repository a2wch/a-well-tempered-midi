"""Unit tests for Stage 3 velocity calibration/refiner hook and Stage 4 MIDI export."""

from __future__ import annotations

from itertools import pairwise
from pathlib import Path

import mido
import pretty_midi
import pytest

from wtc_midi.export_midi import MIN_NOTE_DURATION_SEC, export_matched_midi
from wtc_midi.postprocess import (
    apply_velocity_curve,
    calibrate_notes,
    compute_auto_headroom_scale,
)
from wtc_midi.types import (
    AlignedNote,
    CalibrationConfig,
    PedalEvent,
    VelocityCurveName,
    VelocityRefiner,
)

ALL_CURVES: tuple[VelocityCurveName, ...] = ("linear", "soft", "hard", "pianoteq", "noire")


def _make_note(
    *,
    score_id: str = "n1",
    pitch: int = 60,
    onset_sec: float = 0.0,
    offset_sec: float = 0.5,
    velocity: int = 64,
    beat_onset: float = 0.0,
    beat_duration: float = 0.5,
    rescued: bool = False,
    voice: int | None = None,
) -> AlignedNote:
    return AlignedNote(
        score_id=score_id,
        pitch=pitch,
        onset_sec=onset_sec,
        offset_sec=offset_sec,
        velocity=velocity,
        beat_onset=beat_onset,
        beat_duration=beat_duration,
        rescued=rescued,
        voice=voice,
    )


@pytest.mark.parametrize("curve", ALL_CURVES)
def test_velocity_curves_are_monotonic_and_bounded(curve: VelocityCurveName) -> None:
    assert apply_velocity_curve(0.0, curve) == pytest.approx(0.0)
    assert apply_velocity_curve(-15.0, curve) == pytest.approx(0.0)
    assert apply_velocity_curve(127.0, curve) == pytest.approx(127.0)
    assert apply_velocity_curve(160.0, curve) == pytest.approx(127.0)

    samples = [apply_velocity_curve(float(v), curve) for v in range(1, 128)]
    assert all(0.0 < val <= 127.0 for val in samples)
    assert all(left < right for left, right in pairwise(samples))


def test_velocity_curve_shapes_are_distinct_and_match_character() -> None:
    assert apply_velocity_curve(64.0, "linear") == pytest.approx(64.0)
    assert apply_velocity_curve(64.0, "soft") > 64.0
    assert apply_velocity_curve(64.0, "hard") < 64.0

    # Pianoteq S-curve deepens soft dynamics and boosts upper-mid dynamics.
    assert apply_velocity_curve(32.0, "pianoteq") < 32.0
    assert apply_velocity_curve(96.0, "pianoteq") > 96.0

    # All five curves produce distinct responses across representative velocities.
    profiles = {
        curve: tuple(round(apply_velocity_curve(float(v), curve), 4) for v in (24, 64, 100))
        for curve in ALL_CURVES
    }
    assert len(set(profiles.values())) == len(ALL_CURVES)


def test_apply_velocity_curve_validation() -> None:
    with pytest.raises(ValueError, match="Unsupported velocity curve"):
        apply_velocity_curve(64.0, "unknown")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="finite"):
        apply_velocity_curve(float("nan"), "linear")


def test_calibrate_notes_does_not_mutate_inputs_and_handles_empty() -> None:
    assert calibrate_notes([], CalibrationConfig()) == []

    notes = [_make_note(score_id="n1", velocity=45), _make_note(score_id="n2", velocity=85)]
    snapshot = [(n.score_id, n.velocity, n.onset_sec, n.offset_sec) for n in notes]

    result = calibrate_notes(
        notes,
        CalibrationConfig(vel_curve="soft", vel_scale=1.1, vel_bias=5.0, expressivity=1.2),
    )

    assert [(n.score_id, n.velocity, n.onset_sec, n.offset_sec) for n in notes] == snapshot
    assert len(result) == 2
    assert all(r is not orig for r, orig in zip(result, notes, strict=True))


def test_calibrate_notes_expressivity_scale_bias_and_clamping() -> None:
    notes = [
        _make_note(score_id="p", velocity=40),
        _make_note(score_id="m", velocity=64),
        _make_note(score_id="f", velocity=88),
    ]

    flat = calibrate_notes(notes, CalibrationConfig(expressivity=0.0, auto_normalize=False))
    assert [n.velocity for n in flat] == [64, 64, 64]

    compressed = calibrate_notes(notes, CalibrationConfig(expressivity=0.5, auto_normalize=False))
    assert [n.velocity for n in compressed] == [52, 64, 76]

    expanded = calibrate_notes(notes, CalibrationConfig(expressivity=1.5, auto_normalize=False))
    assert [n.velocity for n in expanded] == [28, 64, 100]

    # Dynamic midpoint preserves average dynamic level for soft passages too.
    soft_passage = [_make_note(score_id="p1", velocity=20), _make_note(score_id="p2", velocity=40)]
    soft_expanded = calibrate_notes(
        soft_passage,
        CalibrationConfig(expressivity=1.5, auto_normalize=False),
    )
    assert [n.velocity for n in soft_expanded] == [15, 45]

    scaled_and_biased = calibrate_notes(
        notes,
        CalibrationConfig(
            vel_curve="linear",
            vel_scale=1.25,
            vel_bias=-10.0,
            expressivity=1.0,
            auto_normalize=False,
        ),
    )
    assert [n.velocity for n in scaled_and_biased] == [40, 70, 100]

    clamped_low = calibrate_notes(
        notes,
        CalibrationConfig(vel_scale=0.1, vel_bias=-50.0, auto_normalize=False),
    )
    assert all(isinstance(n.velocity, int) and n.velocity == 1 for n in clamped_low)

    clamped_high = calibrate_notes(
        notes,
        CalibrationConfig(vel_scale=2.0, vel_bias=60.0, auto_normalize=False),
    )
    assert all(isinstance(n.velocity, int) and n.velocity == 127 for n in clamped_high)


def test_calibrate_notes_invokes_refiner_first_and_protects_inputs(tmp_path: Path) -> None:
    calls: list[tuple[list[int], Path | None]] = []

    class MockRefiner:
        def refine(
            self,
            notes: list[AlignedNote],
            audio_path: Path | None = None,
        ) -> list[AlignedNote]:
            calls.append(([n.velocity for n in notes], audio_path))
            # Mutate the handed list to confirm caller inputs are still isolated.
            notes[0].velocity = 1
            return [
                _make_note(
                    score_id=notes[0].score_id,
                    pitch=notes[0].pitch,
                    onset_sec=notes[0].onset_sec + 0.015,
                    offset_sec=notes[0].offset_sec,
                    velocity=50,
                ),
                _make_note(
                    score_id=notes[1].score_id,
                    pitch=notes[1].pitch,
                    onset_sec=notes[1].onset_sec,
                    offset_sec=notes[1].offset_sec,
                    velocity=100,
                ),
            ]

    refiner = MockRefiner()
    assert isinstance(refiner, VelocityRefiner)

    original_notes = [
        _make_note(score_id="a", pitch=60, onset_sec=0.25, offset_sec=0.75, velocity=62),
        _make_note(score_id="b", pitch=64, onset_sec=0.50, offset_sec=1.00, velocity=66),
    ]
    audio = tmp_path / "bwv846.wav"

    calibrated = calibrate_notes(
        original_notes,
        CalibrationConfig(
            vel_curve="linear",
            vel_scale=1.1,
            vel_bias=5.0,
            expressivity=1.0,
            auto_normalize=False,
        ),
        refiner=refiner,
        audio_path=audio,
    )

    assert calls == [([62, 66], audio)]
    # Original notes must stay untouched.
    assert [n.velocity for n in original_notes] == [62, 66]
    # Curve/scale/bias ran on the refiner's outputs (50 -> 60, 100 -> 115), and timing carried over.
    assert [n.velocity for n in calibrated] == [60, 115]
    assert calibrated[0].onset_sec == pytest.approx(0.265)


def test_export_matched_midi_type1_roundtrip_and_cc64_preservation(tmp_path: Path) -> None:
    notes = [
        _make_note(score_id="n2", pitch=64, onset_sec=0.482, offset_sec=0.910, velocity=78),
        _make_note(score_id="n1", pitch=60, onset_sec=0.125, offset_sec=0.640, velocity=52),
        _make_note(score_id="n3", pitch=67, onset_sec=0.950, offset_sec=1.520, velocity=110),
    ]
    pedal_events = [
        PedalEvent(time_sec=1.600, value=0, control=64),
        PedalEvent(time_sec=0.100, value=127, control=64),
        PedalEvent(time_sec=0.800, value=64, control=64),
    ]

    out_path = tmp_path / "nested" / "bwv846_matched.mid"
    result = export_matched_midi(
        notes=notes,
        pedal_events=pedal_events,
        out_path=out_path,
        mode="fixed",
        nominal_bpm=96.0,
    )

    assert out_path.exists()
    assert result.output_path == out_path
    assert result.note_count == 3
    assert result.pedal_event_count == 3
    assert result.mode == "fixed"
    assert result.nominal_bpm == pytest.approx(96.0)

    mid = mido.MidiFile(str(out_path))
    assert mid.type == 1
    assert len(mid.tracks) == 2

    reloaded = pretty_midi.PrettyMIDI(str(out_path))
    _, tempi = reloaded.get_tempo_changes()
    assert len(tempi) == 1
    assert tempi[0] == pytest.approx(96.0, abs=0.05)

    assert len(reloaded.instruments) == 1
    piano = reloaded.instruments[0]
    assert piano.program == 0
    assert not piano.is_drum

    loaded_notes = sorted(piano.notes, key=lambda n: (n.start, n.pitch))
    expected_notes = sorted(notes, key=lambda n: (n.onset_sec, n.pitch))
    assert len(loaded_notes) == 3

    tick_tol = 60.0 / (96.0 * reloaded.resolution)
    for got, exp in zip(loaded_notes, expected_notes, strict=True):
        assert got.pitch == exp.pitch
        assert got.velocity == exp.velocity
        assert got.start == pytest.approx(exp.onset_sec, abs=tick_tol)
        assert got.end == pytest.approx(exp.offset_sec, abs=tick_tol)

    loaded_cc = sorted(piano.control_changes, key=lambda cc: cc.time)
    expected_cc = sorted(pedal_events, key=lambda pe: pe.time_sec)
    assert len(loaded_cc) == 3
    for got_cc, exp_cc in zip(loaded_cc, expected_cc, strict=True):
        assert got_cc.number == 64
        assert got_cc.value == exp_cc.value
        assert got_cc.time == pytest.approx(exp_cc.time_sec, abs=tick_tol)


def test_export_matched_midi_guards_duration_bounds_and_tempo_mapped(tmp_path: Path) -> None:
    out_path = tmp_path / "guarded.mid"

    with pytest.raises(NotImplementedError, match="Milestone 4"):
        export_matched_midi([], [], out_path, mode="tempo_mapped")

    with pytest.raises(ValueError, match="Unsupported export mode"):
        export_matched_midi([], [], out_path, mode="invalid")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="nominal_bpm"):
        export_matched_midi([], [], out_path, mode="fixed", nominal_bpm=0.0)

    edge_notes = [
        _make_note(score_id="zero_dur", pitch=60, onset_sec=0.5, offset_sec=0.5, velocity=0),
        _make_note(score_id="neg_dur", pitch=62, onset_sec=1.0, offset_sec=0.8, velocity=200),
        _make_note(score_id="neg_onset", pitch=64, onset_sec=-0.2, offset_sec=0.3, velocity=70),
    ]
    result = export_matched_midi(edge_notes, [], out_path, mode="fixed", nominal_bpm=120.0)
    assert result.note_count == 3

    reloaded = pretty_midi.PrettyMIDI(str(out_path))
    loaded_notes = sorted(reloaded.instruments[0].notes, key=lambda n: (n.start, n.pitch))
    assert len(loaded_notes) == 3
    assert loaded_notes[0].pitch == 64
    assert loaded_notes[0].start == pytest.approx(0.0)
    assert loaded_notes[1].velocity == 1
    assert loaded_notes[2].velocity == 127
    for note in loaded_notes:
        assert note.end - note.start >= MIN_NOTE_DURATION_SEC - 1e-3
        assert note.end > note.start


def test_calibrate_and_export_roundtrip_and_config_validation(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unsupported velocity curve"):
        calibrate_notes([], CalibrationConfig(vel_curve="bad"))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="vel_scale"):
        calibrate_notes([], CalibrationConfig(vel_scale=float("inf")))

    raw_notes = [
        _make_note(score_id="b1", pitch=60, onset_sec=0.0, offset_sec=0.45, velocity=48),
        _make_note(score_id="b2", pitch=64, onset_sec=0.22, offset_sec=0.65, velocity=76),
    ]
    pedals = [PedalEvent(time_sec=0.0, value=127), PedalEvent(time_sec=0.70, value=0)]

    calibrated = calibrate_notes(
        raw_notes,
        CalibrationConfig(vel_curve="pianoteq", expressivity=1.2, vel_scale=1.05, vel_bias=2.0),
    )
    out_path = tmp_path / "calibrated_roundtrip.mid"
    export_matched_midi(calibrated, pedals, out_path, mode="fixed", nominal_bpm=120.0)

    reloaded = pretty_midi.PrettyMIDI(str(out_path))
    loaded_notes = sorted(reloaded.instruments[0].notes, key=lambda n: n.start)
    assert [n.velocity for n in loaded_notes] == [n.velocity for n in calibrated]
    assert [cc.value for cc in reloaded.instruments[0].control_changes] == [127, 0]


def test_auto_headroom_scale_formula_and_calibration() -> None:
    # Quiet performance (p95=70, peak=90): min(105/70=1.5, 118/90=1.3111) -> ceiling-bound 118/90
    quiet_vels = [40.0] * 19 + [90.0]
    scale = compute_auto_headroom_scale(quiet_vels, target_p95=105.0, headroom_ceiling=118.0)
    assert scale == pytest.approx(118.0 / 90.0)

    # Moderately soft performance (p95=87.5, peak=95): p95-bound 105/p95 < 118/95
    mod_vels = [float(40 + i * 2.5) for i in range(20)] + [95.0]
    mod_scale = compute_auto_headroom_scale(mod_vels, target_p95=105.0, headroom_ceiling=118.0)
    assert 1.0 < mod_scale <= 118.0 / 95.0

    # Already loud performance (p95>=114, peak=125) is never attenuated below 1.0x.
    loud_vels = [90.0] * 18 + [114.0, 125.0]
    assert compute_auto_headroom_scale(loud_vels) == pytest.approx(1.0)
    assert compute_auto_headroom_scale([]) == pytest.approx(1.0)

    with pytest.raises(ValueError, match="cannot exceed"):
        compute_auto_headroom_scale([50.0, 80.0], target_p95=120.0, headroom_ceiling=110.0)

    default_cfg = CalibrationConfig()
    assert default_cfg.auto_normalize is True
    assert default_cfg.target_p95 == pytest.approx(112.0)
    assert default_cfg.headroom_ceiling == pytest.approx(124.0)

    notes = [
        _make_note(score_id=f"n{i}", velocity=40) for i in range(19)
    ] + [_make_note(score_id="peak", velocity=90)]
    calibrated = calibrate_notes(notes, default_cfg)
    assert max(n.velocity for n in calibrated) == 124
    assert calibrated[0].velocity == int(round(40 * (124.0 / 90.0)))

