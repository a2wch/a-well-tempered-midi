"""Stage 4 DAW-ready Type-1 MIDI export."""

from __future__ import annotations

import math
from pathlib import Path

import pretty_midi

from .types import AlignedNote, ExportMode, ExportResult, PedalEvent

MIN_NOTE_DURATION_SEC = 0.005
_MIN_MIDI_PITCH = 0
_MAX_MIDI_PITCH = 127
_MIN_MIDI_VELOCITY = 1
_MAX_MIDI_VELOCITY = 127
_MIN_CC_VALUE = 0
_MAX_CC_VALUE = 127


def export_matched_midi(
    notes: list[AlignedNote],
    pedal_events: list[PedalEvent],
    out_path: Path,
    mode: ExportMode = "fixed",
    nominal_bpm: float = 120.0,
) -> ExportResult:
    """Compile aligned notes and CC64 pedal events into a DAW-ready Type-1 MIDI file.

    In ``"fixed"`` mode, writes a Type-1 ``.mid`` via
    ``pretty_midi.PrettyMIDI(initial_tempo=nominal_bpm)`` preserving exact human
    onset/offset timestamps (guarded for positive tick duration), Urtext pitches,
    clamped velocities (1–127), and CC64 sustain pedal ControlChange events.
    """
    if mode == "tempo_mapped":
        raise NotImplementedError("Tempo-mapped export is scheduled for Milestone 4.")
    if mode != "fixed":
        raise ValueError(f"Unsupported export mode: {mode!r}.")
    if not math.isfinite(nominal_bpm) or nominal_bpm <= 0.0:
        raise ValueError(f"nominal_bpm must be positive and finite, got {nominal_bpm!r}.")

    resolved_out_path = Path(out_path)
    resolved_out_path.parent.mkdir(parents=True, exist_ok=True)

    bpm = float(nominal_bpm)
    midi = pretty_midi.PrettyMIDI(initial_tempo=bpm)
    piano = pretty_midi.Instrument(program=0, is_drum=False, name="Piano")

    # Ensure at least one MIDI tick of separation so pretty_midi roundtrip never drops short notes.
    tick_sec = 60.0 / (bpm * midi.resolution)
    min_duration_sec = max(MIN_NOTE_DURATION_SEC, 1.5 * tick_sec)

    for note in notes:
        start_sec = max(0.0, float(note.onset_sec))
        end_sec = max(float(note.offset_sec), start_sec + min_duration_sec)
        if midi.time_to_tick(end_sec) <= midi.time_to_tick(start_sec):
            end_sec = start_sec + 2.0 * tick_sec

        pitch = max(_MIN_MIDI_PITCH, min(_MAX_MIDI_PITCH, int(note.pitch)))
        velocity = max(_MIN_MIDI_VELOCITY, min(_MAX_MIDI_VELOCITY, int(note.velocity)))

        piano.notes.append(
            pretty_midi.Note(
                velocity=velocity,
                pitch=pitch,
                start=start_sec,
                end=end_sec,
            )
        )

    piano.notes.sort(key=lambda n: (n.start, n.pitch, n.end))

    for pedal in pedal_events:
        time_sec = max(0.0, float(pedal.time_sec))
        control = max(_MIN_CC_VALUE, min(_MAX_CC_VALUE, int(pedal.control)))
        value = max(_MIN_CC_VALUE, min(_MAX_CC_VALUE, int(pedal.value)))
        piano.control_changes.append(
            pretty_midi.ControlChange(
                number=control,
                value=value,
                time=time_sec,
            )
        )

    piano.control_changes.sort(key=lambda cc: (cc.time, cc.number, cc.value))
    midi.instruments.append(piano)
    midi.write(str(resolved_out_path))

    return ExportResult(
        output_path=resolved_out_path,
        note_count=len(piano.notes),
        pedal_event_count=len(piano.control_changes),
        mode=mode,
        nominal_bpm=bpm,
    )
