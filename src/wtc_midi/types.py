"""Shared typed contracts and dataclasses across the 4-stage pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Protocol, runtime_checkable

VelocityCurveName = Literal["linear", "soft", "hard", "pianoteq", "noire"]
ExportMode = Literal["fixed", "tempo_mapped"]


@dataclass(slots=True)
class TranscriptionResult:
    """Output from Stage 1 baseline AMT transcription."""

    audio_path: Path
    draft_midi_path: Path
    cached: bool
    device: str


@dataclass(slots=True)
class AlignedNote:
    """Single score-locked note event with expressive performance attributes."""

    score_id: str
    pitch: int
    onset_sec: float
    offset_sec: float
    velocity: int
    beat_onset: float
    beat_duration: float
    rescued: bool = False
    voice: int | None = None


@dataclass(slots=True)
class PedalEvent:
    """MIDI control change event (typically CC64 sustain pedal)."""

    time_sec: float
    value: int
    control: int = 64


@dataclass(slots=True)
class AlignmentResult:
    """Output from Stage 2 score-to-performance alignment."""

    notes: list[AlignedNote]
    pedal_events: list[PedalEvent]
    total_score_notes: int
    matched_count: int
    rescued_count: int
    stripped_insertion_count: int
    match_rate: float
    schwencke_warning: str | None = None
    insertion_times_sec: list[float] = field(default_factory=list)


@runtime_checkable
class VelocityRefiner(Protocol):
    """Extension hook for Milestone 3 score-informed ML velocity/timing refiner."""

    def refine(
        self,
        notes: list[AlignedNote],
        audio_path: Path | None = None,
    ) -> list[AlignedNote]:
        """Return refined copies of aligned notes."""
        ...


@dataclass(slots=True)
class CalibrationConfig:
    """Stage 3 velocity calibration and expressivity parameters."""

    vel_curve: VelocityCurveName = "linear"
    vel_scale: float = 1.0
    vel_bias: float = 0.0
    expressivity: float = 1.0
    auto_normalize: bool = False
    target_p95: float = 105.0
    headroom_ceiling: float = 118.0


@dataclass(slots=True)
class ExportResult:
    """Output from Stage 4 DAW-ready MIDI compilation."""

    output_path: Path
    note_count: int
    pedal_event_count: int
    mode: ExportMode
    nominal_bpm: float


@dataclass(slots=True)
class PipelineConfig:
    """End-to-end configuration for the wtc-match pipeline."""

    audio_path: Path
    out_path: Path
    bwv: str = "846-prelude"
    mode: ExportMode = "fixed"
    vel_curve: VelocityCurveName = "linear"
    vel_scale: float = 1.0
    vel_bias: float = 0.0
    expressivity: float = 1.0
    auto_normalize: bool = True
    target_p95: float = 105.0
    headroom_ceiling: float = 118.0
    device: str = "cpu"
    force: bool = False
    cache_dir: Path | None = None
    score_path: Path | None = None
    refiner: VelocityRefiner | None = None


@dataclass(slots=True)
class PipelineReport:
    """Structured summary emitted after running the pipeline."""

    score_notes: int
    matched_notes: int
    match_rate: float
    rescued_deletions: int
    stripped_ghosts: int
    vel_min: int
    vel_mean: float
    vel_max: int
    output_path: Path
    draft_midi_path: Path
    cached_transcription: bool
    schwencke_warning: str | None = None
    applied_vel_scale: float = 1.0
