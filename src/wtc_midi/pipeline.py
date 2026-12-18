"""End-to-end 4-stage pipeline orchestrator and reporting for A-really-good-midi."""

from __future__ import annotations

import logging
from pathlib import Path

from wtc_midi.align import align_performance_to_score
from wtc_midi.export_midi import export_matched_midi
from wtc_midi.postprocess import calibrate_notes, resolve_effective_velocity_scale
from wtc_midi.transcribe import transcribe_audio
from wtc_midi.types import (
    CalibrationConfig,
    ExportMode,
    PipelineConfig,
    PipelineReport,
    VelocityRefiner,
)

logger = logging.getLogger(__name__)

_CANONICAL_SCORE_FILES: dict[str, str] = {
    "846-prelude": "bwv846_prelude.musicxml",
    "bwv846-prelude": "bwv846_prelude.musicxml",
    "bwv-846-prelude": "bwv846_prelude.musicxml",
    "bwv846": "bwv846_prelude.musicxml",
    "bwv-846": "bwv846_prelude.musicxml",
    "846": "bwv846_prelude.musicxml",
}


def resolve_score_path(bwv: str, score_path: Path | None = None) -> Path:
    """Resolve a canonical MusicXML score path from a BWV identifier or explicit override."""
    if score_path is not None:
        if not score_path.is_file():
            raise FileNotFoundError(f"Custom score file not found: {score_path}")
        return score_path

    normalized = bwv.strip().lower().replace("_", "-").replace(" ", "")
    filename = _CANONICAL_SCORE_FILES.get(normalized)
    if filename is None:
        raise ValueError(
            f"Unsupported BWV identifier {bwv!r}. Supported: '846-prelude' "
            "(or pass --score with a MusicXML path)."
        )

    repo_candidate = Path(__file__).resolve().parents[2] / "data" / "scores" / filename
    if repo_candidate.is_file():
        return repo_candidate

    cwd_candidate = Path.cwd() / "data" / "scores" / filename
    if cwd_candidate.is_file():
        return cwd_candidate

    raise FileNotFoundError(
        f"Canonical score file not found at {repo_candidate}. "
        "Run `python data/scripts/fetch_bwv846_score.py` or pass --score."
    )


def run_alignment_export_stages(
    draft_midi_path: Path,
    out_path: Path,
    score_path: Path | None = None,
    bwv: str = "846-prelude",
    mode: ExportMode = "fixed",
    calibration: CalibrationConfig | None = None,
    refiner: VelocityRefiner | None = None,
    audio_path: Path | None = None,
    cached_transcription: bool = False,
    nominal_bpm: float = 120.0,
    default_velocity: int = 64,
) -> PipelineReport:
    """Run Stages 2-4 (alignment, calibration/refinement, MIDI export) from a draft MIDI."""
    if not draft_midi_path.is_file():
        raise FileNotFoundError(f"Draft MIDI file not found: {draft_midi_path}")

    resolved_score = resolve_score_path(bwv=bwv, score_path=score_path)

    logger.info("Stage 2: Aligning %s to score %s", draft_midi_path, resolved_score)
    alignment = align_performance_to_score(
        score_path=resolved_score,
        draft_midi_path=draft_midi_path,
        default_velocity=default_velocity,
    )
    if alignment.schwencke_warning:
        logger.warning("%s", alignment.schwencke_warning)

    cal_config = (
        calibration if calibration is not None else CalibrationConfig(auto_normalize=True)
    )
    logger.info(
        "Stage 3: Calibrating %d notes (curve=%s, scale=%.2f, bias=%.1f, "
        "expressivity=%.2f, auto_normalize=%s)",
        len(alignment.notes),
        cal_config.vel_curve,
        cal_config.vel_scale,
        cal_config.vel_bias,
        cal_config.expressivity,
        cal_config.auto_normalize,
    )
    pre_refiner_notes = alignment.notes
    if refiner is not None:
        from dataclasses import replace as _dc_replace

        pre_refiner_notes = refiner.refine(
            [_dc_replace(n) for n in alignment.notes],
            audio_path=audio_path,
        )
    applied_vel_scale = resolve_effective_velocity_scale(pre_refiner_notes, cal_config)
    calibrated_notes = calibrate_notes(
        notes=pre_refiner_notes,
        config=cal_config,
        refiner=None,
        audio_path=audio_path,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Stage 4: Exporting DAW-ready MIDI to %s (mode=%s)", out_path, mode)
    export_result = export_matched_midi(
        notes=calibrated_notes,
        pedal_events=alignment.pedal_events,
        out_path=out_path,
        mode=mode,
        nominal_bpm=nominal_bpm,
    )

    if calibrated_notes:
        velocities = [int(note.velocity) for note in calibrated_notes]
        vel_min = min(velocities)
        vel_max = max(velocities)
        vel_mean = float(sum(velocities) / len(velocities))
    else:
        vel_min = 0
        vel_max = 0
        vel_mean = 0.0

    return PipelineReport(
        score_notes=alignment.total_score_notes,
        matched_notes=alignment.matched_count,
        match_rate=alignment.match_rate,
        rescued_deletions=alignment.rescued_count,
        stripped_ghosts=alignment.stripped_insertion_count,
        vel_min=vel_min,
        vel_mean=vel_mean,
        vel_max=vel_max,
        output_path=export_result.output_path,
        draft_midi_path=draft_midi_path,
        cached_transcription=cached_transcription,
        schwencke_warning=alignment.schwencke_warning,
        applied_vel_scale=applied_vel_scale,
    )


def run_pipeline(config: PipelineConfig) -> PipelineReport:
    """Run the full 4-stage wtc-match pipeline from audio input to DAW-ready MIDI."""
    if not config.audio_path.is_file():
        raise FileNotFoundError(f"Input audio file not found: {config.audio_path}")

    resolved_score = resolve_score_path(bwv=config.bwv, score_path=config.score_path)

    logger.info(
        "Stage 1: Transcribing %s (device=%s, force=%s)",
        config.audio_path,
        config.device,
        config.force,
    )
    transcription = transcribe_audio(
        audio_path=config.audio_path,
        cache_dir=config.cache_dir,
        device=config.device,
        force=config.force,
    )

    calibration = CalibrationConfig(
        vel_curve=config.vel_curve,
        vel_scale=config.vel_scale,
        vel_bias=config.vel_bias,
        expressivity=config.expressivity,
        auto_normalize=config.auto_normalize,
        target_p95=config.target_p95,
        headroom_ceiling=config.headroom_ceiling,
    )
    return run_alignment_export_stages(
        draft_midi_path=transcription.draft_midi_path,
        out_path=config.out_path,
        score_path=resolved_score,
        bwv=config.bwv,
        mode=config.mode,
        calibration=calibration,
        refiner=config.refiner,
        audio_path=transcription.audio_path,
        cached_transcription=transcription.cached,
    )


def format_report(report: PipelineReport) -> str:
    """Format a structured pipeline execution report for CLI display."""
    match_pct = report.match_rate * 100.0 if report.match_rate <= 1.0 else report.match_rate
    cache_label = "cached" if report.cached_transcription else "fresh"
    lines = [
        "=== wtc-match Summary ===",
        (
            f"Alignment: {report.matched_notes}/{report.score_notes} score notes matched "
            f"({match_pct:.1f}%)"
        ),
        f"Rescued deletions: {report.rescued_deletions}",
        f"Stripped ghosts:   {report.stripped_ghosts}",
        (
            f"Velocity (1-127):  min={report.vel_min}, "
            f"mean={report.vel_mean:.1f}, max={report.vel_max} "
            f"(gain={report.applied_vel_scale:.3f}x / "
            f"{(report.applied_vel_scale - 1.0) * 100.0:+.1f}%)"
        ),
        f"Draft MIDI:        {report.draft_midi_path} ({cache_label})",
        f"Output MIDI:       {report.output_path}",
    ]
    if report.schwencke_warning:
        lines.append(f"Warning:           {report.schwencke_warning}")
    return "\n".join(lines)
