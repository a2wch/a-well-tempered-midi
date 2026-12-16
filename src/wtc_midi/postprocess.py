"""Stage 3 velocity calibration curves, expressivity scaling, and ML refiner hook."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path
from typing import get_args

from .types import (
    AlignedNote,
    CalibrationConfig,
    VelocityCurveName,
    VelocityRefiner,
)

MIN_MIDI_VELOCITY = 1
MAX_MIDI_VELOCITY = 127
_VALID_CURVES: tuple[VelocityCurveName, ...] = get_args(VelocityCurveName)
_PIANOTEQ_SLOPE = 2.2
_PIANOTEQ_HALF_TANH = math.tanh(0.5 * _PIANOTEQ_SLOPE)


def apply_velocity_curve(velocity: float, curve: VelocityCurveName) -> float:
    """Map an input velocity in [0, 127] through a named VST response curve.

    Supported curves:
    - ``"linear"``: 1:1 identity mapping.
    - ``"soft"``: concave curve (gamma < 1) that lifts soft/mid velocities.
    - ``"hard"``: convex curve (gamma > 1) that attenuates low-mid velocities.
    - ``"pianoteq"``: symmetric tanh S-curve restoring dynamic contrast around center.
    - ``"noire"``: warm hybrid curve lifting soft *pp* detail while taming upper peaks.
    """
    if not math.isfinite(velocity):
        raise ValueError(f"Velocity must be finite, got {velocity!r}.")

    clamped = min(max(float(velocity), 0.0), float(MAX_MIDI_VELOCITY))
    normalized = clamped / float(MAX_MIDI_VELOCITY)

    if curve == "linear":
        return clamped
    if curve == "soft":
        return float(MAX_MIDI_VELOCITY) * (normalized**0.72)
    if curve == "hard":
        return float(MAX_MIDI_VELOCITY) * (normalized**1.40)
    if curve == "pianoteq":
        shaped = 0.5 + 0.5 * math.tanh(_PIANOTEQ_SLOPE * (normalized - 0.5)) / _PIANOTEQ_HALF_TANH
        return float(MAX_MIDI_VELOCITY) * shaped
    if curve == "noire":
        shaped = 0.65 * (normalized**0.82) + 0.35 * (normalized**1.85)
        return float(MAX_MIDI_VELOCITY) * shaped

    raise ValueError(f"Unsupported velocity curve: {curve!r}.")


def calibrate_notes(
    notes: list[AlignedNote],
    config: CalibrationConfig,
    refiner: VelocityRefiner | None = None,
    audio_path: Path | None = None,
) -> list[AlignedNote]:
    """Calibrate aligned note velocities without mutating caller inputs.

    Pipeline order:
    1. If ``refiner`` is provided, invoke ``refiner.refine(notes, audio_path=audio_path)``.
    2. Apply the configured VST velocity curve.
    3. Scale dynamic contrast around the performance's dynamic midpoint (mean velocity).
    4. Apply ``vel_scale`` and ``vel_bias``.
    5. Round and clamp integer MIDI velocity to ``1..127``.
    """
    if config.vel_curve not in _VALID_CURVES:
        raise ValueError(f"Unsupported velocity curve: {config.vel_curve!r}.")
    for param_name, param_val in (
        ("expressivity", config.expressivity),
        ("vel_scale", config.vel_scale),
        ("vel_bias", config.vel_bias),
    ):
        if not math.isfinite(param_val):
            raise ValueError(f"{param_name} must be finite, got {param_val!r}.")

    # Copy input notes before handing to an external refiner to guarantee immutability.
    if refiner is not None:
        working_notes = refiner.refine(
            [replace(note) for note in notes],
            audio_path=audio_path,
        )
    else:
        working_notes = list(notes)

    if not working_notes:
        return []

    curved = [
        apply_velocity_curve(float(note.velocity), config.vel_curve) for note in working_notes
    ]
    dynamic_midpoint = sum(curved) / len(curved)

    calibrated: list[AlignedNote] = []
    for note, curved_vel in zip(working_notes, curved, strict=True):
        expressive_vel = dynamic_midpoint + config.expressivity * (curved_vel - dynamic_midpoint)
        adjusted_vel = expressive_vel * config.vel_scale + config.vel_bias
        clamped_vel = max(
            MIN_MIDI_VELOCITY,
            min(MAX_MIDI_VELOCITY, int(round(adjusted_vel))),
        )
        calibrated.append(replace(note, velocity=clamped_vel))

    return calibrated
