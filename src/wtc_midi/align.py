"""Stage 2: Score-to-performance alignment, deletion rescue, and edition diagnostics."""

from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import parangonar
import partitura
import pretty_midi

from wtc_midi.types import AlignedNote, AlignmentResult, PedalEvent

logger = logging.getLogger(__name__)

DEFAULT_SCHWENCKE_MIN_CLUSTER_SIZE = 4
DEFAULT_SCHWENCKE_FRACTION_RANGE: tuple[float, float] = (0.55, 0.78)
DEFAULT_SCHWENCKE_CLUSTER_WINDOW_SEC = 8.0
DEFAULT_SECONDS_PER_BEAT = 0.5  # Nominal 120 BPM fallback when <2 beat anchors match.
MIN_NOTE_DURATION_SEC = 1e-3
MIN_SLOPE_SPAN_BEATS = 4.0


def _clamp_velocity(value: int | float) -> int:
    """Round and clamp a MIDI note-on velocity to the valid 1..127 range."""
    return max(1, min(127, int(round(value))))


def extract_pedal_events(midi_path: Path, control: int = 64) -> list[PedalEvent]:
    """Extract sorted MIDI control-change events (default CC64 sustain) via pretty_midi."""
    resolved_path = Path(midi_path)
    if not resolved_path.is_file():
        raise FileNotFoundError(f"MIDI file not found: {resolved_path}")

    midi = pretty_midi.PrettyMIDI(str(resolved_path))
    events = [
        PedalEvent(
            time_sec=max(0.0, float(cc.time)),
            value=max(0, min(127, int(cc.value))),
            control=int(control),
        )
        for instrument in midi.instruments
        for cc in instrument.control_changes
        if int(cc.number) == int(control)
    ]
    # Stable chronological sort keeps stream order for simultaneous events (e.g., release/press).
    events.sort(key=lambda event: event.time_sec)
    return events


def detect_schwencke_cluster(
    insertion_times_sec: Sequence[float],
    total_duration_sec: float,
    min_cluster_size: int = DEFAULT_SCHWENCKE_MIN_CLUSTER_SIZE,
    window_fraction_range: tuple[float, float] = DEFAULT_SCHWENCKE_FRACTION_RANGE,
    cluster_window_sec: float = DEFAULT_SCHWENCKE_CLUSTER_WINDOW_SEC,
) -> tuple[str | None, list[float]]:
    """Detect localized insertion clustering near BWV 846 mm. 22-23 (~60-75% of piece).

    When a pianist performs the 36-bar 19th-century Schwencke edition instead of the
    canonical 35-bar Urtext, the extra measure inserted between mm. 22 and 23 appears
    as a dense cluster of unmatched performance insertions around 60-75% through the piece.
    """
    if (
        total_duration_sec <= 0.0
        or min_cluster_size <= 0
        or cluster_window_sec < 0.0
        or len(insertion_times_sec) < min_cluster_size
    ):
        return None, []

    low_frac, high_frac = window_fraction_range
    region_start = low_frac * float(total_duration_sec)
    region_end = high_frac * float(total_duration_sec)

    in_region = sorted(
        float(t) for t in insertion_times_sec if region_start <= float(t) <= region_end
    )
    if len(in_region) < min_cluster_size:
        return None, []

    best_cluster: list[float] = []
    right = 0
    for left, t_left in enumerate(in_region):
        if right < left:
            right = left
        while right + 1 < len(in_region) and in_region[right + 1] - t_left <= cluster_window_sec:
            right += 1
        candidate = in_region[left : right + 1]
        if len(candidate) < min_cluster_size:
            continue
        if len(candidate) > len(best_cluster) or (
            len(candidate) == len(best_cluster)
            and (candidate[-1] - candidate[0]) < (best_cluster[-1] - best_cluster[0])
        ):
            best_cluster = candidate

    if not best_cluster:
        return None, []

    pct_start = 100.0 * best_cluster[0] / float(total_duration_sec)
    pct_end = 100.0 * best_cluster[-1] / float(total_duration_sec)
    warning = (
        f"Detected {len(best_cluster)} clustered unmatched insertions at "
        f"{best_cluster[0]:.2f}s-{best_cluster[-1]:.2f}s ({pct_start:.1f}%-{pct_end:.1f}% "
        f"of performance, near mm. 22-23). The recording may use the 36-bar 19th-century "
        f"Schwencke edition instead of the 35-bar Urtext score; extra-measure notes were "
        f"stripped to preserve Urtext alignment."
    )
    return warning, best_cluster


def _load_score_note_array(score_path: Path) -> np.ndarray:
    """Load MusicXML via partitura and guarantee unique score IDs and grace-note fields."""
    if not score_path.is_file():
        raise FileNotFoundError(f"Score MusicXML file not found: {score_path}")

    score = partitura.load_musicxml(str(score_path))
    note_array = score.note_array(include_grace_notes=True)
    if len(note_array) == 0:
        return note_array

    # MusicXML exports (e.g. MuseScore) often omit XML note IDs so partitura emits "None".
    # parangonar tracks matched notes by ID, so duplicate/missing IDs corrupt alignment.
    ids = [str(val) for val in note_array["id"]]
    if len(set(ids)) != len(ids) or any(note_id in ("", "None") for note_id in ids):
        partitura.score.assign_note_ids(score.parts, keep=True)
        note_array = score.note_array(include_grace_notes=True)
        ids = [str(val) for val in note_array["id"]]
        if len(set(ids)) != len(ids) or any(note_id in ("", "None") for note_id in ids):
            partitura.score.assign_note_ids(score.parts, keep=False)
            note_array = score.note_array(include_grace_notes=True)

    return note_array


def _enforce_monotonic_pava(values: np.ndarray) -> np.ndarray:
    """Project a sequence onto the closest non-decreasing sequence via PAVA isotonic regression."""
    blocks: list[list[float | int]] = []
    for raw_val in values:
        blocks.append([float(raw_val), 1])
        while len(blocks) >= 2:
            prev_sum, prev_count = blocks[-2]
            curr_sum, curr_count = blocks[-1]
            if (prev_sum / prev_count) <= (curr_sum / curr_count):
                break
            blocks.pop()
            blocks[-1][0] += curr_sum
            blocks[-1][1] += curr_count

    monotonic = np.empty(len(values), dtype=np.float64)
    cursor = 0
    for block_sum, count in blocks:
        mean_val = float(block_sum) / int(count)
        monotonic[cursor : cursor + int(count)] = mean_val
        cursor += int(count)
    return monotonic


def _estimate_boundary_slope(
    beats: np.ndarray,
    times: np.ndarray,
    *,
    from_start: bool,
    fallback_slope: float,
) -> float:
    """Estimate a positive local seconds-per-beat slope near the start or end anchor."""
    n = len(beats)
    if from_start:
        target_idx = min(n - 1, 8)
        for idx in range(1, n):
            if beats[idx] - beats[0] >= MIN_SLOPE_SPAN_BEATS:
                target_idx = idx
                break
        db = float(beats[target_idx] - beats[0])
        dt = float(times[target_idx] - times[0])
    else:
        target_idx = max(0, n - 1 - 8)
        for idx in range(n - 2, -1, -1):
            if beats[-1] - beats[idx] >= MIN_SLOPE_SPAN_BEATS:
                target_idx = idx
                break
        db = float(beats[-1] - beats[target_idx])
        dt = float(times[-1] - times[target_idx])

    if db > 0.0 and dt > 0.0:
        return dt / db
    return fallback_slope


def _build_beat_to_time_fn(
    matched_pairs: list[tuple[np.void, np.void]],
) -> Callable[[float], float]:
    """Build a globally monotonic piecewise-linear beat-to-time interpolator."""
    times_by_beat: dict[float, list[float]] = defaultdict(list)
    for score_row, perf_row in matched_pairs:
        beat = float(score_row["onset_beat"])
        onset_sec = max(0.0, float(perf_row["onset_sec"]))
        times_by_beat[beat].append(onset_sec)

    if not times_by_beat:
        return lambda beat: max(0.0, float(beat) * DEFAULT_SECONDS_PER_BEAT)

    if len(times_by_beat) == 1:
        anchor_beat, anchor_times = next(iter(times_by_beat.items()))
        anchor_time = float(np.median(anchor_times))
        single_score, single_perf = matched_pairs[0]
        beat_dur = float(single_score["duration_beat"])
        perf_dur = float(single_perf["duration_sec"])
        slope = (
            min(5.0, max(0.05, perf_dur / beat_dur))
            if beat_dur > 0.0 and perf_dur > 0.0
            else DEFAULT_SECONDS_PER_BEAT
        )
        return lambda beat: max(0.0, anchor_time + (float(beat) - anchor_beat) * slope)

    beats = np.array(sorted(times_by_beat), dtype=np.float64)
    raw_times = np.array(
        [float(np.median(times_by_beat[beat])) for beat in beats],
        dtype=np.float64,
    )
    times = _enforce_monotonic_pava(raw_times)

    beat_span = float(beats[-1] - beats[0])
    time_span = float(times[-1] - times[0])
    global_slope = (
        time_span / beat_span
        if beat_span > 0.0 and time_span > 0.0
        else DEFAULT_SECONDS_PER_BEAT
    )
    left_slope = _estimate_boundary_slope(
        beats, times, from_start=True, fallback_slope=global_slope
    )
    right_slope = _estimate_boundary_slope(
        beats, times, from_start=False, fallback_slope=global_slope
    )

    def beat_to_time(beat: float) -> float:
        target_beat = float(beat)
        if target_beat < beats[0]:
            return max(0.0, float(times[0] + left_slope * (target_beat - beats[0])))
        if target_beat > beats[-1]:
            return float(times[-1] + right_slope * (target_beat - beats[-1]))
        return float(np.interp(target_beat, beats, times))

    return beat_to_time


def _build_velocity_interpolator(
    matched_pairs: list[tuple[np.void, np.void]],
    default_velocity: int,
) -> Callable[[float], int]:
    """Build a local-neighbor beat-space velocity interpolator clamped to 1..127."""
    fallback_vel = _clamp_velocity(default_velocity)
    vels_by_beat: dict[float, list[int]] = defaultdict(list)
    for score_row, perf_row in matched_pairs:
        beat = float(score_row["onset_beat"])
        vels_by_beat[beat].append(_clamp_velocity(int(perf_row["velocity"])))

    if not vels_by_beat:
        return lambda _beat: fallback_vel

    beats = np.array(sorted(vels_by_beat), dtype=np.float64)
    med_vels = np.array(
        [float(np.median(vels_by_beat[beat])) for beat in beats],
        dtype=np.float64,
    )

    def interpolate_velocity(beat: float) -> int:
        return _clamp_velocity(float(np.interp(float(beat), beats, med_vels)))

    return interpolate_velocity


def _extract_voice(score_row: np.void) -> int | None:
    """Extract an integer voice ID from a score note row if valid, else None."""
    if "voice" not in score_row.dtype.names:
        return None
    voice_val = int(score_row["voice"])
    return voice_val if voice_val >= 0 else None


def _load_performance_note_array(midi_path: Path) -> np.ndarray:
    """Load performance MIDI via partitura and guard against note-less/empty tracks."""
    performance = partitura.load_performance_midi(str(midi_path))
    if not performance.performedparts:
        return np.empty(
            0,
            dtype=[
                ("onset_sec", "<f4"),
                ("duration_sec", "<f4"),
                ("pitch", "<i4"),
                ("velocity", "<i4"),
                ("id", "<U256"),
            ],
        )
    return performance.note_array()


def align_performance_to_score(
    score_path: Path,
    draft_midi_path: Path,
    default_velocity: int = 64,
) -> AlignmentResult:
    """Align a draft performance MIDI to an Urtext MusicXML score via DualDTWNoteMatcher.

    Matches are pitch-locked to the Urtext score. Unmatched performance insertions are
    stripped (with timestamps preserved for Schwencke-bar anomaly clustering), and deleted
    score notes are rescued via monotonic beat-to-time and local velocity interpolation.
    """
    resolved_score_path = Path(score_path)
    resolved_midi_path = Path(draft_midi_path)

    score_note_array = _load_score_note_array(resolved_score_path)
    pedal_events = extract_pedal_events(resolved_midi_path, control=64)
    perf_note_array = _load_performance_note_array(resolved_midi_path)

    total_score_notes = int(len(score_note_array))
    if total_score_notes == 0:
        insertion_times_sec = sorted(
            max(0.0, float(row["onset_sec"])) for row in perf_note_array
        )
        perf_end = max(
            (
                max(0.0, float(row["onset_sec"])) + max(0.0, float(row["duration_sec"]))
                for row in perf_note_array
            ),
            default=0.0,
        )
        schwencke_warning, _ = detect_schwencke_cluster(insertion_times_sec, perf_end)
        if schwencke_warning:
            logger.warning("%s", schwencke_warning)
        return AlignmentResult(
            notes=[],
            pedal_events=pedal_events,
            total_score_notes=0,
            matched_count=0,
            rescued_count=0,
            stripped_insertion_count=len(insertion_times_sec),
            match_rate=0.0,
            schwencke_warning=schwencke_warning,
            insertion_times_sec=insertion_times_sec,
        )

    score_by_id = {str(row["id"]): row for row in score_note_array}
    perf_by_id = {str(row["id"]): row for row in perf_note_array}

    if len(perf_note_array) == 0:
        # DualDTWNoteMatcher raises IndexError on empty performance arrays; rescue all score notes.
        alignment: list[dict[str, str]] = [
            {"label": "deletion", "score_id": str(row["id"])} for row in score_note_array
        ]
    else:
        matcher = parangonar.DualDTWNoteMatcher()
        alignment = matcher(score_note_array, perf_note_array)

    matched_perf_by_score_id: dict[str, str] = {}
    inserted_perf_ids: list[str] = []
    seen_insertions: set[str] = set()

    for entry in alignment:
        label = entry.get("label")
        if label == "match":
            score_id = str(entry["score_id"])
            perf_id = str(entry["performance_id"])
            if (
                score_id in score_by_id
                and perf_id in perf_by_id
                and score_id not in matched_perf_by_score_id
            ):
                matched_perf_by_score_id[score_id] = perf_id
        elif label == "insertion":
            perf_id = str(entry["performance_id"])
            if perf_id in perf_by_id and perf_id not in seen_insertions:
                seen_insertions.add(perf_id)
                inserted_perf_ids.append(perf_id)

    matched_pairs = [
        (score_by_id[score_id], perf_by_id[perf_id])
        for score_id, perf_id in matched_perf_by_score_id.items()
    ]
    beat_to_time = _build_beat_to_time_fn(matched_pairs)
    interpolate_velocity = _build_velocity_interpolator(
        matched_pairs, default_velocity=default_velocity
    )

    aligned_notes: list[AlignedNote] = []
    for score_row in score_note_array:
        score_id = str(score_row["id"])
        beat_onset = float(score_row["onset_beat"])
        beat_duration = float(score_row["duration_beat"])
        pitch = int(score_row["pitch"])
        voice = _extract_voice(score_row)

        perf_id = matched_perf_by_score_id.get(score_id)
        if perf_id is not None:
            perf_row = perf_by_id[perf_id]
            onset_sec = max(0.0, float(perf_row["onset_sec"]))
            duration_sec = max(MIN_NOTE_DURATION_SEC, float(perf_row["duration_sec"]))
            aligned_notes.append(
                AlignedNote(
                    score_id=score_id,
                    pitch=pitch,
                    onset_sec=onset_sec,
                    offset_sec=onset_sec + duration_sec,
                    velocity=_clamp_velocity(int(perf_row["velocity"])),
                    beat_onset=beat_onset,
                    beat_duration=beat_duration,
                    rescued=False,
                    voice=voice,
                )
            )
        else:
            onset_sec = beat_to_time(beat_onset)
            raw_offset_sec = beat_to_time(beat_onset + max(0.0, beat_duration))
            offset_sec = max(onset_sec + MIN_NOTE_DURATION_SEC, raw_offset_sec)
            aligned_notes.append(
                AlignedNote(
                    score_id=score_id,
                    pitch=pitch,
                    onset_sec=onset_sec,
                    offset_sec=offset_sec,
                    velocity=interpolate_velocity(beat_onset),
                    beat_onset=beat_onset,
                    beat_duration=beat_duration,
                    rescued=True,
                    voice=voice,
                )
            )

    aligned_notes.sort(key=lambda note: (note.onset_sec, note.pitch, note.score_id))

    insertion_times_sec = sorted(
        max(0.0, float(perf_by_id[perf_id]["onset_sec"])) for perf_id in inserted_perf_ids
    )
    total_duration_sec = max((note.offset_sec for note in aligned_notes), default=0.0)
    schwencke_warning, _ = detect_schwencke_cluster(
        insertion_times_sec=insertion_times_sec,
        total_duration_sec=total_duration_sec,
    )
    if schwencke_warning:
        logger.warning("%s", schwencke_warning)

    matched_count = len(matched_perf_by_score_id)
    rescued_count = total_score_notes - matched_count
    match_rate = float(matched_count / total_score_notes)

    return AlignmentResult(
        notes=aligned_notes,
        pedal_events=pedal_events,
        total_score_notes=total_score_notes,
        matched_count=matched_count,
        rescued_count=rescued_count,
        stripped_insertion_count=len(insertion_times_sec),
        match_rate=match_rate,
        schwencke_warning=schwencke_warning,
        insertion_times_sec=insertion_times_sec,
    )
