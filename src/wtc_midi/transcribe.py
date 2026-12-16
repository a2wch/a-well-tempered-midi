"""Stage 1: Baseline piano audio transcription via Transkun v2."""

from __future__ import annotations

import hashlib
import logging
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import NoReturn

from wtc_midi.types import TranscriptionResult

__all__ = [
    "DEFAULT_CACHE_DIRNAME",
    "SUPPORTED_AUDIO_EXTENSIONS",
    "check_ffmpeg_available",
    "compute_cache_path",
    "resolve_transkun_binary",
    "transcribe_audio",
]

logger = logging.getLogger(__name__)

SUPPORTED_AUDIO_EXTENSIONS: frozenset[str] = frozenset({".wav", ".mp3", ".flac", ".m4a"})
DEFAULT_CACHE_DIRNAME = ".wtc_cache"
_HASH_CHUNK_BYTES = 65536
_ERROR_TAIL_CHARS = 800


def check_ffmpeg_available() -> str:
    """Verify that ``ffmpeg`` is installed and reachable on ``PATH``.

    Returns:
        Absolute path to the resolved ``ffmpeg`` executable.

    Raises:
        RuntimeError: If ``ffmpeg`` cannot be found, with a Homebrew install hint.
    """
    ffmpeg_path = shutil.which("ffmpeg")
    if not ffmpeg_path:
        raise RuntimeError(
            "ffmpeg is required to decode audio for transcription, but it was not found on PATH. "
            "Install it on macOS using Homebrew: `brew install ffmpeg`."
        )
    return ffmpeg_path


def resolve_transkun_binary() -> str:
    """Locate the ``transkun`` CLI executable.

    Prefers the binary colocated with the active Python interpreter
    (``Path(sys.executable).parent / "transkun"``) and falls back to ``PATH``.

    Returns:
        Path to the ``transkun`` executable.

    Raises:
        RuntimeError: If no ``transkun`` executable can be located.
    """
    if sys.executable:
        venv_candidate = Path(sys.executable).parent / "transkun"
        if venv_candidate.is_file():
            return str(venv_candidate)

    path_candidate = shutil.which("transkun")
    if path_candidate:
        return path_candidate

    checked_venv = Path(sys.executable).parent / "transkun" if sys.executable else "<unknown>"
    raise RuntimeError(
        "Unable to locate the 'transkun' CLI executable. "
        f"Checked '{checked_venv}' and system PATH. "
        "Verify that 'transkun' is installed in your local .venv."
    )


def compute_cache_path(audio_path: Path, cache_dir: Path | None = None) -> Path:
    """Compute a deterministic draft MIDI cache path keyed by filename and content hash.

    Args:
        audio_path: Existing input audio file path.
        cache_dir: Optional cache directory override. Defaults to
            ``audio_path.parent / ".wtc_cache"``.

    Returns:
        Deterministic ``.mid`` path inside the resolved cache directory.
    """
    audio_path = Path(audio_path)
    resolved_cache_dir = (
        Path(cache_dir) if cache_dir is not None else audio_path.parent / DEFAULT_CACHE_DIRNAME
    )
    digest = _hash_audio_file(audio_path)
    safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", audio_path.stem).strip("._") or "audio"
    return resolved_cache_dir / f"{safe_stem}_{digest[:16]}.mid"


def _hash_audio_file(audio_path: Path) -> str:
    """Compute SHA-256 hex digest incorporating normalized extension and file bytes."""
    hasher = hashlib.sha256()
    hasher.update(audio_path.suffix.lower().encode("utf-8"))
    hasher.update(b"\0")
    with audio_path.open("rb") as handle:
        while chunk := handle.read(_HASH_CHUNK_BYTES):
            hasher.update(chunk)
    return hasher.hexdigest()


def _validate_audio_path(audio_path: Path) -> Path:
    """Validate that ``audio_path`` exists, is a regular file, and has a supported suffix."""
    path = Path(audio_path)
    if not path.exists():
        raise FileNotFoundError(f"Audio file does not exist: {path}")
    if not path.is_file():
        raise ValueError(f"Audio path is not a regular file: {path}")
    if path.suffix.lower() not in SUPPORTED_AUDIO_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_AUDIO_EXTENSIONS))
        raise ValueError(
            f"Unsupported audio format '{path.suffix or '<none>'}' for '{path.name}'. "
            f"Supported formats: {supported}."
        )
    return path


def _validate_device(device: str) -> str:
    """Validate execution device and guard against MPS instability in Transkun."""
    normalized = device.strip()
    if not normalized:
        raise ValueError("Device must be a non-empty string (e.g. 'cpu' or 'cuda').")
    if normalized.lower().startswith("mps"):
        raise ValueError(
            "MPS device is not supported for Transkun due to semi-CRF decoding instability "
            "on Apple Silicon. Use device='cpu' (default) or 'cuda'."
        )
    return normalized


def _decode_stream(stream: str | bytes | None) -> str:
    """Normalize subprocess stdout/stderr into trimmed text."""
    if stream is None:
        return ""
    if isinstance(stream, bytes):
        return stream.decode("utf-8", errors="replace").strip()
    return stream.strip()


def _format_failure_details(
    stdout: str | bytes | None,
    stderr: str | bytes | None,
) -> str:
    """Extract a concise diagnostic tail from subprocess output."""
    detail = _decode_stream(stderr) or _decode_stream(stdout)
    if not detail:
        return "No diagnostic output was captured."
    if len(detail) > _ERROR_TAIL_CHARS:
        return f"...{detail[-_ERROR_TAIL_CHARS:]}"
    return detail


def _raise_transkun_failure(
    audio_name: str,
    returncode: int,
    stdout: str | bytes | None,
    stderr: str | bytes | None,
    draft_midi_path: Path,
    existed_before: bool,
    cause: BaseException | None = None,
) -> NoReturn:
    """Remove empty partial output on failure and raise a diagnostic RuntimeError."""
    if not existed_before and draft_midi_path.is_file() and draft_midi_path.stat().st_size == 0:
        draft_midi_path.unlink(missing_ok=True)
    details = _format_failure_details(stdout, stderr)
    message = (
        f"Transkun failed with exit code {returncode} while transcribing "
        f"'{audio_name}'. Details: {details}"
    )
    if cause is not None:
        raise RuntimeError(message) from cause
    raise RuntimeError(message)


def transcribe_audio(
    audio_path: Path,
    cache_dir: Path | None = None,
    device: str = "cpu",
    force: bool = False,
) -> TranscriptionResult:
    """Run Stage 1 baseline AMT transcription on an audio file using Transkun v2.

    Args:
        audio_path: Path to input piano audio (``.wav``, ``.mp3``, ``.flac``, or ``.m4a``).
        cache_dir: Optional directory for cached draft ``.mid`` files. Defaults to
            ``audio_path.parent / ".wtc_cache"``.
        device: Torch execution device passed to ``transkun`` (defaults to ``"cpu"``;
            MPS is disallowed per project hardware guardrails).
        force: When ``True``, bypass any existing cached draft MIDI and re-run Transkun.

    Returns:
        A :class:`~wtc_midi.types.TranscriptionResult` pointing to the draft MIDI file.

    Raises:
        FileNotFoundError: If ``audio_path`` does not exist.
        ValueError: If ``audio_path`` has an unsupported format or ``device`` is invalid/MPS.
        RuntimeError: If ``ffmpeg`` or ``transkun`` is unavailable or transcription fails.
    """
    validated_audio = _validate_audio_path(audio_path)
    validated_device = _validate_device(device)
    draft_midi_path = compute_cache_path(validated_audio, cache_dir=cache_dir)

    if not force and draft_midi_path.is_file():
        logger.info("Using cached draft MIDI for %s: %s", validated_audio.name, draft_midi_path)
        return TranscriptionResult(
            audio_path=validated_audio,
            draft_midi_path=draft_midi_path,
            cached=True,
            device=validated_device,
        )

    check_ffmpeg_available()
    transkun_bin = resolve_transkun_binary()
    draft_midi_path.parent.mkdir(parents=True, exist_ok=True)
    existed_before = draft_midi_path.exists()

    cmd = [
        transkun_bin,
        "--device",
        validated_device,
        str(validated_audio),
        str(draft_midi_path),
    ]
    logger.info("Transcribing %s via Transkun on device=%s", validated_audio.name, validated_device)

    try:
        completed = subprocess.run(cmd, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as exc:
        _raise_transkun_failure(
            validated_audio.name,
            exc.returncode,
            exc.stdout,
            exc.stderr,
            draft_midi_path,
            existed_before,
            cause=exc,
        )
    except OSError as exc:
        raise RuntimeError(f"Failed to invoke transkun executable '{transkun_bin}': {exc}") from exc

    if isinstance(completed.returncode, int) and completed.returncode != 0:
        _raise_transkun_failure(
            validated_audio.name,
            completed.returncode,
            completed.stdout,
            completed.stderr,
            draft_midi_path,
            existed_before,
        )

    return TranscriptionResult(
        audio_path=validated_audio,
        draft_midi_path=draft_midi_path,
        cached=False,
        device=validated_device,
    )
