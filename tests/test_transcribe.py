"""Unit tests for Stage 1 baseline transcription (wtc_midi.transcribe)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from wtc_midi import transcribe
from wtc_midi.types import TranscriptionResult


def _make_which_stub(mapping: dict[str, str | None]):
    """Build a deterministic shutil.which replacement from a binary-to-path map."""

    def _which(name: str) -> str | None:
        return mapping.get(name)

    return _which


class TestCheckFfmpegAvailable:
    """Tests for ffmpeg binary verification."""

    def test_returns_path_when_ffmpeg_found(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            transcribe.shutil,
            "which",
            _make_which_stub({"ffmpeg": "/opt/homebrew/bin/ffmpeg"}),
        )

        assert transcribe.check_ffmpeg_available() == "/opt/homebrew/bin/ffmpeg"

    def test_raises_with_homebrew_hint_when_missing(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(transcribe.shutil, "which", _make_which_stub({"ffmpeg": None}))

        with pytest.raises(RuntimeError, match="brew install ffmpeg"):
            transcribe.check_ffmpeg_available()


class TestResolveTranskunBinary:
    """Tests for transkun CLI resolution order."""

    def test_prefers_venv_sibling_over_path(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        venv_bin = tmp_path / "venv" / "bin"
        venv_bin.mkdir(parents=True)
        fake_python = venv_bin / "python"
        fake_python.touch()
        venv_transkun = venv_bin / "transkun"
        venv_transkun.touch()

        monkeypatch.setattr(sys, "executable", str(fake_python))
        monkeypatch.setattr(
            transcribe.shutil,
            "which",
            _make_which_stub({"transkun": "/usr/local/bin/transkun"}),
        )

        assert transcribe.resolve_transkun_binary() == str(venv_transkun)

    def test_falls_back_to_which_when_not_in_venv(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        venv_bin = tmp_path / "venv" / "bin"
        venv_bin.mkdir(parents=True)
        fake_python = venv_bin / "python"
        fake_python.touch()

        monkeypatch.setattr(sys, "executable", str(fake_python))
        monkeypatch.setattr(
            transcribe.shutil,
            "which",
            _make_which_stub({"transkun": "/usr/local/bin/transkun"}),
        )

        assert transcribe.resolve_transkun_binary() == "/usr/local/bin/transkun"

    def test_raises_when_transkun_missing_everywhere(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        venv_bin = tmp_path / "venv" / "bin"
        venv_bin.mkdir(parents=True)
        fake_python = venv_bin / "python"
        fake_python.touch()

        monkeypatch.setattr(sys, "executable", str(fake_python))
        monkeypatch.setattr(transcribe.shutil, "which", _make_which_stub({"transkun": None}))

        with pytest.raises(RuntimeError, match="transkun"):
            transcribe.resolve_transkun_binary()


class TestTranscribeValidation:
    """Tests for input path and device validation."""

    def test_missing_audio_file_raises(self, tmp_path: Path) -> None:
        missing = tmp_path / "does_not_exist.wav"
        with pytest.raises(FileNotFoundError, match="does_not_exist.wav"):
            transcribe.transcribe_audio(missing)

    def test_directory_path_raises(self, tmp_path: Path) -> None:
        folder = tmp_path / "folder.wav"
        folder.mkdir()
        with pytest.raises(ValueError, match="not a regular file"):
            transcribe.transcribe_audio(folder)

    @pytest.mark.parametrize("filename", ["clip.ogg", "notes.txt", "no_extension"])
    def test_unsupported_extension_raises(self, tmp_path: Path, filename: str) -> None:
        bad_file = tmp_path / filename
        bad_file.write_bytes(b"data")

        with pytest.raises(ValueError, match="Unsupported audio format"):
            transcribe.transcribe_audio(bad_file)

    @pytest.mark.parametrize("bad_device", ["mps", "MPS", "mps:0", "   "])
    def test_disallowed_or_empty_device_raises(self, tmp_path: Path, bad_device: str) -> None:
        audio = tmp_path / "bwv846.wav"
        audio.write_bytes(b"RIFFfake")

        with pytest.raises(ValueError):
            transcribe.transcribe_audio(audio, device=bad_device)


class TestTranscribeExecutionAndCaching:
    """Tests for subprocess invocation, deterministic caching, and error handling."""

    @staticmethod
    def _setup_fake_tools(
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> str:
        venv_bin = tmp_path / "venv" / "bin"
        venv_bin.mkdir(parents=True, exist_ok=True)
        fake_python = venv_bin / "python"
        fake_python.touch()
        fake_transkun = venv_bin / "transkun"
        fake_transkun.touch()

        monkeypatch.setattr(sys, "executable", str(fake_python))
        monkeypatch.setattr(
            transcribe.shutil,
            "which",
            _make_which_stub({"ffmpeg": "/opt/homebrew/bin/ffmpeg"}),
        )
        return str(fake_transkun)

    @pytest.mark.parametrize("ext", [".wav", ".mp3", ".flac", ".m4a", ".WAV"])
    def test_supported_extensions_invoke_transkun_with_cpu_default(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        ext: str,
    ) -> None:
        transkun_bin = self._setup_fake_tools(tmp_path, monkeypatch)
        audio = tmp_path / f"bwv846{ext}"
        audio.write_bytes(b"fake-audio-bytes")

        recorded_cmds: list[list[str]] = []

        def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
            recorded_cmds.append(cmd)
            Path(cmd[4]).write_bytes(b"MThd\x00\x00\x00\x06")
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

        monkeypatch.setattr(transcribe.subprocess, "run", fake_run)

        result = transcribe.transcribe_audio(audio)

        assert isinstance(result, TranscriptionResult)
        assert result.audio_path == audio
        assert result.cached is False
        assert result.device == "cpu"
        assert result.draft_midi_path.parent == tmp_path / ".wtc_cache"
        assert result.draft_midi_path.suffix == ".mid"
        assert result.draft_midi_path.is_file()
        assert recorded_cmds == [
            [transkun_bin, "--device", "cpu", str(audio), str(result.draft_midi_path)]
        ]

    def test_custom_device_and_custom_cache_dir(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        transkun_bin = self._setup_fake_tools(tmp_path, monkeypatch)
        audio = tmp_path / "Bach Prelude (1).flac"
        audio.write_bytes(b"flac-bytes")
        custom_cache = tmp_path / "custom_cache"

        mock_run = MagicMock(
            side_effect=lambda cmd, **kwargs: (
                Path(cmd[4]).write_bytes(b"MIDI"),
                subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr=""),
            )[1]
        )
        monkeypatch.setattr(transcribe.subprocess, "run", mock_run)

        result = transcribe.transcribe_audio(audio, cache_dir=custom_cache, device="cuda")

        assert result.cached is False
        assert result.device == "cuda"
        assert result.draft_midi_path.parent == custom_cache
        assert result.draft_midi_path.name.startswith("Bach_Prelude_1_")
        called_cmd = mock_run.call_args.args[0]
        assert called_cmd == [
            transkun_bin,
            "--device",
            "cuda",
            str(audio),
            str(result.draft_midi_path),
        ]

    def test_cache_hit_skips_transkun_and_external_checks(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        self._setup_fake_tools(tmp_path, monkeypatch)
        audio = tmp_path / "bwv846.wav"
        audio.write_bytes(b"deterministic-audio")

        calls = 0

        def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
            nonlocal calls
            calls += 1
            Path(cmd[4]).write_bytes(b"MThd-cached")
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

        monkeypatch.setattr(transcribe.subprocess, "run", fake_run)

        first = transcribe.transcribe_audio(audio)
        assert first.cached is False
        assert calls == 1

        # Even if ffmpeg / transkun disappear later, cached hits succeed without running them.
        monkeypatch.setattr(transcribe.shutil, "which", _make_which_stub({}))
        monkeypatch.setattr(
            transcribe.subprocess,
            "run",
            MagicMock(
                side_effect=AssertionError("subprocess.run should not be called on cache hit")
            ),
        )

        second = transcribe.transcribe_audio(audio)
        assert second.cached is True
        assert second.draft_midi_path == first.draft_midi_path
        assert second.audio_path == audio
        assert second.device == "cpu"

    def test_force_true_bypasses_cache(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        self._setup_fake_tools(tmp_path, monkeypatch)
        audio = tmp_path / "bwv846.mp3"
        audio.write_bytes(b"mp3-bytes")

        calls = 0

        def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
            nonlocal calls
            calls += 1
            Path(cmd[4]).write_bytes(f"run-{calls}".encode())
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

        monkeypatch.setattr(transcribe.subprocess, "run", fake_run)

        first = transcribe.transcribe_audio(audio)
        second = transcribe.transcribe_audio(audio, force=True)

        assert first.cached is False
        assert second.cached is False
        assert second.draft_midi_path == first.draft_midi_path
        assert calls == 2
        assert second.draft_midi_path.read_bytes() == b"run-2"

    def test_content_change_produces_distinct_cache_path(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        self._setup_fake_tools(tmp_path, monkeypatch)
        audio = tmp_path / "bwv846.wav"
        audio.write_bytes(b"version-1")

        calls = 0

        def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
            nonlocal calls
            calls += 1
            Path(cmd[4]).write_bytes(b"MThd")
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

        monkeypatch.setattr(transcribe.subprocess, "run", fake_run)

        first = transcribe.transcribe_audio(audio)
        audio.write_bytes(b"version-2")
        second = transcribe.transcribe_audio(audio)

        assert first.draft_midi_path != second.draft_midi_path
        assert second.cached is False
        assert calls == 2

    def test_distinct_directories_with_same_filename_do_not_collide(
        self,
        tmp_path: Path,
    ) -> None:
        dir_a = tmp_path / "a"
        dir_b = tmp_path / "b"
        shared_cache = tmp_path / "shared_cache"
        dir_a.mkdir()
        dir_b.mkdir()

        file_a = dir_a / "prelude.wav"
        file_b = dir_b / "prelude.wav"
        file_a.write_bytes(b"recording-a")
        file_b.write_bytes(b"recording-b")

        assert transcribe.compute_cache_path(file_a, shared_cache) != transcribe.compute_cache_path(
            file_b, shared_cache
        )

    def test_ffmpeg_missing_aborts_before_subprocess(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        self._setup_fake_tools(tmp_path, monkeypatch)
        monkeypatch.setattr(transcribe.shutil, "which", _make_which_stub({"ffmpeg": None}))
        mock_run = MagicMock()
        monkeypatch.setattr(transcribe.subprocess, "run", mock_run)

        audio = tmp_path / "bwv846.m4a"
        audio.write_bytes(b"m4a-data")

        with pytest.raises(RuntimeError, match="brew install ffmpeg"):
            transcribe.transcribe_audio(audio)

        mock_run.assert_not_called()

    def test_called_process_error_raises_friendly_runtime_error(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        self._setup_fake_tools(tmp_path, monkeypatch)
        audio = tmp_path / "corrupt.wav"
        audio.write_bytes(b"not-valid-audio")

        def failing_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
            # Simulate a partial empty output left behind before crash.
            Path(cmd[4]).write_bytes(b"")
            raise subprocess.CalledProcessError(
                returncode=2,
                cmd=cmd,
                stderr="pydub.exceptions.CouldntDecodeError: invalid riff header",
            )

        monkeypatch.setattr(transcribe.subprocess, "run", failing_run)

        with pytest.raises(RuntimeError, match="exit code 2.*CouldntDecodeError"):
            transcribe.transcribe_audio(audio)

        expected_cache = transcribe.compute_cache_path(audio)
        assert not expected_cache.exists()

    def test_nonzero_completed_process_raises_friendly_runtime_error(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        self._setup_fake_tools(tmp_path, monkeypatch)
        audio = tmp_path / "broken.mp3"
        audio.write_bytes(b"bad-mp3")

        monkeypatch.setattr(
            transcribe.subprocess,
            "run",
            MagicMock(
                return_value=subprocess.CompletedProcess(
                    args=["transkun"],
                    returncode=1,
                    stdout="",
                    stderr="decode failure",
                )
            ),
        )

        with pytest.raises(RuntimeError, match="exit code 1.*decode failure"):
            transcribe.transcribe_audio(audio)

    def test_oserror_invoking_transkun_raises_friendly_runtime_error(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        self._setup_fake_tools(tmp_path, monkeypatch)
        audio = tmp_path / "bwv846.wav"
        audio.write_bytes(b"audio")

        monkeypatch.setattr(
            transcribe.subprocess,
            "run",
            MagicMock(side_effect=PermissionError("Permission denied")),
        )

        with pytest.raises(RuntimeError, match="Failed to invoke transkun executable"):
            transcribe.transcribe_audio(audio)

    def test_error_output_decodes_bytes_and_truncates_long_stderr(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        self._setup_fake_tools(tmp_path, monkeypatch)
        audio = tmp_path / "...wav"
        audio.write_bytes(b"audio")

        cache_path = transcribe.compute_cache_path(audio)
        assert cache_path.name.startswith("audio_")

        long_stderr = b"prefix-" + (b"x" * 1000) + b"-ROOT_CAUSE"
        monkeypatch.setattr(
            transcribe.subprocess,
            "run",
            MagicMock(
                side_effect=subprocess.CalledProcessError(
                    returncode=3,
                    cmd=["transkun"],
                    stderr=long_stderr,
                )
            ),
        )

        with pytest.raises(RuntimeError, match=r"\.\.\..*ROOT_CAUSE") as exc_info:
            transcribe.transcribe_audio(audio)

        assert "prefix-" not in str(exc_info.value)
