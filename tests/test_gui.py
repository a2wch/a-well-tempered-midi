"""Unit and security tests for the barebones monochrome GUI (wtc_midi.gui)."""

from __future__ import annotations

import json
from http import HTTPStatus
from pathlib import Path

import pretty_midi
import pytest

from wtc_midi import gui
from wtc_midi.types import PipelineConfig, PipelineReport


def _write_synthetic_midi(path: Path) -> None:
    """Create a tiny deterministic MIDI file with two notes."""
    midi = pretty_midi.PrettyMIDI(initial_tempo=120.0)
    piano = pretty_midi.Instrument(program=0)
    piano.notes.append(pretty_midi.Note(velocity=48, pitch=60, start=0.0, end=0.5))
    piano.notes.append(pretty_midi.Note(velocity=96, pitch=64, start=0.5, end=1.0))
    midi.instruments.append(piano)
    midi.write(str(path))


class TestGuiServerSecurityAndStaticUI:
    """Tests for loopback binding, security headers, and static UI invariants."""

    def test_refuses_non_loopback_host(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="non-loopback"):
            gui.create_gui_server(host="0.0.0.0", port=0, work_dir=tmp_path)

    def test_serves_monochrome_helvetica_ui_with_security_headers(self, tmp_path: Path) -> None:
        app = gui.GuiApp(work_dir=tmp_path)
        resp = app.handle_get("/")
        body = resp.body.decode("utf-8")

        assert resp.status == HTTPStatus.OK
        assert "text/html" in resp.headers["Content-Type"]
        assert resp.headers["X-Content-Type-Options"] == "nosniff"
        assert resp.headers["X-Frame-Options"] == "DENY"
        assert resp.headers["Referrer-Policy"] == "no-referrer"
        assert "default-src 'self'" in resp.headers["Content-Security-Policy"]
        assert "Helvetica Neue" in body
        assert "font-weight: 300" in body
        assert "#ffffff" in body

    def test_health_endpoint(self, tmp_path: Path) -> None:
        app = gui.GuiApp(work_dir=tmp_path)
        resp = app.handle_get("/api/health")
        payload = json.loads(resp.body.decode("utf-8"))

        assert resp.status == HTTPStatus.OK
        assert payload == {"status": "ok"}


class TestGuiMatchAndDownloadApi:
    """Tests for /api/match upload validation, pipeline execution, and /api/download."""

    def test_match_and_download_roundtrip(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        def fake_run_pipeline(config: PipelineConfig) -> PipelineReport:
            assert config.audio_path.parent == tmp_path
            assert config.device == "cpu"
            _write_synthetic_midi(config.out_path)
            return PipelineReport(
                score_notes=2,
                matched_notes=2,
                match_rate=1.0,
                rescued_deletions=0,
                stripped_ghosts=0,
                vel_min=48,
                vel_mean=72.0,
                vel_max=96,
                output_path=config.out_path,
                draft_midi_path=tmp_path / "draft.mid",
                cached_transcription=False,
            )

        monkeypatch.setattr(gui, "run_pipeline", fake_run_pipeline)

        app = gui.GuiApp(work_dir=tmp_path)
        resp = app.handle_post(
            "/api/match",
            headers={"X-Filename": "../../evil/bwv846.wav"},
            body=b"fake-wav-bytes",
        )
        payload = json.loads(resp.body.decode("utf-8"))

        assert resp.status == HTTPStatus.OK
        assert payload["filename"] == "bwv846_matched.mid"
        assert payload["duration_sec"] == 1.0
        assert len(payload["notes"]) == 2
        assert payload["notes"][0]["pitch"] == 60
        assert payload["notes"][1]["velocity"] == 96
        assert payload["report"]["match_rate"] == 1.0

        dl_resp = app.handle_get(payload["download_url"])
        assert dl_resp.status == HTTPStatus.OK
        assert dl_resp.headers["Content-Type"] == "audio/midi"
        assert 'filename="bwv846_matched.mid"' in dl_resp.headers["Content-Disposition"]
        assert dl_resp.body.startswith(b"MThd")
        assert not list(tmp_path.glob("*.wav"))

    def test_rejects_unsupported_extension(self, tmp_path: Path) -> None:
        app = gui.GuiApp(work_dir=tmp_path)
        resp = app.handle_post(
            "/api/match",
            headers={"X-Filename": "notes.txt"},
            body=b"plain-text",
        )
        payload = json.loads(resp.body.decode("utf-8"))

        assert resp.status == HTTPStatus.BAD_REQUEST
        assert "Unsupported audio format" in payload["error"]

    def test_rejects_oversized_upload(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(gui, "MAX_UPLOAD_BYTES", 8)
        app = gui.GuiApp(work_dir=tmp_path)
        resp = app.handle_post(
            "/api/match",
            headers={"X-Filename": "big.wav"},
            body=b"0123456789",
        )

        assert resp.status == HTTPStatus.REQUEST_ENTITY_TOO_LARGE

    def test_rejects_empty_upload(self, tmp_path: Path) -> None:
        app = gui.GuiApp(work_dir=tmp_path)
        resp = app.handle_post(
            "/api/match",
            headers={"X-Filename": "empty.wav"},
            body=b"",
        )

        assert resp.status == HTTPStatus.BAD_REQUEST

    def test_unknown_or_traversal_download_token_returns_404(self, tmp_path: Path) -> None:
        app = gui.GuiApp(work_dir=tmp_path)
        resp = app.handle_get("/api/download/../../etc/passwd")

        assert resp.status == HTTPStatus.NOT_FOUND

    def test_pipeline_error_returns_422(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        def failing_pipeline(config: PipelineConfig) -> PipelineReport:
            raise RuntimeError("ffmpeg not found")

        monkeypatch.setattr(gui, "run_pipeline", failing_pipeline)

        app = gui.GuiApp(work_dir=tmp_path)
        resp = app.handle_post(
            "/api/match",
            headers={"X-Filename": "bwv846.mp3"},
            body=b"audio-bytes",
        )
        payload = json.loads(resp.body.decode("utf-8"))

        assert resp.status == HTTPStatus.UNPROCESSABLE_ENTITY
        assert "ffmpeg not found" in payload["error"]
        assert not list(tmp_path.glob("*.mp3"))

    def test_lru_eviction_removes_old_download_file(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(gui, "_MAX_CACHED_DOWNLOADS", 2)
        app = gui.GuiApp(work_dir=tmp_path)

        paths = [tmp_path / f"out_{i}.mid" for i in range(3)]
        for path in paths:
            _write_synthetic_midi(path)

        tok0 = app.register_download(paths[0], "first.mid")
        tok1 = app.register_download(paths[1], "second.mid")
        tok2 = app.register_download(paths[2], "third.mid")

        assert app.handle_get(f"/api/download/{tok0}").status == HTTPStatus.NOT_FOUND
        assert not paths[0].exists()
        assert app.handle_get(f"/api/download/{tok1}").status == HTTPStatus.OK
        assert app.handle_get(f"/api/download/{tok2}").status == HTTPStatus.OK
        assert paths[1].exists()
        assert paths[2].exists()
