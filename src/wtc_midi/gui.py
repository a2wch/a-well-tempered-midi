"""Minimal loopback-only HTTP bridge serving the barebones static GUI."""

from __future__ import annotations

import argparse
import json
import logging
import re
import secrets
import tempfile
import threading
import uuid
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

import pretty_midi

from wtc_midi.pipeline import run_pipeline
from wtc_midi.transcribe import SUPPORTED_AUDIO_EXTENSIONS
from wtc_midi.types import PipelineConfig

__all__ = [
    "DEFAULT_HOST",
    "DEFAULT_PORT",
    "MAX_UPLOAD_BYTES",
    "GuiApp",
    "HttpResponse",
    "create_gui_server",
    "extract_midi_notes",
    "main",
]

logger = logging.getLogger(__name__)

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000
MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MiB upload cap
_MAX_CACHED_DOWNLOADS = 32
_UI_INDEX_PATH = Path(__file__).resolve().parent / "ui" / "index.html"
_SAFE_STEM_RE = re.compile(r"[^A-Za-z0-9._-]+")
_SECURITY_HEADERS: dict[str, str] = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-store",
    "Content-Security-Policy": (
        "default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'"
    ),
}


@dataclass(slots=True)
class HttpResponse:
    """Transport-agnostic HTTP response emitted by :class:`GuiApp`."""

    status: HTTPStatus
    headers: dict[str, str]
    body: bytes


def _sanitize_download_name(raw_name: str) -> str:
    """Derive a safe ASCII `.mid` download filename from an untrusted upload name."""
    stem = Path(raw_name).stem
    safe_stem = _SAFE_STEM_RE.sub("_", stem).strip("._") or "wtc_output"
    return f"{safe_stem}_matched.mid"


def extract_midi_notes(midi_path: Path) -> tuple[list[dict[str, float | int]], float]:
    """Extract sorted note events and total duration (seconds) from a MIDI file."""
    midi = pretty_midi.PrettyMIDI(str(midi_path))
    notes: list[dict[str, float | int]] = []
    for instrument in midi.instruments:
        for note in instrument.notes:
            notes.append(
                {
                    "pitch": int(note.pitch),
                    "start": round(float(note.start), 4),
                    "end": round(float(note.end), 4),
                    "velocity": int(note.velocity),
                }
            )
    notes.sort(key=lambda item: (item["start"], item["pitch"]))
    duration_sec = max((float(item["end"]) for item in notes), default=0.0)
    return notes, round(duration_sec, 4)


class GuiApp:
    """Transport-agnostic application controller for the barebones monochrome GUI."""

    def __init__(
        self,
        *,
        work_dir: Path,
        bwv: str = "846-prelude",
        device: str = "cpu",
        ui_index_path: Path = _UI_INDEX_PATH,
    ) -> None:
        self.work_dir = work_dir
        self.bwv = bwv
        self.device = device
        self.ui_index_path = ui_index_path
        self.downloads: OrderedDict[str, tuple[Path, str]] = OrderedDict()
        self._downloads_lock = threading.Lock()

    def register_download(self, midi_path: Path, download_name: str) -> str:
        """Register a generated MIDI file under an unguessable download token."""
        token = secrets.token_urlsafe(16)
        evicted_paths: list[Path] = []
        with self._downloads_lock:
            self.downloads[token] = (midi_path, download_name)
            while len(self.downloads) > _MAX_CACHED_DOWNLOADS:
                _, (old_path, _) = self.downloads.popitem(last=False)
                evicted_paths.append(old_path)
        for old_path in evicted_paths:
            old_path.unlink(missing_ok=True)
        return token

    @staticmethod
    def _json_response(status: HTTPStatus, payload: dict[str, Any]) -> HttpResponse:
        body = json.dumps(payload).encode("utf-8")
        headers = {
            **_SECURITY_HEADERS,
            "Content-Type": "application/json; charset=utf-8",
            "Content-Length": str(len(body)),
        }
        return HttpResponse(status=status, headers=headers, body=body)

    def handle_get(self, raw_path: str) -> HttpResponse:
        """Route GET requests for the static UI, health check, and tokenized MIDI downloads."""
        path = urlparse(raw_path).path

        if path in ("/", "/index.html"):
            if not self.ui_index_path.is_file():
                return self._json_response(HTTPStatus.NOT_FOUND, {"error": "UI asset not found."})
            html_bytes = self.ui_index_path.read_bytes()
            headers = {
                **_SECURITY_HEADERS,
                "Content-Type": "text/html; charset=utf-8",
                "Content-Length": str(len(html_bytes)),
            }
            return HttpResponse(status=HTTPStatus.OK, headers=headers, body=html_bytes)

        if path == "/api/health":
            return self._json_response(HTTPStatus.OK, {"status": "ok"})

        if path.startswith("/api/download/"):
            token = path.removeprefix("/api/download/")
            with self._downloads_lock:
                entry = self.downloads.get(token)
            if entry is None:
                return self._json_response(HTTPStatus.NOT_FOUND, {"error": "Download not found."})
            midi_path, download_name = entry
            if not midi_path.is_file():
                return self._json_response(
                    HTTPStatus.NOT_FOUND,
                    {"error": "MIDI artifact expired."},
                )
            data = midi_path.read_bytes()
            headers = {
                **_SECURITY_HEADERS,
                "Content-Type": "audio/midi",
                "Content-Disposition": f'attachment; filename="{download_name}"',
                "Content-Length": str(len(data)),
            }
            return HttpResponse(status=HTTPStatus.OK, headers=headers, body=data)

        return self._json_response(HTTPStatus.NOT_FOUND, {"error": "Not found."})

    def handle_post(
        self,
        raw_path: str,
        headers: Mapping[str, str],
        body: bytes,
        *,
        declared_length: int | None = None,
    ) -> HttpResponse:
        """Route POST /api/match audio uploads through `run_pipeline`."""
        path = urlparse(raw_path).path
        if path != "/api/match":
            return self._json_response(HTTPStatus.NOT_FOUND, {"error": "Not found."})

        content_length = declared_length if declared_length is not None else len(body)
        if content_length <= 0:
            return self._json_response(HTTPStatus.BAD_REQUEST, {"error": "Uploaded file is empty."})

        if content_length > MAX_UPLOAD_BYTES or len(body) > MAX_UPLOAD_BYTES:
            return self._json_response(
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                {"error": f"File exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit."},
            )

        lower_headers = {k.lower(): v for k, v in headers.items()}
        raw_name = unquote(lower_headers.get("x-filename", "upload.wav"))
        safe_basename = Path(raw_name).name
        suffix = Path(safe_basename).suffix.lower()
        if suffix not in SUPPORTED_AUDIO_EXTENSIONS:
            supported = ", ".join(sorted(SUPPORTED_AUDIO_EXTENSIONS))
            return self._json_response(
                HTTPStatus.BAD_REQUEST,
                {"error": f"Unsupported audio format '{suffix or '<none>'}'. Use: {supported}."},
            )

        self.work_dir.mkdir(parents=True, exist_ok=True)
        run_id = uuid.uuid4().hex
        upload_path = self.work_dir / f"{run_id}{suffix}"
        out_midi_path = self.work_dir / f"{run_id}_matched.mid"
        cache_dir = self.work_dir / ".wtc_cache"
        upload_path.write_bytes(body)

        config = PipelineConfig(
            audio_path=upload_path,
            out_path=out_midi_path,
            bwv=self.bwv,
            device=self.device,
            cache_dir=cache_dir,
        )

        try:
            report = run_pipeline(config)
            notes, duration_sec = extract_midi_notes(report.output_path)
        except (FileNotFoundError, ValueError, RuntimeError) as exc:
            return self._json_response(HTTPStatus.UNPROCESSABLE_ENTITY, {"error": str(exc)})
        except Exception:  # pragma: no cover - defensive fallback
            logger.exception("Unexpected error during GUI pipeline run")
            return self._json_response(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {"error": "Internal pipeline error. Check server logs."},
            )
        finally:
            upload_path.unlink(missing_ok=True)

        download_name = _sanitize_download_name(safe_basename)
        token = self.register_download(report.output_path, download_name)
        return self._json_response(
            HTTPStatus.OK,
            {
                "filename": download_name,
                "download_url": f"/api/download/{token}",
                "duration_sec": duration_sec,
                "notes": notes,
                "report": {
                    "score_notes": report.score_notes,
                    "matched_notes": report.matched_notes,
                    "match_rate": report.match_rate,
                    "rescued_deletions": report.rescued_deletions,
                    "stripped_ghosts": report.stripped_ghosts,
                    "vel_min": report.vel_min,
                    "vel_mean": report.vel_mean,
                    "vel_max": report.vel_max,
                    "applied_vel_scale": round(report.applied_vel_scale, 4),
                    "cached_transcription": report.cached_transcription,
                    "schwencke_warning": report.schwencke_warning,
                },
            },
        )


class _GuiServer(ThreadingHTTPServer):
    """Loopback HTTP server delegating all requests to :class:`GuiApp`."""

    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_cls: type[BaseHTTPRequestHandler],
        *,
        app: GuiApp,
    ) -> None:
        super().__init__(server_address, handler_cls)
        self.app = app


class _GuiRequestHandler(BaseHTTPRequestHandler):
    """Thin stdlib HTTP transport adapter around :class:`GuiApp`."""

    server: _GuiServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        logger.debug("%s - %s", self.address_string(), format % args)

    def _write_response(self, response: HttpResponse) -> None:
        self.send_response(response.status)
        for key, value in response.headers.items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(response.body)

    def do_GET(self) -> None:  # noqa: N802
        self._write_response(self.server.app.handle_get(self.path))

    def do_POST(self) -> None:  # noqa: N802
        raw_length = self.headers.get("Content-Length")
        if raw_length is None:
            self._write_response(
                GuiApp._json_response(
                    HTTPStatus.LENGTH_REQUIRED,
                    {"error": "Content-Length is required."},
                )
            )
            return

        try:
            content_length = int(raw_length)
        except ValueError:
            self._write_response(
                GuiApp._json_response(
                    HTTPStatus.BAD_REQUEST,
                    {"error": "Invalid Content-Length header."},
                )
            )
            return

        if content_length > MAX_UPLOAD_BYTES:
            self._write_response(
                GuiApp._json_response(
                    HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                    {"error": f"File exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit."},
                )
            )
            return

        body = self.rfile.read(max(0, content_length))
        headers = {k: v for k, v in self.headers.items()}
        self._write_response(
            self.server.app.handle_post(
                self.path,
                headers,
                body,
                declared_length=content_length,
            )
        )


def create_gui_server(
    *,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    work_dir: Path,
    bwv: str = "846-prelude",
    device: str = "cpu",
) -> _GuiServer:
    """Create a loopback-only HTTP server wired to the barebones GUI."""
    if host not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError(
            f"Refusing to bind GUI server to non-loopback host {host!r}; "
            "use '127.0.0.1' or 'localhost'."
        )
    work_dir.mkdir(parents=True, exist_ok=True)
    app = GuiApp(work_dir=work_dir, bwv=bwv, device=device)
    return _GuiServer((host, port), _GuiRequestHandler, app=app)


def build_parser() -> argparse.ArgumentParser:
    """Construct CLI parser for `wtc-gui`."""
    parser = argparse.ArgumentParser(
        prog="wtc-gui",
        description="Launch the minimal local monochrome GUI for A-really-good-midi.",
    )
    parser.add_argument(
        "--host",
        default=DEFAULT_HOST,
        help="Loopback bind host (default: 127.0.0.1).",
    )
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="Port (default: 8000).")
    parser.add_argument("--bwv", default="846-prelude", help="Canonical WTC piece ID.")
    parser.add_argument("--device", default="cpu", help="Transkun device (default: cpu).")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `wtc-gui`."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = build_parser().parse_args(argv)

    with tempfile.TemporaryDirectory(prefix="wtc_gui_") as tmp_dir:
        server = create_gui_server(
            host=args.host,
            port=args.port,
            work_dir=Path(tmp_dir),
            bwv=args.bwv,
            device=args.device,
        )
        bound_host, bound_port = server.server_address[:2]
        logger.info("wtc-gui running at http://%s:%d (Ctrl+C to stop)", bound_host, bound_port)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            logger.info("Shutting down wtc-gui.")
        finally:
            server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
