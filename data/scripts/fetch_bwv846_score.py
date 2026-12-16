"""Fetch and verify the canonical 35-bar BWV 846 Urtext MusicXML from ASAP Dataset."""

from __future__ import annotations

import argparse
import urllib.error
import urllib.request
from pathlib import Path

import partitura

ASAP_BWV846_URLS: tuple[str, ...] = (
    "https://raw.githubusercontent.com/fosfrancesco/asap-dataset/master/Bach/Prelude/bwv_846/xml_score.musicxml",
    "https://raw.githubusercontent.com/fosfrancesco/asap-dataset/main/Bach/Prelude/bwv_846/xml_score.musicxml",
)

DEFAULT_OUT_PATH = (
    Path(__file__).resolve().parents[1] / "scores" / "bwv846_prelude.musicxml"
)


def download_bwv846_score(out_path: Path = DEFAULT_OUT_PATH, force: bool = False) -> Path:
    """Download the ASAP BWV 846 Urtext MusicXML if needed and verify it with partitura."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if force or not out_path.exists():
        last_error: Exception | None = None
        for url in ASAP_BWV846_URLS:
            try:
                urllib.request.urlretrieve(url, out_path)
                break
            except urllib.error.URLError as exc:
                last_error = exc
        else:
            raise RuntimeError(
                f"Failed to download BWV 846 MusicXML from ASAP URLs: {last_error}"
            )

    score = partitura.load_musicxml(str(out_path))
    part = score.parts[0]
    measures = list(part.iter_all(partitura.score.Measure))
    note_array = score.note_array()
    measure_count = len(measures)
    note_count = len(note_array)

    if measure_count != 35:
        raise ValueError(
            f"Expected canonical 35-bar Urtext for BWV 846, found {measure_count} measures."
        )
    if note_count == 0:
        raise ValueError("Parsed BWV 846 MusicXML contains 0 notes.")

    print(
        f"Verified {out_path}: {measure_count} measures, {note_count} score notes."
    )
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    download_bwv846_score(out_path=args.out, force=args.force)


if __name__ == "__main__":
    main()
