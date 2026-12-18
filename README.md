# A-really-good-midi

Score-informed expressive MIDI extraction and refinement pipeline for J.S. Bach's *The Well-Tempered Clavier* (WTC), starting with **Prelude No. 1 in C Major, BWV 846** (Milestone 1). The Python import package is `wtc_midi`.

## macOS (Apple Silicon) Quickstart

1. Install `ffmpeg` via Homebrew if not already present:
   ```bash
   brew install ffmpeg
   ```
2. Create and activate a Python 3.10–3.12 virtual environment:
   ```bash
   uv venv --python python3.12 .venv
   source .venv/bin/activate
   uv pip install -e ".[dev]"
   ```
3. Fetch the canonical public-domain BWV 846 Urtext MusicXML score:
   ```bash
   python data/scripts/fetch_bwv846_score.py
   ```

## Usage

### Local Web GUI (`wtc-gui`)
Launch the minimal loopback-only browser interface (`127.0.0.1:8000` by default) to upload an audio file, inspect the alignment report, and download the generated `.mid`:
```bash
wtc-gui
```
Pass `--port`, `--bwv`, or `--device` to customize defaults. Raw uploaded audio files are removed after processing and only the last 32 generated `.mid` downloads are retained in temporary storage.

### CLI (`wtc-match`)
```bash
wtc-match \
  --audio data/audio/bwv846_ishizaka.mp3 \
  --bwv 846-prelude \
  --out out/bwv846_matched.mid \
  --mode fixed \
  --vel-curve linear \
  --vel-scale 1.0 \
  --vel-bias 0 \
  --device cpu
```

## Milestone 1 Verified Benchmark (Live BWV 846 Recording)
Tested on a `2m 14.64s` applause-trimmed live concert recording on Apple Silicon CPU:
- **Runtime:** `32.6 s` end-to-end (`--device cpu`)
- **Score alignment:** `547 / 549` notes matched (`99.6%`), `2` deletions rescued, `3` ghost insertions stripped (`0` wrong pitches)
- **Velocity range (`1–127`):** `min=26`, `mean=62.7`, `max=98`
- **Sustain pedal:** `94` `CC64` events preserved

## DAW Usage
Drag and drop the generated Type-1 `.mid` file onto a piano VST track (e.g., Pianoteq, Keyscape, Noire) in your DAW. In `fixed` mode, exact human millisecond onsets, note durations, calibrated velocities (`1–127`), and `CC64` sustain pedal events are preserved.

## Development & Verification
```bash
MPLCONFIGDIR=/tmp/matplotlib pytest -v
ruff check src tests data/scripts
```

## License & Credits
- **Code:** MIT License (see `LICENSE`).
- **Urtext Scores & Reference Audio:** Public domain / CC0 (ASAP Dataset, Open Well-Tempered Clavier).
