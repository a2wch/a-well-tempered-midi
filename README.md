# a-well-tempered-midi

[![CI](https://github.com/a2wch/a-well-tempered-midi/actions/workflows/ci.yml/badge.svg)](https://github.com/a2wch/a-well-tempered-midi/actions/workflows/ci.yml)

> *A play on J.S. Bach’s* **The Well-Tempered Clavier** (*Das wohltemperierte Klavier*) — *just as Bach balanced the keyboard so every key could sing cleanly in harmony, this pipeline balances real piano recordings into clean, expressive, "well-tempered" MIDI.*

## Why This Exists

Standard classical MIDI files rarely sound human:
- **Score-exported / stock MIDIs** typically assign **flat, uniform velocities** (every note struck at the same loudness) on a rigid grid.
- **Raw audio-to-MIDI (AMT) transcribers** capture expressive timing and per-note velocity estimates, but on real-world recordings they frequently **compress dynamic range toward the middle**, leave overall loudness under-scaled, **drop quiet inner voices** masked by overtones, and **hallucinate ghost notes**.

**`a-well-tempered-midi`** solves this by locking transcriptions to public-domain **Urtext scores** so pitch accuracy is guaranteed—freeing the pipeline to focus on what makes a performance sound alive: **velocity dynamics, micro-timing (rubato), articulation, and sustain pedal (`CC64`)**.

### How It Improves the MIDI
- **Available now (`v0.1`):** Runs neural piano transcription (**Transkun v2**) aligned note-for-note to the Urtext score via **Partitura + Parangonar** (stripping ghost overtones and rescuing missed notes), preserves human micro-timing and `CC64` pedaling, and applies **formulaic auto-headroom velocity normalization** so quiet recordings reach healthy DAW levels without clipping at `127`.
- **In progress (ML Refiner roadmap):** A lightweight, **score-informed PyTorch velocity & timing refiner** (trained on Disklavier ground truth) to restore full *pp*–*ff* dynamic contrast and contrapuntal voice balance lost in compressed or live recordings.

The result is a clean, drag-and-drop Type-1 `.mid` file matched to a real pianist's recording, ready for virtual pianos (Pianoteq, Keyscape, Noire, etc.) in any DAW—starting with **Prelude No. 1 in C Major, BWV 846**.

*Python import package: `wtc_midi`.*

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
Launch the minimal loopback-only browser interface to upload an audio file, inspect the alignment report, and download the generated `.mid`:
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
