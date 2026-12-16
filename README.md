# wtc-expressive-midi

Score-informed expressive MIDI extraction and refinement pipeline for J.S. Bach's *The Well-Tempered Clavier* (WTC), starting with **Prelude No. 1 in C Major, BWV 846** (Milestone 1).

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
4. Run the pipeline on a solo piano recording:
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

## DAW Usage
Drag and drop the generated Type-1 `.mid` file onto a piano VST track (e.g., Pianoteq, Keyscape, Noire) in your DAW. In `fixed` mode, exact human millisecond onsets, note durations, calibrated velocities (`1–127`), and `CC64` sustain pedal events are preserved.

## License & Credits
- **Code:** MIT License (see `LICENSE`).
- **Urtext Scores & Reference Audio:** Public domain / CC0 (ASAP Dataset, Open Well-Tempered Clavier).
