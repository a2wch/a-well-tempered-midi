"""Thin CLI entrypoint (`wtc-match`) for the A-really-good-midi pipeline."""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import cast

from wtc_midi.types import ExportMode, PipelineConfig, VelocityCurveName

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser for `wtc-match`."""
    parser = argparse.ArgumentParser(
        prog="wtc-match",
        description=(
            "Extract score-locked, expressive DAW-ready MIDI from a solo piano recording "
            "of Bach's Well-Tempered Clavier."
        ),
    )
    parser.add_argument(
        "--audio",
        type=Path,
        required=True,
        help="Path to input piano recording (.wav, .mp3, .flac, .m4a).",
    )
    parser.add_argument(
        "--bwv",
        type=str,
        default="846-prelude",
        help="Canonical WTC piece identifier (default: 846-prelude).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output .mid file path (default: out/<audio_stem>_matched.mid).",
    )
    parser.add_argument(
        "--mode",
        choices=("fixed", "tempo_mapped"),
        default="fixed",
        help="MIDI export timing mode (default: fixed).",
    )
    parser.add_argument(
        "--vel-curve",
        choices=("linear", "soft", "hard", "pianoteq", "noire"),
        default="linear",
        help="VST velocity calibration curve preset (default: linear).",
    )
    parser.add_argument(
        "--vel-scale",
        type=float,
        default=1.0,
        help="Multiplicative velocity scaling factor (default: 1.0).",
    )
    parser.add_argument(
        "--vel-bias",
        type=float,
        default=0.0,
        help="Additive velocity bias applied after scaling (default: 0.0).",
    )
    parser.add_argument(
        "--expressivity",
        type=float,
        default=1.0,
        help="Dynamic expressivity interpolation factor around mean velocity (default: 1.0).",
    )
    parser.add_argument(
        "--no-auto-normalize",
        dest="auto_normalize",
        action="store_false",
        default=True,
        help="Disable formulaic VST auto-headroom velocity normalization.",
    )
    parser.add_argument(
        "--target-p95",
        type=float,
        default=112.0,
        help="Target 95th-percentile forte velocity for auto-headroom scaling (default: 112.0).",
    )
    parser.add_argument(
        "--headroom-ceiling",
        type=float,
        default=124.0,
        help="Peak velocity ceiling for auto-headroom scaling (default: 124.0).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Inference device for Transkun transcription (default: cpu).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        default=False,
        help="Re-run audio transcription even if a cached draft MIDI exists.",
    )
    parser.add_argument(
        "--score",
        type=Path,
        default=None,
        help="Optional explicit MusicXML score path overriding --bwv lookup.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `wtc-match`."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = build_parser()
    args = parser.parse_args(argv)

    from wtc_midi.pipeline import format_report, run_pipeline

    out_path = args.out if args.out is not None else Path("out") / f"{args.audio.stem}_matched.mid"
    config = PipelineConfig(
        audio_path=args.audio,
        out_path=out_path,
        bwv=args.bwv,
        mode=cast(ExportMode, args.mode),
        vel_curve=cast(VelocityCurveName, args.vel_curve),
        vel_scale=args.vel_scale,
        vel_bias=args.vel_bias,
        expressivity=args.expressivity,
        auto_normalize=args.auto_normalize,
        target_p95=args.target_p95,
        headroom_ceiling=args.headroom_ceiling,
        device=args.device,
        force=args.force,
        score_path=args.score,
    )

    try:
        report = run_pipeline(config)
    except (FileNotFoundError, ValueError, RuntimeError, NotImplementedError) as exc:
        logger.error("%s", exc)
        return 1

    print(format_report(report), file=sys.stdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
