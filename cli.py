"""Command-line entrypoint for running the Image-to-Audio pipeline."""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import replace
from pathlib import Path

from PIL import Image

from core.config import GenerationConfig, load_settings
from pipeline import ImageToAudioPipeline, StageEvent, StageStatus


def _build_parser(defaults: GenerationConfig) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate realistic ambient audio from an input image.",
    )
    parser.add_argument("--image", required=True, help="Path to the input image file.")
    parser.add_argument(
        "--duration",
        type=float,
        default=defaults.duration_s,
        help=f"Audio duration in seconds (default: {defaults.duration_s}).",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=defaults.num_inference_steps,
        help=f"Stable Audio diffusion steps (default: {defaults.num_inference_steps}).",
    )
    parser.add_argument(
        "--guidance-scale",
        type=float,
        default=defaults.guidance_scale,
        help=f"Classifier-free guidance scale (default: {defaults.guidance_scale}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=defaults.seed,
        help=f"Random seed for deterministic generation (default: {defaults.seed}).",
    )
    parser.add_argument(
        "--negative",
        default=None,
        help="Additional negative prompt terms appended to built-in quality guards.",
    )
    parser.add_argument(
        "--override-negative",
        action="store_true",
        help="Replace built-in negative prompt entirely with --negative.",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs",
        help="Directory where the generated WAV file is saved (default: outputs).",
    )
    parser.add_argument(
        "--keep-loaded",
        action="store_true",
        help="Keep models resident in GPU memory between stages (requires higher VRAM).",
    )
    parser.add_argument(
        "--log-level",
        default="WARNING",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity level (default: WARNING).",
    )
    return parser


def _print_stage_event(event: StageEvent) -> None:
    if event.status == StageStatus.RUNNING:
        print(f"[{event.stage.value}] running...")
    elif event.status == StageStatus.COMPLETED and event.elapsed_s is not None:
        print(f"[{event.stage.value}] done in {event.elapsed_s:.2f}s")


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments, execute the pipeline, and print results."""
    settings = load_settings()
    parser = _build_parser(settings.defaults)
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    image_path = Path(args.image)
    if not image_path.is_file():
        print(f"Error: input image not found: {image_path}", file=sys.stderr)
        return 1

    if args.keep_loaded:
        settings = replace(settings, unload_models_between_stages=False)

    gen_config = GenerationConfig(
        duration_s=args.duration,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance_scale,
        seed=args.seed,
        negative_prompt=args.negative,
    )

    with Image.open(image_path) as raw_image:
        rgb_image = raw_image.convert("RGB")

    pipeline = ImageToAudioPipeline(settings)
    result = pipeline.run(
        image=rgb_image,
        output_dir=Path(args.output_dir),
        config=gen_config,
        override_negative_defaults=args.override_negative,
        on_stage_update=_print_stage_event,
    )

    print("\nScene caption:")
    print(result.caption)
    print("\nAudio prompt:")
    print(result.audio_prompt)
    print(f"\nSaved audio: {result.audio_path} ({result.sample_rate} Hz)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
