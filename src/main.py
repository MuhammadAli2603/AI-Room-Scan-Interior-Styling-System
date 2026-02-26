"""
AI Room Scan & Interior Styling System — CLI entry point.

Usage examples:

    # Generic mode (pre-defined style)
    python -m src.main --input ./data/samples --mode generic --style modern

    # Prompt mode (custom text prompt)
    python -m src.main --input ./data/samples --mode prompt \
        --prompt "Scandinavian living room with wood accents"

    # Auto mode (room analysed automatically)
    python -m src.main --input ./data/samples/room.mp4 --mode auto

Run ``python -m src.main --help`` for the full option list.

References:
    SDD Section 4.3 (CLI design)
    PRD FR-1.x / FR-2.x (input requirements)
    PRD Section 10 (deliverables)
"""

import argparse
import sys

from dotenv import load_dotenv

from src.config.constants import (
    DEFAULT_GUIDANCE_SCALE,
    DEFAULT_NUM_INFERENCE_STEPS,
    VALID_MODES,
    VALID_STYLES,
)
from src.config.settings import Config
from src.models.api_client import HuggingFaceAPIClient
from src.pipeline.exceptions import InputValidationError, PipelineExecutionError
from src.pipeline.orchestrator import PipelineOrchestrator
from src.steps.step1_input_processing import InputProcessor
from src.steps.step2_depth_estimation import DepthEstimator
from src.steps.step3_object_detection import ObjectDetector
from src.steps.step4_segmentation import Segmenter
from src.steps.step5_scene_understanding import SceneAnalyzer
from src.steps.step6_prompt_generation import PromptGenerator
from src.steps.step7_image_generation import ImageGenerator
from src.steps.step8_video_generation import VideoGenerator
from src.utils.logger import setup_logger
from src.utils.output_manager import OutputManager

# ── Argument parsing ───────────────────────────────────────────────────────


def parse_args(argv=None) -> argparse.Namespace:
    """
    Parse and return command-line arguments.

    Args:
        argv: Argument list (defaults to sys.argv[1:]).

    Returns:
        Parsed argparse.Namespace.
    """
    parser = argparse.ArgumentParser(
        prog="ai-room-styler",
        description=(
            "AI Room Scan & Interior Styling System — "
            "transform room photos/videos into styled interior designs."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python -m src.main --input ./data/samples --mode generic --style luxury
  python -m src.main --input room.mp4 --mode prompt --prompt "Japandi bedroom"
  python -m src.main --input ./data/samples --mode auto --save-intermediate
        """,
    )

    # ── Required ──────────────────────────────────────────────────────────
    parser.add_argument(
        "--input",
        required=True,
        metavar="PATH",
        help="Path to an input video file or a directory of 3-6 room images.",
    )
    parser.add_argument(
        "--mode",
        required=True,
        choices=list(VALID_MODES),
        help=(
            "Styling mode: "
            "'generic' uses a pre-defined style template; "
            "'prompt' uses your --prompt text; "
            "'auto' analyses the room automatically."
        ),
    )

    # ── Styling ───────────────────────────────────────────────────────────
    parser.add_argument(
        "--style",
        default="modern",
        choices=list(VALID_STYLES),
        help="Style template for generic mode (default: modern).",
    )
    parser.add_argument(
        "--prompt",
        default="",
        metavar="TEXT",
        help="Custom prompt text for prompt mode (required when --mode prompt).",
    )

    # ── Output ────────────────────────────────────────────────────────────
    parser.add_argument(
        "--output",
        default="./outputs",
        metavar="DIR",
        help="Output directory (default: ./outputs).",
    )
    parser.add_argument(
        "--save-intermediate",
        action="store_true",
        help="Save intermediate results (frames, depth maps, detections).",
    )

    # ── Generation parameters ─────────────────────────────────────────────
    parser.add_argument(
        "--guidance-scale",
        type=float,
        default=DEFAULT_GUIDANCE_SCALE,
        metavar="FLOAT",
        help=f"SDXL guidance scale (default: {DEFAULT_GUIDANCE_SCALE}).",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=DEFAULT_NUM_INFERENCE_STEPS,
        metavar="INT",
        help=f"SDXL denoising steps (default: {DEFAULT_NUM_INFERENCE_STEPS}).",
    )

    # ── Logging ───────────────────────────────────────────────────────────
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity (default: INFO).",
    )

    return parser.parse_args(argv)


# ── Validation ────────────────────────────────────────────────────────────


def validate_args(args: argparse.Namespace) -> None:
    """
    Validate cross-argument constraints.

    Args:
        args: Parsed argument namespace.

    Raises:
        InputValidationError: On invalid argument combinations.
    """
    if args.mode == "prompt" and not args.prompt.strip():
        raise InputValidationError(
            "--prompt TEXT is required when --mode is 'prompt'. "
            'Example: --prompt "Scandinavian bedroom with warm lighting"'
        )
    if args.mode == "generic" and args.style not in VALID_STYLES:
        raise InputValidationError(
            f"--style must be one of {VALID_STYLES} for generic mode. "
            f"Got: '{args.style}'"
        )


# ── Pipeline assembly ─────────────────────────────────────────────────────


def build_pipeline(config: Config, logger) -> PipelineOrchestrator:
    """
    Create an orchestrator with all 8 steps registered in order.

    Args:
        config: Fully initialised Config.
        logger: Pipeline logger.

    Returns:
        PipelineOrchestrator ready to execute.
    """
    # Shared API client so both Step 4 and Step 7 reuse the same instance
    api_client = HuggingFaceAPIClient(config.hf_token)

    orchestrator = PipelineOrchestrator(config, logger)
    orchestrator.register_step(InputProcessor(config, logger))
    orchestrator.register_step(DepthEstimator(config, logger))
    orchestrator.register_step(ObjectDetector(config, logger))
    orchestrator.register_step(Segmenter(config, logger, api_client=api_client))
    orchestrator.register_step(SceneAnalyzer(config, logger))
    orchestrator.register_step(PromptGenerator(config, logger))
    orchestrator.register_step(ImageGenerator(config, logger, api_client=api_client))
    orchestrator.register_step(VideoGenerator(config, logger))
    return orchestrator


# ── Intermediate result saving ────────────────────────────────────────────


def _save_intermediate(context, config, logger) -> None:
    """
    Persist intermediate results from the context to disk.

    Called after the pipeline completes when --save-intermediate is set.
    """
    if not config.save_intermediate:
        return

    session_dir = context.get("session_dir", config.session_dir)
    if not session_dir:
        logger.warning("session_dir not set — skipping intermediate save.")
        return

    manager = OutputManager(session_dir)

    if context.has("frames"):
        manager.save_frames(context.get("frames"))
    if context.has("depth_maps"):
        manager.save_depth_maps(context.get("depth_maps"))
    if context.has("detections"):
        manager.save_detection_json(context.get("detections"))
    if context.has("generated_images"):
        manager.save_generated_images(
            context.get("generated_images"),
            style=config.style,
        )

    manager.save_metadata(
        {
            "style_mode": config.style_mode,
            "style": config.style,
            "input_path": config.input_path,
            "timing": context.timing,
            "metadata": context.metadata,
        }
    )
    logger.info("Intermediate results saved to: %s", session_dir)


# ── Main ──────────────────────────────────────────────────────────────────


def main(argv=None) -> int:
    """
    Entry point for the AI Room Styling pipeline.

    Args:
        argv: Argument list (defaults to sys.argv[1:]).

    Returns:
        Exit code (0 = success, 1 = error).
    """
    load_dotenv()

    # 1. Parse & validate arguments
    try:
        args = parse_args(argv)
        validate_args(args)
    except InputValidationError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    except SystemExit:
        # argparse already printed usage; propagate the exit
        raise

    # 2. Setup logger
    logger = setup_logger(
        name="ai_room_styler",
        level=args.log_level,
        output_dir=args.output,
    )
    logger.info("AI Room Scan & Interior Styling System starting...")

    # 3. Build config
    try:
        config = Config.from_args(args)
    except ValueError as exc:
        logger.error("Configuration error: %s", exc)
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    # 4. Build and execute pipeline
    try:
        orchestrator = build_pipeline(config, logger)
        context = orchestrator.execute(
            input_path=args.input,
            style_mode=args.mode,
            style=args.style,
            custom_prompt=args.prompt,
        )
    except InputValidationError as exc:
        logger.error("Input validation failed: %s", exc)
        print(f"[ERROR] Invalid input: {exc}", file=sys.stderr)
        return 1
    except PipelineExecutionError as exc:
        logger.error("Pipeline execution failed: %s", exc)
        print(f"[ERROR] Pipeline failed: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        logger.exception("Unexpected error: %s", exc)
        print(f"[ERROR] Unexpected error: {exc}", file=sys.stderr)
        return 1

    # 5. Save intermediate results
    _save_intermediate(context, config, logger)

    # 6. Print summary
    video_path = context.get("video_path", "N/A")
    session_dir = context.get("session_dir", config.session_dir)
    print()
    print("=" * 60)
    print("  PIPELINE COMPLETE")
    print(f"  Output video : {video_path}")
    print(f"  Session dir  : {session_dir}")
    print("=" * 60)

    return 0


if __name__ == "__main__":
    sys.exit(main())
