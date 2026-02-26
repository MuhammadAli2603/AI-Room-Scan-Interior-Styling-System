"""
Configuration management for the AI Room Scan & Interior Styling System.

Loads settings from environment variables (.env) and CLI arguments.
All pipeline components receive a Config instance via dependency injection.

References:
    SDD Section 5.2 (configuration schema)
    PRD Section 15.2 (environment variables)
"""

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

from src.config.constants import (
    API_RETRY_COUNT,
    API_TIMEOUT_S,
    DEFAULT_GUIDANCE_SCALE,
    DEFAULT_NUM_INFERENCE_STEPS,
    DETECTION_THRESHOLD,
    MIDAS_MODEL_TYPE,
    OUTPUT_FPS,
    SAM_MODEL_ID,
    TARGET_RESOLUTION,
    YOLO_MODEL_NAME,
)


@dataclass
class Config:
    """
    Central configuration object passed to all pipeline components.

    Instantiate via Config.from_env() or Config.from_args() rather than
    constructing directly, to ensure environment variables are loaded.

    Attributes:
        input_path: Path to input video file or image directory.
        output_dir: Directory where all outputs are written.
        style_mode: Pipeline mode — 'generic', 'prompt', or 'auto'.
        hf_token: HuggingFace API token (loaded from HF_TOKEN env var).
        style: Style name for generic mode ('modern', 'minimal', 'luxury').
        custom_prompt: User-supplied prompt text for prompt mode.
        save_intermediate: Whether to save intermediate pipeline results.
        target_resolution: (width, height) for processed frames.
        detection_threshold: Minimum YOLO confidence score to keep detection.
        guidance_scale: Stable Diffusion guidance scale.
        num_inference_steps: Stable Diffusion denoising steps.
        midas_model: MiDaS model variant ('DPT_Large', 'DPT_Hybrid', etc.).
        yolo_model: YOLOv8 model filename ('yolov8n.pt', etc.).
        sam_model: SAM model ID on HuggingFace ('facebook/sam-vit-base', etc.).
        api_retry_count: Max retry attempts for API calls.
        api_timeout: HTTP timeout in seconds for API requests.
        output_fps: Frame rate of the output video.
        interpolate_frames: If True, interpolate frames; else repeat them.
        log_level: Logging level string ('DEBUG', 'INFO', 'WARNING', etc.).
    """

    # ── Required ──────────────────────────────────────────────────────────
    input_path: str
    output_dir: str
    style_mode: str
    hf_token: str

    # ── Styling ───────────────────────────────────────────────────────────
    style: str = "modern"
    custom_prompt: str = ""

    # ── Processing ────────────────────────────────────────────────────────
    save_intermediate: bool = True
    target_resolution: tuple = field(default_factory=lambda: TARGET_RESOLUTION)
    detection_threshold: float = DETECTION_THRESHOLD
    guidance_scale: float = DEFAULT_GUIDANCE_SCALE
    num_inference_steps: int = DEFAULT_NUM_INFERENCE_STEPS

    # ── Models ────────────────────────────────────────────────────────────
    midas_model: str = MIDAS_MODEL_TYPE
    yolo_model: str = YOLO_MODEL_NAME
    sam_model: str = SAM_MODEL_ID

    # ── API ───────────────────────────────────────────────────────────────
    api_retry_count: int = API_RETRY_COUNT
    api_timeout: int = API_TIMEOUT_S

    # ── Video Output ──────────────────────────────────────────────────────
    output_fps: int = OUTPUT_FPS
    interpolate_frames: bool = False

    # ── Logging ───────────────────────────────────────────────────────────
    log_level: str = "INFO"

    # ── Derived (set post-init) ───────────────────────────────────────────
    session_dir: str = field(init=False, default="")

    def __post_init__(self) -> None:
        """Validate required fields immediately after construction."""
        if not self.hf_token:
            raise ValueError(
                "HF_TOKEN is required. "
                "Set it in your .env file or as an environment variable."
            )
        if not self.input_path:
            raise ValueError("input_path must be provided.")
        if not self.output_dir:
            raise ValueError("output_dir must be provided.")
        if self.style_mode not in ("generic", "prompt", "auto"):
            raise ValueError(
                f"style_mode must be 'generic', 'prompt', or 'auto'. "
                f"Got: '{self.style_mode}'"
            )

    @classmethod
    def from_env(
        cls,
        input_path: str,
        output_dir: str,
        style_mode: str,
        **kwargs,
    ) -> "Config":
        """
        Create a Config by loading environment variables from .env.

        Args:
            input_path: Path to video file or image directory.
            output_dir: Directory for all outputs.
            style_mode: One of 'generic', 'prompt', 'auto'.
            **kwargs: Any other Config field overrides.

        Returns:
            Fully initialised Config instance.

        Raises:
            ValueError: If HF_TOKEN is not set in the environment.
        """
        load_dotenv()
        hf_token = os.getenv("HF_TOKEN", "")
        # Prefer log_level from kwargs (e.g. from CLI --log-level) over env var
        log_level = kwargs.pop("log_level", os.getenv("LOG_LEVEL", "INFO"))
        out_dir = os.getenv("OUTPUT_DIR", output_dir)

        return cls(
            input_path=input_path,
            output_dir=out_dir,
            style_mode=style_mode,
            hf_token=hf_token,
            log_level=log_level,
            **kwargs,
        )

    @classmethod
    def from_args(cls, args) -> "Config":
        """
        Create a Config from parsed argparse Namespace.

        Args:
            args: argparse.Namespace from parse_args() in main.py.

        Returns:
            Fully initialised Config instance.
        """
        return cls.from_env(
            input_path=args.input,
            output_dir=args.output,
            style_mode=args.mode,
            style=getattr(args, "style", "modern"),
            custom_prompt=getattr(args, "prompt", "") or "",
            guidance_scale=getattr(args, "guidance_scale", DEFAULT_GUIDANCE_SCALE),
            num_inference_steps=getattr(args, "steps", DEFAULT_NUM_INFERENCE_STEPS),
            save_intermediate=getattr(args, "save_intermediate", True),
            log_level=getattr(args, "log_level", "INFO"),
        )

    @property
    def output_video_path(self) -> str:
        """Absolute path for the output MP4 video file."""
        return os.path.join(self.session_dir, "output_video.mp4")

    @property
    def intermediate_dir(self) -> str:
        """Directory for intermediate pipeline results."""
        return os.path.join(self.session_dir, "intermediate")

    @property
    def generated_dir(self) -> str:
        """Directory for final generated images."""
        return os.path.join(self.session_dir, "generated")
