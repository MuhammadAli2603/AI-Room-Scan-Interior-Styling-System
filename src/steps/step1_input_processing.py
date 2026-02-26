"""
Step 1: Input Processing

Accepts either a video file or a directory/list of images, extracts frames,
resizes them to the target resolution (512×512), and stores them in the
pipeline context under the key "frames".

Supported inputs:
    - Video file (.mp4, .avi, .mov, .mkv) → frames extracted at 1 FPS
    - Directory of images (.jpg, .jpeg, .png) → all images loaded
    - Single image file → wrapped in a one-item list

All output frames are:
    - np.ndarray of shape (512, 512, 3)
    - dtype uint8
    - RGB colour order (not OpenCV's BGR)

References:
    SDD Section 4.2.1 (InputProcessor class design and pseudocode)
    PRD FR-1.x (image input requirements)
    PRD FR-2.x (video input requirements)
    PRD FR-3.x (frame extraction and preprocessing)
"""

import logging
import os
from typing import List

import numpy as np

from src.config.constants import (
    EXTRACTION_FPS,
    IMAGE_EXTENSIONS,
    MAX_IMAGES,
    MIN_IMAGES,
    VIDEO_EXTENSIONS,
)
from src.config.settings import Config
from src.pipeline.base_step import PipelineStep
from src.pipeline.context import PipelineContext
from src.pipeline.exceptions import InputValidationError, PipelineExecutionError
from src.utils.image_utils import load_image, resize_image
from src.utils.validators import validate_input_path, validate_input_type
from src.utils.video_utils import extract_frames, get_video_info


class InputProcessor(PipelineStep):
    """
    Pipeline Step 1: Load and preprocess input images or video.

    Reads the "input_path" key from the pipeline context, dispatches to
    either the video or image loading path, resizes every frame to the
    configured target resolution, and returns the frame list.

    Context inputs:
        "input_path" (str): Path to a video file or image directory.

    Context outputs:
        "frames" (List[np.ndarray]): Resized RGB frames, shape (H, W, 3).
        "input_type" (str): Either "video" or "image" (written to metadata).

    Raises:
        InputValidationError: On unsupported format, missing file, or wrong
                              image count.
        PipelineExecutionError: On unexpected errors during frame loading.
    """

    def __init__(self, config: Config, logger: logging.Logger) -> None:
        """
        Initialise the InputProcessor step.

        Args:
            config: Shared system configuration (target_resolution used).
            logger: Pre-configured pipeline logger.
        """
        super().__init__("Input Processing", config, logger)
        self.target_size = config.target_resolution  # (width, height)

    # ── PipelineStep interface ─────────────────────────────────────────────

    def _get_output_key(self) -> str:
        return "frames"

    def validate_input(self, context: PipelineContext) -> bool:
        """
        Verify that "input_path" is present in the context and the path exists.

        Args:
            context: Current pipeline context.

        Returns:
            True if validation passes.

        Raises:
            InputValidationError: If "input_path" is missing or invalid.
        """
        if not context.has("input_path"):
            raise InputValidationError(
                "Context key 'input_path' is required for Step 1 "
                "but was not found. Ensure the orchestrator seeds it before "
                "executing the pipeline."
            )

        input_path = context.get("input_path")
        validate_input_path(input_path)  # raises InputValidationError if invalid
        return True

    def execute(self, context: PipelineContext) -> List[np.ndarray]:
        """
        Load input, extract/load frames, resize, and return the frame list.

        Args:
            context: Pipeline context containing "input_path".

        Returns:
            List of np.ndarray frames, each shape (H, W, 3), dtype uint8, RGB.

        Raises:
            InputValidationError: On format or count issues.
            PipelineExecutionError: On unexpected loading errors.
        """
        input_path = context.get_required("input_path")
        input_type = validate_input_type(input_path)

        # Store input type in context metadata for downstream steps
        context.metadata["input_type"] = input_type
        context.update("input_type", input_type)

        self.logger.info("Input type detected: %s", input_type)
        self.logger.info("Input path: %s", input_path)

        try:
            if input_type == "video":
                raw_frames = self._extract_video_frames(input_path)
            else:
                raw_frames = self._load_images(input_path)
        except (InputValidationError, FileNotFoundError):
            raise
        except Exception as exc:
            raise PipelineExecutionError(
                f"Unexpected error loading input from '{input_path}': {exc}"
            ) from exc

        # Resize every frame to the configured target resolution
        frames = [self._resize_frame(f) for f in raw_frames]

        self.logger.info(
            "Loaded %d frames → resized to %s",
            len(frames),
            self.target_size,
        )
        return frames

    # ── Private helpers ────────────────────────────────────────────────────

    def _extract_video_frames(self, video_path: str) -> List[np.ndarray]:
        """
        Extract frames from a video file at EXTRACTION_FPS (1 FPS).

        Logs video metadata (fps, duration, dimensions) before extraction.

        Args:
            video_path: Path to a supported video file.

        Returns:
            List of raw RGB frames (not yet resized).

        Raises:
            InputValidationError: If the video cannot be read or is empty.
        """
        try:
            info = get_video_info(video_path)
            self.logger.info(
                "Video info — fps: %.1f | duration: %.1fs | "
                "resolution: %dx%d | size: %.1fMB",
                info["fps"],
                info["duration_s"],
                info["width"],
                info["height"],
                info["size_mb"],
            )
        except ValueError as exc:
            raise InputValidationError(str(exc)) from exc

        self.logger.info("Extracting frames at %d FPS from video...", EXTRACTION_FPS)
        frames = extract_frames(video_path, target_fps=EXTRACTION_FPS)
        self.logger.info("Extracted %d frames from video.", len(frames))
        return frames

    def _load_images(self, input_path: str) -> List[np.ndarray]:
        """
        Load images from a directory or a single image file.

        When given a directory, collects all supported image files sorted
        alphabetically. Validates that the count is within [MIN_IMAGES, MAX_IMAGES]
        when a directory is provided (single file is always accepted as-is).

        Args:
            input_path: Path to an image file or a directory of images.

        Returns:
            List of raw RGB frames (not yet resized).

        Raises:
            InputValidationError: On count or format violations.
        """
        if os.path.isfile(input_path):
            self.logger.info("Loading single image: %s", input_path)
            return [load_image(input_path)]

        # Directory case: collect all supported images
        image_paths = sorted(
            [
                os.path.join(input_path, fn)
                for fn in os.listdir(input_path)
                if os.path.splitext(fn)[1].lower() in IMAGE_EXTENSIONS
            ]
        )

        if len(image_paths) < MIN_IMAGES:
            raise InputValidationError(
                f"Found only {len(image_paths)} image(s) in '{input_path}'. "
                f"Minimum required: {MIN_IMAGES}."
            )
        if len(image_paths) > MAX_IMAGES:
            self.logger.warning(
                "Found %d images; only the first %d will be used.",
                len(image_paths),
                MAX_IMAGES,
            )
            image_paths = image_paths[:MAX_IMAGES]

        self.logger.info(
            "Loading %d image(s) from directory: %s",
            len(image_paths),
            input_path,
        )

        frames = []
        for i, img_path in enumerate(image_paths, start=1):
            self.logger.debug(
                "  Loading image %d/%d: %s", i, len(image_paths), img_path
            )
            frames.append(load_image(img_path))

        return frames

    def _resize_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Resize a single frame to the configured target resolution.

        Uses LANCZOS4 interpolation (high quality, per TechStack rationale).

        Args:
            frame: Raw frame as np.ndarray (H, W, 3).

        Returns:
            Resized frame as np.ndarray (target_H, target_W, 3).
        """
        return resize_image(frame, target_size=self.target_size)

    def _is_video(self, path: str) -> bool:
        """
        Return True if the path has a supported video extension.

        Args:
            path: File path to check.

        Returns:
            True for video extensions, False otherwise.
        """
        return os.path.splitext(path)[1].lower() in VIDEO_EXTENSIONS
