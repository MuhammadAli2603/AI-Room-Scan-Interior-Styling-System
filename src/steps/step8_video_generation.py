"""
Step 8: Video Generation

Assembles the styled images produced in Step 7 into an MP4 video at
OUTPUT_FPS (30 fps). Each image is repeated (or optionally interpolated)
to produce a smooth output video.

Context inputs:
    "generated_images" (List[np.ndarray]): RGB images from Step 7.
    "session_dir"      (str):              Session output directory.

Context outputs:
    "video_path" (str): Absolute path to the written MP4 file.

References:
    SDD Section 4.2.7 (VideoGenerator pseudocode)
    PRD FR-13.x (video output requirements)
"""

import logging
import os
from typing import List

import cv2
import numpy as np

from src.config.settings import Config
from src.pipeline.base_step import PipelineStep
from src.pipeline.context import PipelineContext
from src.pipeline.exceptions import InputValidationError, PipelineExecutionError


class VideoGenerator(PipelineStep):
    """
    Pipeline Step 8: Assemble generated images into an output MP4 video.

    Each generated image is repeated ``OUTPUT_FPS`` times to produce one
    second of video per styled frame. With ``config.interpolate_frames=True``
    linear blending is applied between consecutive frames instead.

    Context outputs:
        "video_path": str, absolute path to the output MP4 file.
    """

    def __init__(self, config: Config, logger: logging.Logger) -> None:
        super().__init__("Video Generation", config, logger)

    # ── PipelineStep interface ────────────────────────────────────────────

    def _get_output_key(self) -> str:
        return "video_path"

    def validate_input(self, context: PipelineContext) -> bool:
        """
        Ensure generated images are present in the context.

        Raises:
            InputValidationError: If "generated_images" is missing or empty.
        """
        if not context.has("generated_images"):
            raise InputValidationError(
                "Context key 'generated_images' is required for Step 8 "
                "(Video Generation) but was not found."
            )
        images = context.get("generated_images")
        if not images:
            raise InputValidationError(
                "The 'generated_images' list is empty. "
                "At least one image is required to build a video."
            )
        return True

    def execute(self, context: PipelineContext) -> str:
        """
        Write all generated images to an MP4 video file.

        Args:
            context: Pipeline context with "generated_images" and "session_dir".

        Returns:
            Absolute path to the written MP4 file.

        Raises:
            InputValidationError: If required context keys are missing.
            PipelineExecutionError: If the video writer fails to open or write.
        """
        images: List[np.ndarray] = context.get_required("generated_images")
        session_dir: str = context.get("session_dir", self.config.session_dir)

        output_path = os.path.join(session_dir, "output_video.mp4")

        # Build the frame sequence
        if self.config.interpolate_frames and len(images) > 1:
            frames = self._interpolate_frames(images)
        else:
            frames = self._repeat_frames(images)

        self.logger.info(
            "Writing video — %d source image(s) → %d total frames at %d FPS → %s",
            len(images),
            len(frames),
            self.config.output_fps,
            output_path,
        )

        try:
            self._write_video(frames, output_path)
        except Exception as exc:
            raise PipelineExecutionError(
                f"Video generation failed while writing '{output_path}': {exc}"
            ) from exc

        self.logger.info("Video written successfully: %s", output_path)
        return output_path

    # ── Frame assembly helpers ────────────────────────────────────────────

    def _repeat_frames(self, images: List[np.ndarray]) -> List[np.ndarray]:
        """
        Repeat each image ``output_fps`` times (one second per image).

        Args:
            images: List of RGB np.ndarray images.

        Returns:
            Expanded list of frames suitable for the video writer.
        """
        frames: List[np.ndarray] = []
        for img in images:
            frames.extend([img] * self.config.output_fps)
        return frames

    def _interpolate_frames(self, images: List[np.ndarray]) -> List[np.ndarray]:
        """
        Produce linear-blend interpolation between consecutive images.

        Each pair of consecutive images is blended across ``output_fps``
        intermediate frames. The last image is then held for one second.

        Args:
            images: List of RGB np.ndarray images (at least 2).

        Returns:
            Smooth frame sequence for the video writer.
        """
        frames: List[np.ndarray] = []
        n_steps = self.config.output_fps

        for i in range(len(images) - 1):
            src = images[i].astype(np.float32)
            dst = images[i + 1].astype(np.float32)
            for t in range(n_steps):
                alpha = t / n_steps
                blended = (
                    ((1 - alpha) * src + alpha * dst).clip(0, 255).astype(np.uint8)
                )
                frames.append(blended)

        # Hold the last image for one second
        frames.extend([images[-1]] * n_steps)
        return frames

    # ── Video writer ──────────────────────────────────────────────────────

    def _write_video(self, frames: List[np.ndarray], output_path: str) -> None:
        """
        Write ``frames`` to an MP4 file using the mp4v codec.

        Converts RGB to BGR before writing (OpenCV convention).

        Args:
            frames:      Ordered list of RGB np.ndarray frames.
            output_path: Destination file path (must end in .mp4).

        Raises:
            PipelineExecutionError: If the VideoWriter fails to open.
        """
        if not frames:
            raise PipelineExecutionError("Cannot write video — no frames provided.")

        # Determine frame size from the first frame
        height, width = frames[0].shape[:2]

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(
            output_path, fourcc, float(self.config.output_fps), (width, height)
        )

        if not writer.isOpened():
            raise PipelineExecutionError(
                f"cv2.VideoWriter failed to open '{output_path}'. "
                "Check that the output directory exists and is writable."
            )

        try:
            for frame in frames:
                bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                writer.write(bgr)
        finally:
            writer.release()

        self.logger.debug(
            "VideoWriter released — %d frames written (%dx%d).",
            len(frames),
            width,
            height,
        )
