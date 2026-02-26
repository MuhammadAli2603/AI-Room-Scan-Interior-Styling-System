"""
Step 2: Depth Estimation

Generates a per-pixel depth map for each input frame using the MiDaS
DPT_Large model running on CPU. Depth maps are normalised to [0, 1]
(larger value = closer to camera) and stored in the context.

Depth maps are used downstream by:
    - Step 5 (Scene Understanding): spatial alignment with segmentation masks
    - Step 6 (Prompt Generation): room size estimation in auto mode

Context inputs:
    "frames" (List[np.ndarray]): RGB frames from Step 1, shape (H, W, 3).

Context outputs:
    "depth_maps" (List[np.ndarray]): One depth map per frame, shape (H, W),
                                     dtype float32, values in [0, 1].

References:
    SDD Section 4.2.2 (DepthEstimator class design and execute() pseudocode)
    TechStack.md Section 6.1 (MiDaS model specs and loading method)
    PRD FR-4.x (depth estimation requirements)
"""

import logging
from typing import List

import numpy as np

from src.config.settings import Config
from src.models.depth_model import MiDaSWrapper
from src.pipeline.base_step import PipelineStep
from src.pipeline.context import PipelineContext
from src.pipeline.exceptions import InputValidationError, PipelineExecutionError


class DepthEstimator(PipelineStep):
    """
    Pipeline Step 2: Generate depth maps using MiDaS.

    Wraps MiDaSWrapper and processes each frame from the context in order,
    logging per-frame progress. The model is lazy-loaded on the first
    inference call to keep startup time fast.

    Context inputs:
        "frames": List of RGB np.ndarray frames (H, W, 3).

    Context outputs:
        "depth_maps": List of float32 np.ndarray depth maps (H, W), [0, 1].
    """

    def __init__(self, config: Config, logger: logging.Logger) -> None:
        """
        Initialise the DepthEstimator step.

        The MiDaSWrapper is created here but the actual model is not loaded
        until the first call to execute().

        Args:
            config: Shared system configuration (midas_model used).
            logger: Pre-configured pipeline logger.
        """
        super().__init__("Depth Estimation", config, logger)
        self.model_wrapper = MiDaSWrapper(model_type=config.midas_model)

    # ── PipelineStep interface ─────────────────────────────────────────────

    def _get_output_key(self) -> str:
        return "depth_maps"

    def validate_input(self, context: PipelineContext) -> bool:
        """
        Verify that "frames" is present and is a non-empty list.

        Args:
            context: Current pipeline context.

        Returns:
            True if validation passes.

        Raises:
            InputValidationError: If "frames" is absent or empty.
        """
        if not context.has("frames"):
            raise InputValidationError(
                "Context key 'frames' is required for Step 2 (Depth Estimation) "
                "but was not found. Ensure Step 1 (Input Processing) ran first."
            )
        frames = context.get("frames")
        if not frames:
            raise InputValidationError(
                "The 'frames' list is empty. At least one frame is required "
                "for depth estimation."
            )
        return True

    def execute(self, context: PipelineContext) -> List[np.ndarray]:
        """
        Generate a depth map for every frame in the context.

        The MiDaS model is loaded on the first frame (lazy init).
        Each depth map matches the spatial dimensions of its source frame.

        Args:
            context: Pipeline context containing "frames".

        Returns:
            List of depth maps — one per input frame.
            Each map is np.ndarray (H, W), dtype float32, values in [0, 1].

        Raises:
            InputValidationError: If "frames" is missing or empty.
            PipelineExecutionError: If depth estimation fails for any frame.
        """
        frames: List[np.ndarray] = context.get_required("frames")
        total = len(frames)
        depth_maps: List[np.ndarray] = []

        self.logger.info(
            "Running depth estimation on %d frame(s) using MiDaS '%s'...",
            total,
            self.config.midas_model,
        )

        for i, frame in enumerate(frames, start=1):
            self.logger.debug(
                "  Estimating depth for frame %d/%d (shape: %s)...",
                i,
                total,
                frame.shape,
            )
            try:
                depth_map = self.model_wrapper.predict(frame)
            except Exception as exc:
                raise PipelineExecutionError(
                    f"Depth estimation failed on frame {i}/{total}: {exc}"
                ) from exc

            depth_maps.append(depth_map)
            self.logger.debug(
                "  Frame %d depth stats — min: %.3f, max: %.3f, mean: %.3f",
                i,
                float(depth_map.min()),
                float(depth_map.max()),
                float(depth_map.mean()),
            )

        self.logger.info("Depth estimation complete: %d depth map(s) generated.", total)
        return depth_maps
