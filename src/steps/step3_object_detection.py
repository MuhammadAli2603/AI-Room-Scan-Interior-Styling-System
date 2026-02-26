"""
Step 3: Object Detection

Runs YOLOv8 nano on each input frame to detect furniture and room objects.
Detections are filtered to FURNITURE_CLASS_IDS with confidence ≥ 0.5 and
stored as a list of DetectionResult dataclasses.

Detected objects are used downstream by:
    - Step 4 (Segmentation): bounding boxes passed to SAM for masking
    - Step 5 (Scene Understanding): spatial object layout
    - Step 6 (Prompt Generation): room type identification in auto mode

Context inputs:
    "frames" (List[np.ndarray]): RGB frames from Step 1, shape (H, W, 3).

Context outputs:
    "detections" (List[DetectionResult]): One DetectionResult per frame.

References:
    SDD Section 4.2.3 (ObjectDetector class design and pseudocode)
    TechStack.md Section 6.2 (YOLOv8 model specs)
    PRD FR-5.x (object detection requirements)
"""

import logging
from typing import List

import numpy as np

from src.config.settings import Config
from src.models.detection_model import DetectionResult, YOLOWrapper
from src.pipeline.base_step import PipelineStep
from src.pipeline.context import PipelineContext
from src.pipeline.exceptions import InputValidationError, PipelineExecutionError


class ObjectDetector(PipelineStep):
    """
    Pipeline Step 3: Detect furniture and room objects using YOLOv8.

    Creates a YOLOWrapper (which loads the model) at construction time.
    Iterates over every frame, runs detection, and collects DetectionResult
    objects — one per frame.

    Context inputs:
        "frames": List of RGB np.ndarray frames (H, W, 3).

    Context outputs:
        "detections": List[DetectionResult], len == len(frames).
    """

    def __init__(self, config: Config, logger: logging.Logger) -> None:
        """
        Initialise the ObjectDetector and load the YOLO model.

        Args:
            config: Shared system configuration (yolo_model, detection_threshold).
            logger: Pre-configured pipeline logger.
        """
        super().__init__("Object Detection", config, logger)
        self.detector = YOLOWrapper(
            model_name=config.yolo_model,
            threshold=config.detection_threshold,
        )

    # ── PipelineStep interface ─────────────────────────────────────────────

    def _get_output_key(self) -> str:
        return "detections"

    def validate_input(self, context: PipelineContext) -> bool:
        """
        Verify that "frames" is present and non-empty.

        Args:
            context: Current pipeline context.

        Returns:
            True if validation passes.

        Raises:
            InputValidationError: If "frames" is absent or empty.
        """
        if not context.has("frames"):
            raise InputValidationError(
                "Context key 'frames' is required for Step 3 (Object Detection) "
                "but was not found. Ensure Step 1 (Input Processing) ran first."
            )
        frames = context.get("frames")
        if not frames:
            raise InputValidationError(
                "The 'frames' list is empty. At least one frame is required."
            )
        return True

    def execute(self, context: PipelineContext) -> List[DetectionResult]:
        """
        Detect furniture objects in every frame.

        Args:
            context: Pipeline context containing "frames".

        Returns:
            List of DetectionResult objects — one per frame.
            Frames with no furniture detections produce an empty DetectionResult.

        Raises:
            InputValidationError: If "frames" is missing or empty.
            PipelineExecutionError: If detection fails on any frame.
        """
        frames: List[np.ndarray] = context.get_required("frames")
        total = len(frames)
        detection_results: List[DetectionResult] = []

        self.logger.info(
            "Running object detection on %d frame(s) using '%s'...",
            total,
            self.config.yolo_model,
        )

        for i, frame in enumerate(frames):
            self.logger.debug("  Detecting objects in frame %d/%d...", i + 1, total)
            try:
                raw = self.detector.detect(frame)
            except Exception as exc:
                raise PipelineExecutionError(
                    f"Object detection failed on frame {i + 1}/{total}: {exc}"
                ) from exc

            result = DetectionResult(
                frame_index=i,
                boxes=raw["boxes"],
                labels=raw["labels"],
                scores=raw["scores"],
            )
            detection_results.append(result)

            self.logger.debug(
                "  Frame %d: %d object(s) detected — %s",
                i + 1,
                len(result),
                result.labels,
            )

        total_objects = sum(len(r) for r in detection_results)
        self.logger.info(
            "Object detection complete: %d object(s) across %d frame(s).",
            total_objects,
            total,
        )
        return detection_results
