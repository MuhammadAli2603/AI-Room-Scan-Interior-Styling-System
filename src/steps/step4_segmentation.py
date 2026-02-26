"""
Step 4: Segmentation

Generates binary segmentation masks for each furniture object detected in
Step 3 by calling SAM (facebook/sam-vit-base) via the HuggingFace Inference
API.  One SegmentationResult (containing all per-object masks) is produced
per frame.

Per-object failure is handled gracefully: if the API call fails for a single
detection the warning is logged and processing continues with the remaining
objects.  A frame with no successfully segmented objects still produces a
SegmentationResult with an empty masks list.

Context inputs:
    "frames"     (List[np.ndarray]):       RGB frames from Step 1.
    "detections" (List[DetectionResult]):  Per-frame detection results from Step 3.

Context outputs:
    "segmentations" (List[SegmentationResult]): One result per frame.

References:
    SDD Section 4.2.4 (Segmenter class design and pseudocode)
    SDD Section 5.1 (SegmentationResult dataclass)
    TechStack.md Section 6.3 (SAM via HuggingFace API)
"""

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image

from src.config.settings import Config
from src.models.api_client import HuggingFaceAPIClient
from src.models.detection_model import DetectionResult
from src.pipeline.base_step import PipelineStep
from src.pipeline.context import PipelineContext
from src.pipeline.exceptions import InputValidationError, PipelineExecutionError

# ── Data class ─────────────────────────────────────────────────────────────


@dataclass
class SegmentationResult:
    """
    Segmentation output for a single frame.

    Attributes:
        frame_index: Zero-based index of the source frame.
        masks:       List of per-object dicts, each with keys:
                         "mask"  (np.ndarray):  Binary mask (H, W), dtype bool.
                         "label" (str):         Furniture label (e.g. "chair").
                         "box"   (np.ndarray):  Bounding box [x1, y1, x2, y2].
    """

    frame_index: int
    masks: List[Dict[str, Any]] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.masks)

    def is_empty(self) -> bool:
        """Return True if no masks were produced for this frame."""
        return len(self.masks) == 0


# ── Pipeline step ──────────────────────────────────────────────────────────


class Segmenter(PipelineStep):
    """
    Pipeline Step 4: Generate segmentation masks using SAM via HuggingFace API.

    For each detected furniture object (from Step 3) the step calls the SAM
    model through the HuggingFace Inference API, extracts the mask whose
    bounding box best overlaps the YOLO detection box, and stores it in a
    SegmentationResult.

    Context inputs:
        "frames":     List of RGB np.ndarray frames (H, W, 3).
        "detections": List[DetectionResult] from Step 3.

    Context outputs:
        "segmentations": List[SegmentationResult], len == len(frames).
    """

    def __init__(
        self,
        config: Config,
        logger: logging.Logger,
        api_client: Optional[HuggingFaceAPIClient] = None,
    ) -> None:
        """
        Initialise the Segmenter and create the HuggingFace API client.

        Args:
            config:     Shared system configuration (hf_token, sam_model).
            logger:     Pre-configured pipeline logger.
            api_client: Optional pre-built client (used in tests to avoid
                        creating a real InferenceClient).
        """
        super().__init__("Segmentation", config, logger)
        self.api_client = api_client or HuggingFaceAPIClient(config.hf_token)

    # ── PipelineStep interface ─────────────────────────────────────────────

    def _get_output_key(self) -> str:
        return "segmentations"

    def validate_input(self, context: PipelineContext) -> bool:
        """
        Verify that both "frames" and "detections" are present and non-empty.

        Args:
            context: Current pipeline context.

        Returns:
            True if validation passes.

        Raises:
            InputValidationError: If either key is absent or empty.
        """
        for key in ("frames", "detections"):
            if not context.has(key):
                raise InputValidationError(
                    f"Context key '{key}' is required for Step 4 (Segmentation) "
                    f"but was not found."
                )
        frames = context.get("frames")
        if not frames:
            raise InputValidationError(
                "The 'frames' list is empty. At least one frame is required."
            )
        detections = context.get("detections")
        if not detections:
            raise InputValidationError(
                "The 'detections' list is empty. At least one DetectionResult "
                "is required for segmentation."
            )
        return True

    def execute(self, context: PipelineContext) -> List[SegmentationResult]:
        """
        Generate segmentation masks for every detected object in every frame.

        Args:
            context: Pipeline context containing "frames" and "detections".

        Returns:
            List of SegmentationResult objects — one per frame.
            Frames where all segmentation calls fail produce an empty result.

        Raises:
            InputValidationError: If required context keys are missing/empty.
            PipelineExecutionError: If a critical (non-API) error occurs.
        """
        frames: List[np.ndarray] = context.get_required("frames")
        detections: List[DetectionResult] = context.get_required("detections")
        total = len(frames)
        results: List[SegmentationResult] = []

        self.logger.info(
            "Running segmentation on %d frame(s) using SAM ('%s')...",
            total,
            self.config.sam_model,
        )

        for i, (frame, detection) in enumerate(zip(frames, detections)):
            self.logger.debug(
                "  Segmenting frame %d/%d (%d detection(s))...",
                i + 1,
                total,
                len(detection),
            )
            try:
                frame_result = self._segment_frame(frame, detection, frame_index=i)
            except Exception as exc:
                raise PipelineExecutionError(
                    f"Segmentation failed critically on frame {i + 1}/{total}: {exc}"
                ) from exc

            results.append(frame_result)
            self.logger.debug(
                "  Frame %d: %d mask(s) produced.",
                i + 1,
                len(frame_result),
            )

        total_masks = sum(len(r) for r in results)
        self.logger.info(
            "Segmentation complete: %d mask(s) across %d frame(s).",
            total_masks,
            total,
        )
        return results

    # ── Private helpers ────────────────────────────────────────────────────

    def _segment_frame(
        self,
        frame: np.ndarray,
        detection: DetectionResult,
        frame_index: int,
    ) -> SegmentationResult:
        """
        Segment all detected objects in a single frame.

        Per-object API failures are caught, logged as warnings, and skipped
        so that a single bad detection cannot abort the entire frame.

        Args:
            frame:       RGB np.ndarray (H, W, 3).
            detection:   DetectionResult for this frame.
            frame_index: Zero-based frame index for the result object.

        Returns:
            SegmentationResult with zero or more masks.
        """
        frame_masks: List[Dict[str, Any]] = []

        if detection.is_empty():
            return SegmentationResult(frame_index=frame_index, masks=[])

        for box, label in zip(detection.boxes, detection.labels):
            try:
                mask = self._get_mask_for_box(frame, box)
                frame_masks.append({"mask": mask, "label": label, "box": box})
            except Exception as exc:
                self.logger.warning(
                    "    Failed to segment '%s' in frame %d: %s — skipping.",
                    label,
                    frame_index,
                    exc,
                )

        return SegmentationResult(frame_index=frame_index, masks=frame_masks)

    def _get_mask_for_box(
        self,
        frame: np.ndarray,
        box: np.ndarray,
    ) -> np.ndarray:
        """
        Obtain a binary segmentation mask for the object defined by *box*.

        Converts the frame to a PIL Image, calls SAM via the HuggingFace API,
        and extracts the mask segment that most overlaps the detection box.
        Falls back to a box-shaped mask when SAM returns no usable segments.

        Args:
            frame: RGB np.ndarray (H, W, 3).
            box:   Bounding box [x1, y1, x2, y2] in pixel coordinates.

        Returns:
            Binary np.ndarray of shape (H, W), dtype bool.

        Raises:
            Exception: Propagated from api_client.segment_image on API failure.
        """
        pil_image = Image.fromarray(frame)
        h, w = frame.shape[:2]

        raw_result = self.api_client.segment_image(
            pil_image,
            model=self.config.sam_model,
        )

        return self._extract_mask_from_result(raw_result, box, h, w)

    @staticmethod
    def _extract_mask_from_result(
        result: Any,
        box: np.ndarray,
        height: int,
        width: int,
    ) -> np.ndarray:
        """
        Choose the SAM mask with the highest pixel overlap with *box*.

        The HuggingFace image_segmentation endpoint with SAM returns a list of
        objects with a ``mask`` attribute (PIL Image, mode "L").  Non-zero
        pixels in the mask indicate the segmented region.

        If no segments are returned (empty list or None), a box-fill mask is
        produced as a simple fallback.

        Args:
            result: Raw API response (list of segment objects or None).
            box:    Detection bounding box [x1, y1, x2, y2].
            height: Frame height in pixels.
            width:  Frame width in pixels.

        Returns:
            Binary np.ndarray (H, W), dtype bool.
        """
        x1, y1, x2, y2 = (int(v) for v in box)
        x1, x2 = max(0, x1), min(width, x2)
        y1, y2 = max(0, y1), min(height, y2)

        # Fallback: box-shaped binary mask
        box_mask = np.zeros((height, width), dtype=bool)
        box_mask[y1:y2, x1:x2] = True

        if not result:
            return box_mask

        best_mask: Optional[np.ndarray] = None
        best_overlap = -1

        for segment in result:
            pil_mask = getattr(segment, "mask", None)
            if pil_mask is None:
                continue

            # Convert PIL mask to binary numpy array
            try:
                arr = np.array(pil_mask.convert("L"), dtype=np.uint8)
                binary = arr > 0
            except Exception:
                continue

            if binary.shape != (height, width):
                # Resize mask to match frame dimensions if necessary
                pil_resized = pil_mask.resize((width, height), Image.NEAREST)
                arr = np.array(pil_resized.convert("L"), dtype=np.uint8)
                binary = arr > 0

            # Count pixels inside the detection box
            overlap = int(np.sum(binary[y1:y2, x1:x2]))
            if overlap > best_overlap:
                best_overlap = overlap
                best_mask = binary

        return best_mask if best_mask is not None else box_mask
