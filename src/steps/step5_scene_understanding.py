"""
Step 5: Scene Understanding

Aligns segmentation masks from Step 4 with depth maps from Step 2 to produce
a structured scene representation for each frame.  The scene data is consumed
by Step 6 (Prompt Generation) — particularly in auto mode — to understand the
spatial layout, object positions, and room characteristics.

For each detected object the step:
  1. Extracts the depth values covered by the object's binary mask.
  2. Computes the mean depth as a proxy for the object's distance.
  3. Classifies the object's position as "near", "mid", or "far".

Context inputs:
    "frames"          (List[np.ndarray]):           RGB frames from Step 1.
    "depth_maps"      (List[np.ndarray]):           Depth maps from Step 2.
    "detections"      (List[DetectionResult]):      Detections from Step 3.
    "segmentations"   (List[SegmentationResult]):   Masks from Step 4.

Context outputs:
    "scene_data" (List[dict]): One scene dict per frame.

Scene dict structure::

    {
        "frame_index": int,
        "objects": [
            {
                "label": str,
                "box": np.ndarray,      # [x1, y1, x2, y2]
                "mask": np.ndarray,     # bool (H, W)
                "mean_depth": float,    # 0–1; higher = closer
                "depth_position": str,  # "near" | "mid" | "far"
            },
            ...
        ],
        "depth_summary": {
            "mean":  float,
            "min":   float,
            "max":   float,
        },
        "object_labels": List[str],     # labels present in the frame
    }

References:
    PRD FR-7.1 (mask-depth alignment)
    PRD FR-7.2 (structured room representation)
    PRD FR-7.3 (spatial relationships)
    SDD Section 5.1 (data models)
"""

import logging
from typing import Any, Dict, List

import numpy as np

from src.config.constants import DEPTH_COZY, DEPTH_SPACIOUS
from src.config.settings import Config
from src.models.detection_model import DetectionResult
from src.pipeline.base_step import PipelineStep
from src.pipeline.context import PipelineContext
from src.pipeline.exceptions import InputValidationError, PipelineExecutionError
from src.steps.step4_segmentation import SegmentationResult


class SceneAnalyzer(PipelineStep):
    """
    Pipeline Step 5: Align masks with depth maps and produce scene data.

    Context inputs:
        "frames":        List of RGB np.ndarray frames.
        "depth_maps":    List of float32 depth maps (H, W), values [0, 1].
        "detections":    List[DetectionResult] from Step 3.
        "segmentations": List[SegmentationResult] from Step 4.

    Context outputs:
        "scene_data": List of scene dicts — one per frame.
    """

    def __init__(self, config: Config, logger: logging.Logger) -> None:
        super().__init__("Scene Understanding", config, logger)

    # ── PipelineStep interface ─────────────────────────────────────────────

    def _get_output_key(self) -> str:
        return "scene_data"

    def validate_input(self, context: PipelineContext) -> bool:
        """
        Verify all four required context keys are present and non-empty.

        Raises:
            InputValidationError: If any key is absent or its list is empty.
        """
        required = ("frames", "depth_maps", "detections", "segmentations")
        for key in required:
            if not context.has(key):
                raise InputValidationError(
                    f"Context key '{key}' is required for Step 5 (Scene Understanding) "
                    f"but was not found."
                )
        frames = context.get("frames")
        if not frames:
            raise InputValidationError(
                "The 'frames' list is empty. At least one frame is required."
            )
        return True

    def execute(self, context: PipelineContext) -> List[Dict[str, Any]]:
        """
        Build a structured scene representation for every frame.

        Args:
            context: Pipeline context with all required keys.

        Returns:
            List of scene dicts — one per frame.

        Raises:
            InputValidationError: If required keys are missing/empty.
            PipelineExecutionError: If scene analysis fails critically.
        """
        frames: List[np.ndarray] = context.get_required("frames")
        depth_maps: List[np.ndarray] = context.get_required("depth_maps")
        detections: List[DetectionResult] = context.get_required("detections")
        segmentations: List[SegmentationResult] = context.get_required("segmentations")
        total = len(frames)

        self.logger.info("Analysing scene for %d frame(s)...", total)

        scene_data: List[Dict[str, Any]] = []

        for i, (frame, depth_map, detection, segmentation) in enumerate(
            zip(frames, depth_maps, detections, segmentations)
        ):
            self.logger.debug("  Analysing scene for frame %d/%d...", i + 1, total)
            try:
                scene = self._analyze_frame(
                    i, frame, depth_map, detection, segmentation
                )
            except Exception as exc:
                raise PipelineExecutionError(
                    f"Scene understanding failed on frame {i + 1}/{total}: {exc}"
                ) from exc

            scene_data.append(scene)
            self.logger.debug(
                "  Frame %d: %d object(s) in scene — %s",
                i + 1,
                len(scene["objects"]),
                scene["object_labels"],
            )

        self.logger.info("Scene understanding complete for %d frame(s).", total)
        return scene_data

    # ── Private helpers ────────────────────────────────────────────────────

    def _analyze_frame(
        self,
        frame_index: int,
        frame: np.ndarray,
        depth_map: np.ndarray,
        detection: DetectionResult,
        segmentation: SegmentationResult,
    ) -> Dict[str, Any]:
        """
        Build the scene dict for a single frame.

        Merges detection labels/boxes from Step 3 with segmentation masks from
        Step 4, then computes per-object depth statistics.  If a segmentation
        mask is not available for a detection, the bounding box region is used
        as a fallback mask.

        Args:
            frame_index:   Zero-based frame index.
            frame:         RGB np.ndarray (H, W, 3) — used for shape info.
            depth_map:     float32 np.ndarray (H, W), values [0, 1].
            detection:     DetectionResult for this frame (from Step 3).
            segmentation:  SegmentationResult for this frame (from Step 4).

        Returns:
            Scene dict as described in the module docstring.
        """
        h, w = depth_map.shape[:2]

        # Build a label → mask lookup from the segmentation result
        mask_lookup: Dict[str, np.ndarray] = {}
        for mask_info in segmentation.masks:
            label = mask_info.get("label", "")
            mask = mask_info.get("mask")
            if mask is not None:
                mask_lookup[label] = mask

        objects: List[Dict[str, Any]] = []

        for box, label in zip(detection.boxes, detection.labels):
            # Prefer the SAM mask; fall back to the bounding-box region
            if label in mask_lookup:
                mask = mask_lookup[label]
            else:
                mask = self._box_to_mask(box, h, w)

            mean_depth = self._align_mask_with_depth(mask, depth_map)
            depth_position = self._classify_depth_position(mean_depth)

            objects.append(
                {
                    "label": label,
                    "box": box,
                    "mask": mask,
                    "mean_depth": mean_depth,
                    "depth_position": depth_position,
                }
            )

        spatial_summary = self._analyze_spatial_relationships(objects, depth_map)

        return {
            "frame_index": frame_index,
            "objects": objects,
            "depth_summary": spatial_summary,
            "object_labels": [obj["label"] for obj in objects],
        }

    @staticmethod
    def _align_mask_with_depth(mask: np.ndarray, depth_map: np.ndarray) -> float:
        """
        Compute the mean depth value within the masked region.

        Args:
            mask:      Binary np.ndarray (H, W), dtype bool.
            depth_map: float32 np.ndarray (H, W), values [0, 1].

        Returns:
            Mean depth under the mask (0.0 if the mask is empty).
        """
        if not np.any(mask):
            return 0.0
        # Ensure mask matches depth map shape
        if mask.shape != depth_map.shape:
            return float(np.mean(depth_map))
        return float(np.mean(depth_map[mask]))

    @staticmethod
    def _classify_depth_position(mean_depth: float) -> str:
        """
        Map a mean depth value to a human-readable position label.

        Thresholds are taken from constants (DEPTH_SPACIOUS, DEPTH_COZY):
          - ``>= DEPTH_SPACIOUS`` → "far"   (deeper / farther from camera)
          - ``>= DEPTH_COZY``    → "mid"
          - ``<  DEPTH_COZY``    → "near"   (shallower / closer to camera)

        Note: MiDaS depth is inverted — higher value = closer to camera.
        Here we use the convention: higher normalised depth = closer.

        Args:
            mean_depth: Mean depth value in [0, 1].

        Returns:
            One of "near", "mid", "far".
        """
        if mean_depth >= DEPTH_SPACIOUS:
            return "near"
        elif mean_depth >= DEPTH_COZY:
            return "mid"
        else:
            return "far"

    @staticmethod
    def _analyze_spatial_relationships(
        objects: List[Dict[str, Any]],
        depth_map: np.ndarray,
    ) -> Dict[str, float]:
        """
        Summarise the overall depth statistics for the frame.

        Args:
            objects:   List of object dicts (used for future extension).
            depth_map: Depth map for this frame.

        Returns:
            Dict with "mean", "min", "max" depth values for the frame.
        """
        return {
            "mean": float(np.mean(depth_map)),
            "min": float(np.min(depth_map)),
            "max": float(np.max(depth_map)),
        }

    @staticmethod
    def _box_to_mask(box: np.ndarray, height: int, width: int) -> np.ndarray:
        """
        Create a box-shaped binary mask as a fallback when no SAM mask exists.

        Args:
            box:    Bounding box [x1, y1, x2, y2].
            height: Frame height in pixels.
            width:  Frame width in pixels.

        Returns:
            Binary np.ndarray (H, W), dtype bool.
        """
        x1, y1, x2, y2 = (int(v) for v in box)
        x1, x2 = max(0, x1), min(width, x2)
        y1, y2 = max(0, y1), min(height, y2)
        mask = np.zeros((height, width), dtype=bool)
        mask[y1:y2, x1:x2] = True
        return mask
