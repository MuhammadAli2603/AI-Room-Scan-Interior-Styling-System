"""
YOLOv8 object detection model wrapper.

Wraps Ultralytics YOLOv8 nano model. Filters detections to furniture-relevant
COCO classes and applies the configured confidence threshold.

The model auto-downloads (~6MB) from Ultralytics on first use.

References:
    TechStack.md Section 6.2 (YOLOv8 model specs and class IDs)
    SDD Section 4.2.3 (_load_model, _filter_detections pseudocode)
"""

import logging
from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np

from src.config.constants import (
    DETECTION_THRESHOLD,
    FURNITURE_CLASS_IDS,
    YOLO_MODEL_NAME,
)
from src.pipeline.exceptions import ModelLoadError

logger = logging.getLogger(__name__)


@dataclass
class DetectionResult:
    """
    Object detection output for a single frame.

    Attributes:
        frame_index: Zero-based index of the source frame.
        boxes: List of bounding boxes, each as np.ndarray [x1, y1, x2, y2].
        labels: Human-readable class label for each detection (e.g. 'chair').
        scores: Confidence score [0, 1] for each detection.
    """

    frame_index: int
    boxes: List[np.ndarray] = field(default_factory=list)
    labels: List[str] = field(default_factory=list)
    scores: List[float] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.labels)

    def is_empty(self) -> bool:
        """Return True if no objects were detected."""
        return len(self.labels) == 0


class YOLOWrapper:
    """
    Wrapper around Ultralytics YOLOv8 for furniture detection.

    Loads yolov8n.pt (nano, ~6MB) on construction. Detections are
    filtered to FURNITURE_CLASS_IDS and to the configured confidence
    threshold before being returned.

    Attributes:
        model_name: Filename of the YOLO model weights.
        threshold: Minimum confidence score to keep a detection.
        _model: Loaded Ultralytics YOLO model instance.
    """

    def __init__(
        self,
        model_name: str = YOLO_MODEL_NAME,
        threshold: float = DETECTION_THRESHOLD,
    ) -> None:
        """
        Load the YOLOv8 model.

        Args:
            model_name: YOLO model filename. Will auto-download if absent.
            threshold: Minimum confidence score (0-1) to include a detection.

        Raises:
            ModelLoadError: If the model cannot be loaded.
        """
        self.model_name = model_name
        self.threshold = threshold
        self._model = self._load_model()

    # ── Public API ─────────────────────────────────────────────────────────

    def detect(self, frame: np.ndarray) -> Dict:
        """
        Run YOLO on a single RGB frame and return filtered detections.

        Args:
            frame: RGB image as np.ndarray (H, W, 3), dtype uint8.

        Returns:
            Dict with keys:
                "boxes"  (List[np.ndarray]): [x1, y1, x2, y2] per detection.
                "labels" (List[str]):        Class label per detection.
                "scores" (List[float]):      Confidence score per detection.

        Raises:
            ValueError: If the frame has an unexpected shape.
        """
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(f"Expected RGB frame (H, W, 3), got shape {frame.shape}")

        results = self._model(frame, verbose=False)
        return self._filter_detections(results[0])

    # ── Private helpers ────────────────────────────────────────────────────

    def _load_model(self):
        """
        Load the YOLOv8 model from Ultralytics.

        Returns:
            Loaded YOLO model instance.

        Raises:
            ModelLoadError: On any failure during model loading.
        """
        try:
            from ultralytics import YOLO

            logger.info("Loading YOLO model '%s'...", self.model_name)
            model = YOLO(self.model_name)
            logger.info("YOLO model '%s' loaded successfully.", self.model_name)
            return model
        except Exception as exc:
            raise ModelLoadError(
                f"Failed to load YOLO model '{self.model_name}': {exc}"
            ) from exc

    def _filter_detections(self, result) -> Dict:
        """
        Filter raw YOLO result to furniture-relevant classes above threshold.

        Args:
            result: Single Ultralytics Results object for one frame.

        Returns:
            Dict with "boxes", "labels", "scores" lists (may be empty).
        """
        filtered: Dict = {"boxes": [], "labels": [], "scores": []}

        if result.boxes is None:
            return filtered

        for box in result.boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])

            if class_id in FURNITURE_CLASS_IDS and confidence >= self.threshold:
                filtered["boxes"].append(box.xyxy[0].cpu().numpy())
                filtered["labels"].append(FURNITURE_CLASS_IDS[class_id])
                filtered["scores"].append(confidence)

        return filtered
