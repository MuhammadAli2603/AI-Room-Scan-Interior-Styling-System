"""
Tests for Step 3 (Object Detection) and YOLOWrapper / DetectionResult.

Strategy:
    - YOLOWrapper._load_model() is patched to avoid downloading yolov8n.pt.
    - A fake YOLO result object simulates real Ultralytics output format.
    - All tests run without network access.
"""

import logging
from typing import List
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.config.constants import FURNITURE_CLASS_IDS
from src.config.settings import Config
from src.models.detection_model import DetectionResult, YOLOWrapper
from src.pipeline.context import PipelineContext
from src.pipeline.exceptions import (
    InputValidationError,
    ModelLoadError,
    PipelineExecutionError,
)
from src.steps.step3_object_detection import ObjectDetector

# ── Helpers ────────────────────────────────────────────────────────────────


def _make_fake_box(class_id: int, confidence: float, coords=(10, 20, 110, 120)):
    """Create a mock YOLO box object matching Ultralytics API."""
    box = MagicMock()
    box.cls = [class_id]
    box.conf = [confidence]
    xyxy_tensor = MagicMock()
    xyxy_tensor.cpu.return_value.numpy.return_value = np.array(coords, dtype=np.float32)
    box.xyxy = [xyxy_tensor]
    return box


def _make_fake_yolo_result(boxes_data: List[tuple]):
    """
    Create a mock Ultralytics Results object.

    Args:
        boxes_data: List of (class_id, confidence) tuples.
    """
    result = MagicMock()
    result.boxes = [_make_fake_box(cid, conf) for cid, conf in boxes_data]
    return result


def _make_fake_yolo_model(boxes_data: List[tuple]):
    """Return a callable mock that returns fake YOLO results."""
    fake_result = _make_fake_yolo_result(boxes_data)
    mock_model = MagicMock()
    mock_model.return_value = [fake_result]
    return mock_model


def _make_frames(count=2):
    return [
        np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8) for _ in range(count)
    ]


def _make_context(frames=None):
    ctx = PipelineContext()
    if frames is not None:
        ctx.update("frames", frames)
    return ctx


# ── Fixtures ───────────────────────────────────────────────────────────────


@pytest.fixture
def config(tmp_path):
    return Config(
        input_path=str(tmp_path),
        output_dir=str(tmp_path),
        style_mode="generic",
        hf_token="hf_test",
    )


@pytest.fixture
def logger():
    return logging.getLogger("test.step3")


@pytest.fixture
def mock_yolo_model():
    """Fake YOLO that detects one chair (class 56) at confidence 0.9."""
    return _make_fake_yolo_model([(56, 0.9)])  # chair


@pytest.fixture
def step_with_mock(config, logger, mock_yolo_model):
    """ObjectDetector with the YOLO model replaced by a mock."""
    with patch.object(YOLOWrapper, "_load_model", return_value=mock_yolo_model):
        s = ObjectDetector(config, logger)
        s.detector._model = mock_yolo_model
    return s


# ── DetectionResult dataclass tests ───────────────────────────────────────


class TestDetectionResult:
    def test_empty_result_is_empty(self):
        r = DetectionResult(frame_index=0)
        assert r.is_empty() is True
        assert len(r) == 0

    def test_result_with_detections(self):
        box = np.array([0.0, 0.0, 100.0, 100.0])
        r = DetectionResult(
            frame_index=1,
            boxes=[box],
            labels=["chair"],
            scores=[0.95],
        )
        assert not r.is_empty()
        assert len(r) == 1

    def test_frame_index_stored(self):
        r = DetectionResult(frame_index=3)
        assert r.frame_index == 3


# ── YOLOWrapper unit tests ─────────────────────────────────────────────────


class TestYOLOWrapperFilterDetections:
    def test_keeps_furniture_class_above_threshold(self):
        """Chair (class 56) at 0.9 confidence should be kept."""
        with patch.object(YOLOWrapper, "_load_model", return_value=MagicMock()):
            wrapper = YOLOWrapper(threshold=0.5)
            wrapper._model = _make_fake_yolo_model([(56, 0.9)])

        result = _make_fake_yolo_result([(56, 0.9)])
        filtered = wrapper._filter_detections(result)
        assert "chair" in filtered["labels"]
        assert len(filtered["labels"]) == 1

    def test_filters_out_low_confidence(self):
        """Detection below threshold should be excluded."""
        with patch.object(YOLOWrapper, "_load_model", return_value=MagicMock()):
            wrapper = YOLOWrapper(threshold=0.5)
        result = _make_fake_yolo_result([(56, 0.3)])  # chair at 0.3 conf
        filtered = wrapper._filter_detections(result)
        assert filtered["labels"] == []

    def test_filters_out_non_furniture_classes(self):
        """Non-furniture COCO class (e.g. person=0) should be excluded."""
        with patch.object(YOLOWrapper, "_load_model", return_value=MagicMock()):
            wrapper = YOLOWrapper(threshold=0.5)
        result = _make_fake_yolo_result([(0, 0.95)])  # person, not furniture
        filtered = wrapper._filter_detections(result)
        assert filtered["labels"] == []

    def test_all_furniture_classes_recognised(self):
        """Every class in FURNITURE_CLASS_IDS should pass the filter."""
        with patch.object(YOLOWrapper, "_load_model", return_value=MagicMock()):
            wrapper = YOLOWrapper(threshold=0.5)
        for class_id, label in FURNITURE_CLASS_IDS.items():
            result = _make_fake_yolo_result([(class_id, 0.9)])
            filtered = wrapper._filter_detections(result)
            assert (
                label in filtered["labels"]
            ), f"Class {class_id} ({label}) not detected"

    def test_returns_correct_box_coords(self):
        with patch.object(YOLOWrapper, "_load_model", return_value=MagicMock()):
            wrapper = YOLOWrapper(threshold=0.5)
        result = _make_fake_yolo_result([(56, 0.9)])
        filtered = wrapper._filter_detections(result)
        assert len(filtered["boxes"]) == 1
        assert filtered["boxes"][0].shape == (4,)

    def test_empty_boxes_returns_empty_result(self):
        with patch.object(YOLOWrapper, "_load_model", return_value=MagicMock()):
            wrapper = YOLOWrapper(threshold=0.5)
        result = MagicMock()
        result.boxes = None
        filtered = wrapper._filter_detections(result)
        assert filtered == {"boxes": [], "labels": [], "scores": []}

    def test_load_model_raises_model_load_error(self):
        # YOLO is imported locally inside _load_model(), so patch at its source
        with patch("ultralytics.YOLO", side_effect=RuntimeError("fail")):
            with pytest.raises(ModelLoadError, match="Failed to load YOLO"):
                YOLOWrapper()


# ── ObjectDetector step tests ──────────────────────────────────────────────


class TestObjectDetectorValidation:
    def test_raises_when_frames_missing(self, step_with_mock):
        ctx = PipelineContext()
        with pytest.raises(InputValidationError, match="frames"):
            step_with_mock.validate_input(ctx)

    def test_raises_when_frames_empty(self, step_with_mock):
        ctx = _make_context(frames=[])
        with pytest.raises(InputValidationError, match="empty"):
            step_with_mock.validate_input(ctx)

    def test_passes_with_valid_frames(self, step_with_mock):
        ctx = _make_context(_make_frames(2))
        assert step_with_mock.validate_input(ctx) is True


class TestObjectDetectorExecute:
    def test_returns_one_result_per_frame(self, step_with_mock):
        frames = _make_frames(3)
        ctx = _make_context(frames)
        results = step_with_mock.execute(ctx)
        assert len(results) == 3

    def test_results_are_detection_result_instances(self, step_with_mock):
        frames = _make_frames(2)
        ctx = _make_context(frames)
        results = step_with_mock.execute(ctx)
        for r in results:
            assert isinstance(r, DetectionResult)

    def test_frame_index_matches_position(self, step_with_mock):
        frames = _make_frames(3)
        ctx = _make_context(frames)
        results = step_with_mock.execute(ctx)
        for i, r in enumerate(results):
            assert r.frame_index == i

    def test_detected_labels_match_mock(self, step_with_mock):
        """Mock returns chair (class 56) → label should be 'chair'."""
        frames = _make_frames(1)
        ctx = _make_context(frames)
        results = step_with_mock.execute(ctx)
        assert "chair" in results[0].labels

    def test_no_detections_produces_empty_result(self, config, logger):
        """YOLO that returns nothing should produce empty DetectionResult."""
        empty_model = _make_fake_yolo_model([])  # no detections
        with patch.object(YOLOWrapper, "_load_model", return_value=MagicMock()):
            s = ObjectDetector(config, logger)
            s.detector._model = empty_model

        ctx = _make_context(_make_frames(1))
        results = s.execute(ctx)
        assert results[0].is_empty()

    def test_raises_pipeline_error_on_detect_failure(self, config, logger):
        with patch.object(YOLOWrapper, "_load_model", return_value=MagicMock()):
            s = ObjectDetector(config, logger)
            s.detector._model = MagicMock(side_effect=RuntimeError("YOLO crashed"))

        ctx = _make_context(_make_frames(1))
        with pytest.raises(PipelineExecutionError, match="Object detection failed"):
            s.execute(ctx)

    def test_output_key_is_detections(self, step_with_mock):
        assert step_with_mock.output_key == "detections"

    def test_step_name(self, step_with_mock):
        assert step_with_mock.name == "Object Detection"
