"""
Tests for Step 4 (Segmentation) and SegmentationResult.

Strategy:
    - HuggingFaceAPIClient is patched so no real API calls are made.
    - Fake SAM results use MagicMock objects with a .mask PIL Image attribute.
    - All tests run without network access.
"""

import logging
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from PIL import Image

from src.config.settings import Config
from src.models.detection_model import DetectionResult
from src.pipeline.context import PipelineContext
from src.pipeline.exceptions import InputValidationError
from src.steps.step4_segmentation import SegmentationResult, Segmenter

# ── Helpers ────────────────────────────────────────────────────────────────


def _make_pil_mask(height=64, width=64, fill=True) -> Image.Image:
    """Return a PIL Image (mode 'L') as a binary mask."""
    value = 255 if fill else 0
    return Image.fromarray(np.full((height, width), value, dtype=np.uint8), mode="L")


def _make_fake_sam_segment(label="chair", fill=True, h=64, w=64) -> MagicMock:
    """Return a mock SAM segment with a .mask PIL Image attribute."""
    seg = MagicMock()
    seg.label = label
    seg.score = 0.9
    seg.mask = _make_pil_mask(h, w, fill=fill)
    return seg


def _make_frames(count=2, h=64, w=64):
    return [np.random.randint(0, 255, (h, w, 3), dtype=np.uint8) for _ in range(count)]


def _make_detection(boxes=None, labels=None, scores=None, frame_index=0):
    boxes = boxes or []
    labels = labels or []
    scores = scores or []
    return DetectionResult(
        frame_index=frame_index, boxes=boxes, labels=labels, scores=scores
    )


def _make_chair_detection(frame_index=0):
    box = np.array([10.0, 10.0, 50.0, 50.0], dtype=np.float32)
    return _make_detection(
        boxes=[box], labels=["chair"], scores=[0.9], frame_index=frame_index
    )


def _make_context(frames=None, detections=None):
    ctx = PipelineContext()
    if frames is not None:
        ctx.update("frames", frames)
    if detections is not None:
        ctx.update("detections", detections)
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
    return logging.getLogger("test.step4")


@pytest.fixture
def mock_api_client():
    """Mock HuggingFaceAPIClient whose segment_image returns one fake segment."""
    client = MagicMock()
    client.segment_image.return_value = [_make_fake_sam_segment()]
    return client


@pytest.fixture
def step(config, logger, mock_api_client):
    """Segmenter with the API client replaced by a mock."""
    with patch(
        "src.steps.step4_segmentation.HuggingFaceAPIClient",
        return_value=mock_api_client,
    ):
        s = Segmenter(config, logger)
        s.api_client = mock_api_client
    return s


# ── SegmentationResult dataclass tests ────────────────────────────────────


class TestSegmentationResult:
    def test_empty_result_is_empty(self):
        r = SegmentationResult(frame_index=0)
        assert r.is_empty() is True
        assert len(r) == 0

    def test_result_with_masks(self):
        mask = np.zeros((64, 64), dtype=bool)
        r = SegmentationResult(
            frame_index=1,
            masks=[{"mask": mask, "label": "chair", "box": np.array([0, 0, 10, 10])}],
        )
        assert not r.is_empty()
        assert len(r) == 1

    def test_frame_index_stored(self):
        r = SegmentationResult(frame_index=5)
        assert r.frame_index == 5


# ── Segmenter validation tests ─────────────────────────────────────────────


class TestSegmenterValidation:
    def test_raises_when_frames_missing(self, step):
        ctx = _make_context()
        with pytest.raises(InputValidationError, match="frames"):
            step.validate_input(ctx)

    def test_raises_when_detections_missing(self, step):
        ctx = _make_context(frames=_make_frames(1))
        with pytest.raises(InputValidationError, match="detections"):
            step.validate_input(ctx)

    def test_raises_when_frames_empty(self, step):
        ctx = _make_context(frames=[], detections=[_make_chair_detection()])
        with pytest.raises(InputValidationError, match="empty"):
            step.validate_input(ctx)

    def test_raises_when_detections_empty(self, step):
        ctx = _make_context(frames=_make_frames(1), detections=[])
        with pytest.raises(InputValidationError, match="empty"):
            step.validate_input(ctx)

    def test_passes_with_valid_inputs(self, step):
        ctx = _make_context(
            frames=_make_frames(2),
            detections=[_make_chair_detection(0), _make_chair_detection(1)],
        )
        assert step.validate_input(ctx) is True


# ── Segmenter execute tests ────────────────────────────────────────────────


class TestSegmenterExecute:
    def test_returns_one_result_per_frame(self, step, mock_api_client):
        frames = _make_frames(3)
        detections = [_make_chair_detection(i) for i in range(3)]
        ctx = _make_context(frames, detections)
        results = step.execute(ctx)
        assert len(results) == 3

    def test_results_are_segmentation_result_instances(self, step):
        frames = _make_frames(2)
        detections = [_make_chair_detection(i) for i in range(2)]
        ctx = _make_context(frames, detections)
        results = step.execute(ctx)
        for r in results:
            assert isinstance(r, SegmentationResult)

    def test_frame_index_matches_position(self, step):
        frames = _make_frames(3)
        detections = [_make_chair_detection(i) for i in range(3)]
        ctx = _make_context(frames, detections)
        results = step.execute(ctx)
        for i, r in enumerate(results):
            assert r.frame_index == i

    def test_mask_dict_has_required_keys(self, step):
        frames = _make_frames(1)
        detections = [_make_chair_detection(0)]
        ctx = _make_context(frames, detections)
        results = step.execute(ctx)
        mask_dict = results[0].masks[0]
        assert "mask" in mask_dict
        assert "label" in mask_dict
        assert "box" in mask_dict

    def test_empty_detection_produces_empty_segmentation(self, step):
        frames = _make_frames(1)
        detections = [_make_detection(frame_index=0)]  # no boxes
        ctx = _make_context(frames, detections)
        results = step.execute(ctx)
        assert results[0].is_empty()

    def test_api_called_once_per_object(self, step, mock_api_client):
        frames = _make_frames(1)
        box1 = np.array([0.0, 0.0, 30.0, 30.0], dtype=np.float32)
        box2 = np.array([30.0, 30.0, 60.0, 60.0], dtype=np.float32)
        detection = DetectionResult(
            frame_index=0,
            boxes=[box1, box2],
            labels=["chair", "couch"],
            scores=[0.9, 0.8],
        )
        ctx = _make_context(frames, [detection])
        step.execute(ctx)
        assert mock_api_client.segment_image.call_count == 2

    def test_api_failure_for_one_object_does_not_abort_frame(
        self, step, mock_api_client
    ):
        """If SAM fails for one object, the other should still be segmented."""
        mock_api_client.segment_image.side_effect = [
            RuntimeError("API error"),  # first object fails
            [_make_fake_sam_segment(label="couch")],  # second succeeds
        ]

        frames = _make_frames(1)
        box1 = np.array([0.0, 0.0, 20.0, 20.0], dtype=np.float32)
        box2 = np.array([20.0, 20.0, 60.0, 60.0], dtype=np.float32)
        detection = DetectionResult(
            frame_index=0,
            boxes=[box1, box2],
            labels=["chair", "couch"],
            scores=[0.9, 0.8],
        )
        ctx = _make_context(frames, [detection])
        results = step.execute(ctx)
        # Only the couch mask should be present (chair failed)
        assert len(results[0].masks) == 1
        assert results[0].masks[0]["label"] == "couch"

    def test_output_key_is_segmentations(self, step):
        assert step.output_key == "segmentations"

    def test_step_name(self, step):
        assert step.name == "Segmentation"


# ── _extract_mask_from_result tests ───────────────────────────────────────


class TestExtractMaskFromResult:
    def test_empty_result_returns_box_mask(self):
        box = np.array([10.0, 10.0, 30.0, 30.0])
        mask = Segmenter._extract_mask_from_result([], box, height=64, width=64)
        assert mask.shape == (64, 64)
        assert mask.dtype == bool
        # Inside the box should be True
        assert mask[15, 15] is np.bool_(True)
        # Outside the box should be False
        assert mask[0, 0] is np.bool_(False)

    def test_none_result_returns_box_mask(self):
        box = np.array([5.0, 5.0, 20.0, 20.0])
        mask = Segmenter._extract_mask_from_result(None, box, height=64, width=64)
        assert mask.shape == (64, 64)
        assert mask.dtype == bool

    def test_valid_segment_used_as_mask(self):
        h, w = 64, 64
        box = np.array([0.0, 0.0, 64.0, 64.0])
        seg = _make_fake_sam_segment(fill=True, h=h, w=w)
        mask = Segmenter._extract_mask_from_result([seg], box, height=h, width=w)
        assert mask.shape == (h, w)
        assert mask.dtype == bool
        assert mask.all()  # All pixels should be True (filled mask)

    def test_best_overlap_mask_is_selected(self):
        """The segment covering more of the box should be chosen."""
        h, w = 64, 64
        box = np.array([0.0, 0.0, 32.0, 32.0])  # top-left quadrant

        # Segment A: fills entire image
        seg_a = MagicMock()
        seg_a.mask = Image.fromarray(np.full((h, w), 255, dtype=np.uint8), mode="L")

        # Segment B: fills only bottom-right quadrant (minimal overlap with box)
        arr_b = np.zeros((h, w), dtype=np.uint8)
        arr_b[32:, 32:] = 255
        seg_b = MagicMock()
        seg_b.mask = Image.fromarray(arr_b, mode="L")

        mask = Segmenter._extract_mask_from_result(
            [seg_b, seg_a], box, height=h, width=w
        )
        # seg_a has the most overlap; the resulting mask should be all-True
        assert mask.all()

    def test_segment_without_mask_attribute_is_skipped(self):
        h, w = 64, 64
        box = np.array([5.0, 5.0, 30.0, 30.0])
        seg = MagicMock()
        del seg.mask  # no .mask attribute → getattr returns DEFAULT (MagicMock default)
        seg.configure_mock(**{"mask": None})
        mask = Segmenter._extract_mask_from_result([seg], box, height=h, width=w)
        # Falls back to box mask
        assert mask.shape == (h, w)
