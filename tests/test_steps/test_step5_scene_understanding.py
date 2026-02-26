"""
Tests for Step 5 (Scene Understanding) and SceneAnalyzer.

Strategy:
    - All inputs are synthetic numpy arrays and mock dataclasses.
    - No model downloads, no API calls.
"""

import logging

import numpy as np
import pytest

from src.config.constants import DEPTH_COZY, DEPTH_SPACIOUS
from src.config.settings import Config
from src.models.detection_model import DetectionResult
from src.pipeline.context import PipelineContext
from src.pipeline.exceptions import InputValidationError
from src.steps.step4_segmentation import SegmentationResult
from src.steps.step5_scene_understanding import SceneAnalyzer

# ── Helpers ────────────────────────────────────────────────────────────────

H, W = 64, 64


def _make_frames(count=2):
    return [np.random.randint(0, 255, (H, W, 3), dtype=np.uint8) for _ in range(count)]


def _make_depth_maps(count=2, value=0.5):
    return [np.full((H, W), value, dtype=np.float32) for _ in range(count)]


def _make_detection(boxes=None, labels=None, frame_index=0):
    boxes = boxes or []
    labels = labels or []
    scores = [0.9] * len(labels)
    return DetectionResult(
        frame_index=frame_index, boxes=boxes, labels=labels, scores=scores
    )


def _make_chair_detection(frame_index=0):
    box = np.array([5.0, 5.0, 40.0, 40.0], dtype=np.float32)
    return _make_detection(boxes=[box], labels=["chair"], frame_index=frame_index)


def _make_segmentation(masks=None, frame_index=0):
    masks = masks or []
    return SegmentationResult(frame_index=frame_index, masks=masks)


def _make_chair_mask():
    mask = np.zeros((H, W), dtype=bool)
    mask[5:40, 5:40] = True
    return mask


def _make_context(**kwargs):
    ctx = PipelineContext()
    for key, value in kwargs.items():
        ctx.update(key, value)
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
    return logging.getLogger("test.step5")


@pytest.fixture
def step(config, logger):
    return SceneAnalyzer(config, logger)


# ── Validation tests ───────────────────────────────────────────────────────


class TestSceneAnalyzerValidation:
    @pytest.mark.parametrize(
        "missing_key", ["frames", "depth_maps", "detections", "segmentations"]
    )
    def test_raises_when_key_missing(self, step, missing_key):
        all_keys = {
            "frames": _make_frames(1),
            "depth_maps": _make_depth_maps(1),
            "detections": [_make_chair_detection()],
            "segmentations": [_make_segmentation()],
        }
        del all_keys[missing_key]
        ctx = _make_context(**all_keys)
        with pytest.raises(InputValidationError):
            step.validate_input(ctx)

    def test_raises_when_frames_empty(self, step):
        ctx = _make_context(
            frames=[],
            depth_maps=_make_depth_maps(1),
            detections=[_make_chair_detection()],
            segmentations=[_make_segmentation()],
        )
        with pytest.raises(InputValidationError, match="empty"):
            step.validate_input(ctx)

    def test_passes_with_valid_context(self, step):
        ctx = _make_context(
            frames=_make_frames(2),
            depth_maps=_make_depth_maps(2),
            detections=[_make_chair_detection(i) for i in range(2)],
            segmentations=[_make_segmentation(frame_index=i) for i in range(2)],
        )
        assert step.validate_input(ctx) is True


# ── Execute tests ──────────────────────────────────────────────────────────


class TestSceneAnalyzerExecute:
    def test_returns_one_scene_per_frame(self, step):
        ctx = _make_context(
            frames=_make_frames(3),
            depth_maps=_make_depth_maps(3),
            detections=[_make_chair_detection(i) for i in range(3)],
            segmentations=[_make_segmentation(frame_index=i) for i in range(3)],
        )
        result = step.execute(ctx)
        assert len(result) == 3

    def test_scene_dict_has_required_keys(self, step):
        ctx = _make_context(
            frames=_make_frames(1),
            depth_maps=_make_depth_maps(1),
            detections=[_make_chair_detection()],
            segmentations=[_make_segmentation()],
        )
        scene = step.execute(ctx)[0]
        assert "frame_index" in scene
        assert "objects" in scene
        assert "depth_summary" in scene
        assert "object_labels" in scene

    def test_frame_index_matches_position(self, step):
        ctx = _make_context(
            frames=_make_frames(3),
            depth_maps=_make_depth_maps(3),
            detections=[_make_detection(frame_index=i) for i in range(3)],
            segmentations=[_make_segmentation(frame_index=i) for i in range(3)],
        )
        result = step.execute(ctx)
        for i, scene in enumerate(result):
            assert scene["frame_index"] == i

    def test_object_labels_match_detections(self, step):
        ctx = _make_context(
            frames=_make_frames(1),
            depth_maps=_make_depth_maps(1),
            detections=[_make_chair_detection()],
            segmentations=[_make_segmentation()],
        )
        scene = step.execute(ctx)[0]
        assert "chair" in scene["object_labels"]

    def test_no_detections_produces_empty_objects_list(self, step):
        ctx = _make_context(
            frames=_make_frames(1),
            depth_maps=_make_depth_maps(1),
            detections=[_make_detection(frame_index=0)],  # no boxes
            segmentations=[_make_segmentation(frame_index=0)],
        )
        scene = step.execute(ctx)[0]
        assert scene["objects"] == []

    def test_depth_summary_has_stats(self, step):
        ctx = _make_context(
            frames=_make_frames(1),
            depth_maps=_make_depth_maps(1, value=0.7),
            detections=[_make_detection(frame_index=0)],
            segmentations=[_make_segmentation(frame_index=0)],
        )
        scene = step.execute(ctx)[0]
        ds = scene["depth_summary"]
        assert "mean" in ds and "min" in ds and "max" in ds
        assert abs(ds["mean"] - 0.7) < 1e-4

    def test_object_dict_has_required_keys(self, step):
        ctx = _make_context(
            frames=_make_frames(1),
            depth_maps=_make_depth_maps(1),
            detections=[_make_chair_detection()],
            segmentations=[_make_segmentation()],
        )
        obj = step.execute(ctx)[0]["objects"][0]
        for key in ("label", "box", "mask", "mean_depth", "depth_position"):
            assert key in obj

    def test_uses_sam_mask_when_available(self, step):
        """If a SAM mask is present it should be used (not the box fallback)."""
        mask = _make_chair_mask()
        seg = _make_segmentation(
            masks=[{"mask": mask, "label": "chair", "box": np.array([5, 5, 40, 40])}],
            frame_index=0,
        )
        ctx = _make_context(
            frames=_make_frames(1),
            depth_maps=_make_depth_maps(1),
            detections=[_make_chair_detection()],
            segmentations=[seg],
        )
        obj = step.execute(ctx)[0]["objects"][0]
        assert np.array_equal(obj["mask"], mask)

    def test_output_key_is_scene_data(self, step):
        assert step.output_key == "scene_data"

    def test_step_name(self, step):
        assert step.name == "Scene Understanding"


# ── _align_mask_with_depth tests ───────────────────────────────────────────


class TestAlignMaskWithDepth:
    def test_full_mask_returns_global_mean(self):
        depth = np.full((H, W), 0.6, dtype=np.float32)
        mask = np.ones((H, W), dtype=bool)
        result = SceneAnalyzer._align_mask_with_depth(mask, depth)
        assert abs(result - 0.6) < 1e-5

    def test_empty_mask_returns_zero(self):
        depth = np.full((H, W), 0.5, dtype=np.float32)
        mask = np.zeros((H, W), dtype=bool)
        result = SceneAnalyzer._align_mask_with_depth(mask, depth)
        assert result == 0.0

    def test_partial_mask_uses_only_covered_pixels(self):
        depth = np.zeros((H, W), dtype=np.float32)
        depth[: H // 2, :] = 0.8  # top half is 0.8
        depth[H // 2 :, :] = 0.2  # bottom half is 0.2
        mask = np.zeros((H, W), dtype=bool)
        mask[: H // 2, :] = True  # only top half
        result = SceneAnalyzer._align_mask_with_depth(mask, depth)
        assert abs(result - 0.8) < 1e-5

    def test_mismatched_shape_returns_depth_mean(self):
        depth = np.full((H, W), 0.5, dtype=np.float32)
        mask = np.ones((H // 2, W // 2), dtype=bool)  # wrong shape
        result = SceneAnalyzer._align_mask_with_depth(mask, depth)
        assert abs(result - 0.5) < 1e-5


# ── _classify_depth_position tests ────────────────────────────────────────


class TestClassifyDepthPosition:
    def test_high_depth_is_near(self):
        assert SceneAnalyzer._classify_depth_position(DEPTH_SPACIOUS) == "near"

    def test_medium_depth_is_mid(self):
        mid_val = (DEPTH_COZY + DEPTH_SPACIOUS) / 2
        assert SceneAnalyzer._classify_depth_position(mid_val) == "mid"

    def test_low_depth_is_far(self):
        assert SceneAnalyzer._classify_depth_position(DEPTH_COZY - 0.01) == "far"

    def test_boundary_depth_cozy_is_mid(self):
        assert SceneAnalyzer._classify_depth_position(DEPTH_COZY) == "mid"

    def test_zero_depth_is_far(self):
        assert SceneAnalyzer._classify_depth_position(0.0) == "far"

    def test_one_depth_is_near(self):
        assert SceneAnalyzer._classify_depth_position(1.0) == "near"


# ── _box_to_mask tests ─────────────────────────────────────────────────────


class TestBoxToMask:
    def test_returns_correct_shape(self):
        box = np.array([5.0, 10.0, 30.0, 50.0])
        mask = SceneAnalyzer._box_to_mask(box, height=H, width=W)
        assert mask.shape == (H, W)
        assert mask.dtype == bool

    def test_pixels_inside_box_are_true(self):
        box = np.array([10.0, 10.0, 40.0, 40.0])
        mask = SceneAnalyzer._box_to_mask(box, height=H, width=W)
        assert mask[20, 20] is np.bool_(True)

    def test_pixels_outside_box_are_false(self):
        box = np.array([10.0, 10.0, 30.0, 30.0])
        mask = SceneAnalyzer._box_to_mask(box, height=H, width=W)
        assert mask[0, 0] is np.bool_(False)

    def test_out_of_bounds_box_clamped(self):
        box = np.array([-5.0, -5.0, 100.0, 100.0])
        mask = SceneAnalyzer._box_to_mask(box, height=H, width=W)
        assert mask.shape == (H, W)
        assert mask.all()  # entire image is inside after clamping
