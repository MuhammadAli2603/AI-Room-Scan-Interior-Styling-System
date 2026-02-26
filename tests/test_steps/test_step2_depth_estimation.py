"""
Tests for Step 2 (Depth Estimation) and the MiDaSWrapper.

Strategy:
    - MiDaSWrapper._load_model() is patched so torch.hub.load is never called.
      A synthetic model is injected instead (a simple identity-like nn.Module).
    - All tests run on CPU with no network access or model downloads.
"""

import logging
from typing import List
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
import torch.nn as nn

from src.config.settings import Config
from src.models.depth_model import MiDaSWrapper
from src.pipeline.context import PipelineContext
from src.pipeline.exceptions import (
    InputValidationError,
    ModelLoadError,
    PipelineExecutionError,
)
from src.steps.step2_depth_estimation import DepthEstimator

# ── Helpers ────────────────────────────────────────────────────────────────


class _FakeMiDaS(nn.Module):
    """
    Minimal fake MiDaS that outputs a tensor matching the real model's output
    shape: (B, H, W) — no channel dimension, just batch × height × width.
    The real MiDaS returns a 3-D tensor; the predict() method adds the channel
    dim via unsqueeze(1) before calling interpolate().
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Real MiDaS output shape: (B, H, W) — depth values per pixel
        B = x.shape[0]
        return torch.ones(B, 32, 32)


def _fake_transform(image: np.ndarray) -> torch.Tensor:
    """Minimal transform: convert numpy (H,W,3) → float tensor (3, H, W)."""
    return torch.from_numpy(image.transpose(2, 0, 1)).float() / 255.0


def _make_wrapper_with_mock_model() -> MiDaSWrapper:
    """Return a MiDaSWrapper that has a fake model pre-loaded."""
    wrapper = MiDaSWrapper(model_type="DPT_Large")
    wrapper._model = _FakeMiDaS()
    wrapper._model.eval()
    wrapper._transform = _fake_transform
    return wrapper


def _make_frames(count: int = 2, h: int = 64, w: int = 64) -> List[np.ndarray]:
    """Create a list of synthetic RGB frames."""
    return [np.random.randint(0, 255, (h, w, 3), dtype=np.uint8) for _ in range(count)]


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
    return logging.getLogger("test.step2")


@pytest.fixture
def step(config, logger):
    s = DepthEstimator(config, logger)
    # Inject fake model so no torch.hub download occurs
    s.model_wrapper = _make_wrapper_with_mock_model()
    return s


def _make_context(frames=None) -> PipelineContext:
    ctx = PipelineContext()
    if frames is not None:
        ctx.update("frames", frames)
    return ctx


# ── MiDaSWrapper unit tests ────────────────────────────────────────────────


class TestMiDaSWrapper:
    def test_is_not_loaded_before_predict(self):
        wrapper = MiDaSWrapper()
        assert wrapper.is_loaded() is False

    def test_is_loaded_after_predict_with_mock(self):
        wrapper = _make_wrapper_with_mock_model()
        frame = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
        wrapper.predict(frame)
        assert wrapper.is_loaded() is True

    def test_predict_returns_2d_float32_array(self):
        wrapper = _make_wrapper_with_mock_model()
        frame = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
        depth = wrapper.predict(frame)
        assert isinstance(depth, np.ndarray)
        assert depth.ndim == 2
        assert depth.dtype == np.float32

    def test_predict_output_matches_input_shape(self):
        wrapper = _make_wrapper_with_mock_model()
        frame = np.random.randint(0, 255, (128, 96, 3), dtype=np.uint8)
        depth = wrapper.predict(frame)
        assert depth.shape == (128, 96)

    def test_predict_values_in_0_to_1(self):
        wrapper = _make_wrapper_with_mock_model()
        frame = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
        depth = wrapper.predict(frame)
        assert float(depth.min()) >= 0.0
        assert float(depth.max()) <= 1.0

    def test_predict_raises_on_wrong_shape(self):
        wrapper = _make_wrapper_with_mock_model()
        bad_frame = np.zeros((64, 64), dtype=np.uint8)  # missing channel dim
        with pytest.raises(ValueError, match="Expected RGB frame"):
            wrapper.predict(bad_frame)

    def test_normalise_uniform_returns_zeros(self):
        """Flat depth (all same value) should not cause divide-by-zero."""
        uniform = np.full((32, 32), 5.0, dtype=np.float32)
        result = MiDaSWrapper._normalise(uniform)
        assert float(result.max()) == 0.0

    def test_normalise_scales_to_01(self):
        raw = np.array([[0.0, 50.0], [100.0, 200.0]], dtype=np.float32)
        result = MiDaSWrapper._normalise(raw)
        assert abs(float(result.min()) - 0.0) < 1e-5
        assert abs(float(result.max()) - 1.0) < 1e-5

    def test_load_model_raises_model_load_error_on_failure(self):
        """If torch.hub.load raises, wrap it as ModelLoadError."""
        wrapper = MiDaSWrapper(model_type="DPT_Large")
        with patch("torch.hub.load", side_effect=RuntimeError("network error")):
            with pytest.raises(ModelLoadError, match="Failed to load MiDaS"):
                wrapper._load_model()


# ── DepthEstimator step tests ──────────────────────────────────────────────


class TestDepthEstimatorValidation:
    def test_raises_when_frames_missing(self, step):
        ctx = _make_context()  # no "frames"
        with pytest.raises(InputValidationError, match="frames"):
            step.validate_input(ctx)

    def test_raises_when_frames_empty(self, step):
        ctx = _make_context(frames=[])
        with pytest.raises(InputValidationError, match="empty"):
            step.validate_input(ctx)

    def test_passes_with_valid_frames(self, step):
        ctx = _make_context(frames=_make_frames(2))
        assert step.validate_input(ctx) is True


class TestDepthEstimatorExecute:
    def test_returns_list_of_depth_maps(self, step):
        frames = _make_frames(3)
        ctx = _make_context(frames)
        result = step.execute(ctx)
        assert isinstance(result, list)
        assert len(result) == 3

    def test_depth_maps_are_2d_float32(self, step):
        frames = _make_frames(2, h=64, w=64)
        ctx = _make_context(frames)
        depth_maps = step.execute(ctx)
        for dm in depth_maps:
            assert dm.ndim == 2
            assert dm.dtype == np.float32

    def test_depth_map_shape_matches_frame(self, step):
        frames = _make_frames(2, h=512, w=512)
        ctx = _make_context(frames)
        depth_maps = step.execute(ctx)
        for frame, dm in zip(frames, depth_maps):
            h, w = frame.shape[:2]
            assert dm.shape == (h, w)

    def test_depth_values_in_range_0_1(self, step):
        frames = _make_frames(2)
        ctx = _make_context(frames)
        depth_maps = step.execute(ctx)
        for dm in depth_maps:
            assert float(dm.min()) >= 0.0
            assert float(dm.max()) <= 1.0

    def test_single_frame_returns_one_map(self, step):
        frames = _make_frames(1)
        ctx = _make_context(frames)
        result = step.execute(ctx)
        assert len(result) == 1

    def test_raises_pipeline_error_on_model_failure(self, config, logger):
        """If model.predict() raises, PipelineExecutionError is raised."""
        s = DepthEstimator(config, logger)
        s.model_wrapper = MagicMock()
        s.model_wrapper.predict.side_effect = RuntimeError("GPU OOM")

        ctx = _make_context(_make_frames(1))
        with pytest.raises(PipelineExecutionError, match="Depth estimation failed"):
            s.execute(ctx)

    def test_output_key_is_depth_maps(self, step):
        assert step.output_key == "depth_maps"

    def test_step_name(self, step):
        assert step.name == "Depth Estimation"
