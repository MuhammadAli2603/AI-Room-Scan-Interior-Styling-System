"""
Tests for Step 7 (Image Generation).

Strategy:
    - HuggingFaceAPIClient is always mocked — no real API calls.
    - Verify generated output shape, fallback behaviour, and retry logic.
"""

import logging
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from PIL import Image

from src.config.settings import Config
from src.pipeline.context import PipelineContext
from src.pipeline.exceptions import InputValidationError
from src.steps.step7_image_generation import ImageGenerator

# ── Helpers ────────────────────────────────────────────────────────────────

H, W = 64, 64


def _make_frame(value: int = 100) -> np.ndarray:
    return np.full((H, W, 3), value, dtype=np.uint8)


def _make_pil_image(value: int = 200) -> Image.Image:
    arr = np.full((H, W, 3), value, dtype=np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _make_config(tmp_path) -> Config:
    return Config(
        input_path=str(tmp_path),
        output_dir=str(tmp_path),
        style_mode="generic",
        hf_token="hf_test",
    )


def _make_context(**kwargs) -> PipelineContext:
    ctx = PipelineContext()
    for k, v in kwargs.items():
        ctx.update(k, v)
    return ctx


def _make_generator(config, mock_client=None) -> ImageGenerator:
    logger = logging.getLogger("test")
    client = mock_client or MagicMock()
    return ImageGenerator(config=config, logger=logger, api_client=client)


# ── Fixtures ───────────────────────────────────────────────────────────────


@pytest.fixture
def tmp_config(tmp_path):
    return _make_config(tmp_path)


@pytest.fixture
def mock_client():
    client = MagicMock()
    client.text_to_image.return_value = _make_pil_image(200)
    return client


# ── validate_input ─────────────────────────────────────────────────────────


class TestValidateInput:

    def test_raises_if_prompts_missing(self, tmp_config):
        gen = _make_generator(tmp_config)
        ctx = _make_context(frames=[_make_frame()])
        with pytest.raises(InputValidationError, match="prompts"):
            gen.validate_input(ctx)

    def test_raises_if_frames_missing(self, tmp_config):
        gen = _make_generator(tmp_config)
        ctx = _make_context(prompts=[("pos", "neg")])
        with pytest.raises(InputValidationError, match="frames"):
            gen.validate_input(ctx)

    def test_raises_if_prompts_empty(self, tmp_config):
        gen = _make_generator(tmp_config)
        ctx = _make_context(prompts=[], frames=[_make_frame()])
        with pytest.raises(InputValidationError, match="empty"):
            gen.validate_input(ctx)

    def test_raises_if_frames_empty(self, tmp_config):
        gen = _make_generator(tmp_config)
        ctx = _make_context(prompts=[("pos", "neg")], frames=[])
        with pytest.raises(InputValidationError, match="empty"):
            gen.validate_input(ctx)

    def test_raises_on_length_mismatch(self, tmp_config):
        gen = _make_generator(tmp_config)
        ctx = _make_context(
            prompts=[("pos", "neg"), ("pos2", "neg2")],
            frames=[_make_frame()],
        )
        with pytest.raises(InputValidationError, match="mismatch"):
            gen.validate_input(ctx)

    def test_passes_with_valid_input(self, tmp_config, mock_client):
        gen = _make_generator(tmp_config, mock_client)
        ctx = _make_context(prompts=[("pos", "neg")], frames=[_make_frame()])
        assert gen.validate_input(ctx) is True


# ── execute — happy path ────────────────────────────────────────────────────


class TestExecuteHappyPath:

    def test_returns_one_image_per_frame(self, tmp_config, mock_client):
        gen = _make_generator(tmp_config, mock_client)
        frames = [_make_frame(i * 10) for i in range(3)]
        prompts = [("pos", "neg")] * 3
        ctx = _make_context(prompts=prompts, frames=frames)

        result = gen.execute(ctx)

        assert len(result) == 3
        assert mock_client.text_to_image.call_count == 3

    def test_output_is_numpy_array(self, tmp_config, mock_client):
        gen = _make_generator(tmp_config, mock_client)
        ctx = _make_context(prompts=[("pos", "neg")], frames=[_make_frame()])
        result = gen.execute(ctx)
        assert isinstance(result[0], np.ndarray)

    def test_output_shape_matches_pil_image(self, tmp_config, mock_client):
        gen = _make_generator(tmp_config, mock_client)
        ctx = _make_context(prompts=[("pos", "neg")], frames=[_make_frame()])
        result = gen.execute(ctx)
        # PIL 64x64 → np.ndarray (64, 64, 3)
        assert result[0].shape == (H, W, 3)

    def test_negative_prompt_passed_to_api(self, tmp_config, mock_client):
        gen = _make_generator(tmp_config, mock_client)
        ctx = _make_context(
            prompts=[("positive text", "negative text")],
            frames=[_make_frame()],
        )
        gen.execute(ctx)
        call_kwargs = mock_client.text_to_image.call_args
        assert call_kwargs.kwargs.get("negative_prompt") == "negative text"

    def test_positive_prompt_passed_to_api(self, tmp_config, mock_client):
        gen = _make_generator(tmp_config, mock_client)
        ctx = _make_context(
            prompts=[("positive text", "negative text")],
            frames=[_make_frame()],
        )
        gen.execute(ctx)
        call_kwargs = mock_client.text_to_image.call_args
        assert call_kwargs.kwargs.get("prompt") == "positive text"


# ── execute — fallback behaviour ───────────────────────────────────────────


class TestFallbackOnAPIFailure:

    def test_falls_back_to_original_frame_on_failure(self, tmp_config):
        failing_client = MagicMock()
        failing_client.text_to_image.side_effect = RuntimeError("API down")
        gen = _make_generator(tmp_config, failing_client)

        original = _make_frame(42)
        ctx = _make_context(prompts=[("pos", "neg")], frames=[original])

        with patch("time.sleep"):  # skip retry waits
            result = gen.execute(ctx)

        assert len(result) == 1
        np.testing.assert_array_equal(result[0], original)

    def test_fallback_does_not_abort_pipeline(self, tmp_config):
        """Failure on one frame should not prevent other frames from generating."""
        from src.config.constants import API_RETRY_COUNT

        ok_client = MagicMock()
        # Frame 0 exhausts all retries; frame 1 succeeds on first attempt
        ok_client.text_to_image.side_effect = [
            RuntimeError("fail")
        ] * API_RETRY_COUNT + [_make_pil_image(200)]
        gen = _make_generator(tmp_config, ok_client)
        frames = [_make_frame(1), _make_frame(2)]
        ctx = _make_context(prompts=[("p", "n"), ("p", "n")], frames=frames)

        with patch("time.sleep"):
            result = gen.execute(ctx)

        assert len(result) == 2
        # First frame falls back; second generates successfully
        np.testing.assert_array_equal(result[0], frames[0])
        assert result[1].shape == (H, W, 3)


# ── _generate_with_retry ───────────────────────────────────────────────────


class TestGenerateWithRetry:

    def test_succeeds_on_first_attempt(self, tmp_config, mock_client):
        gen = _make_generator(tmp_config, mock_client)
        result = gen._generate_with_retry("pos", "neg", model="model-id")
        assert isinstance(result, np.ndarray)
        assert mock_client.text_to_image.call_count == 1

    def test_retries_on_failure_then_succeeds(self, tmp_config):
        client = MagicMock()
        client.text_to_image.side_effect = [
            RuntimeError("transient"),
            _make_pil_image(200),
        ]
        gen = _make_generator(tmp_config, client)

        with patch("time.sleep"):
            result = gen._generate_with_retry("pos", "neg", model="model-id")

        assert client.text_to_image.call_count == 2
        assert isinstance(result, np.ndarray)

    def test_raises_after_all_retries_exhausted(self, tmp_config):
        client = MagicMock()
        client.text_to_image.side_effect = RuntimeError("always fails")
        gen = _make_generator(tmp_config, client)

        with patch("time.sleep"):
            with pytest.raises(RuntimeError, match="always fails"):
                gen._generate_with_retry("pos", "neg", model="model-id")

    def test_retry_count_matches_api_retry_count(self, tmp_config):
        from src.config.constants import API_RETRY_COUNT

        client = MagicMock()
        client.text_to_image.side_effect = RuntimeError("fail")
        gen = _make_generator(tmp_config, client)

        with patch("time.sleep"):
            with pytest.raises(RuntimeError):
                gen._generate_with_retry("pos", "neg", model="model-id")

        assert client.text_to_image.call_count == API_RETRY_COUNT
