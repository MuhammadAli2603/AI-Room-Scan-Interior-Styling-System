"""
Tests for HuggingFaceAPIClient (src/models/api_client.py).

Strategy:
    - InferenceClient is patched at the huggingface_hub import level so no
      real network calls are made.
    - HfHubHTTPError and OverloadedError are monkey-patched where needed so
      retry / rate-limit detection is exercised without live API access.
    - time.sleep is patched throughout so tests run at full speed.
"""

import hashlib
from unittest.mock import MagicMock, call, patch

import pytest
from PIL import Image

from src.models.api_client import HuggingFaceAPIClient
from src.pipeline.exceptions import APIError

# ── Helpers ────────────────────────────────────────────────────────────────


def _make_pil_image() -> Image.Image:
    return Image.new("RGB", (8, 8), color=(100, 150, 200))


def _make_client(mock_inference_client: MagicMock) -> HuggingFaceAPIClient:
    """Return a HuggingFaceAPIClient with a mocked InferenceClient.

    InferenceClient is imported at the top of api_client.py, so we patch it
    at its location in that module's namespace.
    """
    with patch(
        "src.models.api_client.InferenceClient", return_value=mock_inference_client
    ):
        return HuggingFaceAPIClient(token="hf_test")


# ── Fixtures ───────────────────────────────────────────────────────────────


@pytest.fixture
def mock_ic():
    """Mock InferenceClient instance."""
    return MagicMock()


@pytest.fixture
def client(mock_ic):
    return _make_client(mock_ic)


# ── Constructor tests ──────────────────────────────────────────────────────


class TestHuggingFaceAPIClientInit:
    def test_empty_token_raises_api_error(self):
        with pytest.raises(APIError, match="token is required"):
            HuggingFaceAPIClient(token="")

    def test_init_creates_inference_client(self):
        mock_ic_instance = MagicMock()
        # InferenceClient is a module-level name in src.models.api_client
        with patch(
            "src.models.api_client.InferenceClient", return_value=mock_ic_instance
        ) as mock_cls:
            c = HuggingFaceAPIClient(token="hf_abc")
        mock_cls.assert_called_once_with(token="hf_abc")
        assert c.client is mock_ic_instance

    def test_init_creates_empty_cache(self, client):
        assert client.cache == {}

    def test_inference_client_error_raises_api_error(self):
        with patch(
            "src.models.api_client.InferenceClient",
            side_effect=RuntimeError("network down"),
        ):
            with pytest.raises(APIError, match="Failed to initialise"):
                HuggingFaceAPIClient(token="hf_abc")


# ── Cache key tests ────────────────────────────────────────────────────────


class TestGetCacheKey:
    def test_deterministic_output(self):
        k1 = HuggingFaceAPIClient._get_cache_key("hello", "world", 7.5)
        k2 = HuggingFaceAPIClient._get_cache_key("hello", "world", 7.5)
        assert k1 == k2

    def test_different_args_different_keys(self):
        k1 = HuggingFaceAPIClient._get_cache_key("prompt A", "modelX", 7.5)
        k2 = HuggingFaceAPIClient._get_cache_key("prompt B", "modelX", 7.5)
        assert k1 != k2

    def test_returns_md5_hex_string(self):
        key = HuggingFaceAPIClient._get_cache_key("test")
        assert isinstance(key, str)
        assert len(key) == 32  # MD5 hex digest is always 32 chars
        int(key, 16)  # must be a valid hex string

    def test_matches_manual_md5(self):
        args = ("p", "m", 7.5)
        expected = hashlib.md5(str(args).encode()).hexdigest()
        assert HuggingFaceAPIClient._get_cache_key(*args) == expected


# ── text_to_image tests ────────────────────────────────────────────────────


class TestTextToImage:
    def test_returns_pil_image(self, client, mock_ic):
        pil = _make_pil_image()
        mock_ic.text_to_image.return_value = pil

        result = client.text_to_image(prompt="a modern room", model="sdxl")
        assert result is pil

    def test_passes_correct_args_to_inference_client(self, client, mock_ic):
        mock_ic.text_to_image.return_value = _make_pil_image()

        client.text_to_image(
            prompt="luxury bedroom",
            model="sdxl",
            negative_prompt="ugly",
            guidance_scale=8.0,
            num_inference_steps=30,
        )

        mock_ic.text_to_image.assert_called_once_with(
            prompt="luxury bedroom",
            negative_prompt="ugly",
            model="sdxl",
            guidance_scale=8.0,
            num_inference_steps=30,
        )

    def test_result_is_cached_on_first_call(self, client, mock_ic):
        pil = _make_pil_image()
        mock_ic.text_to_image.return_value = pil

        r1 = client.text_to_image(prompt="x", model="sdxl")
        r2 = client.text_to_image(prompt="x", model="sdxl")

        # API should only be called once; second call served from cache
        assert mock_ic.text_to_image.call_count == 1
        assert r1 is r2

    def test_cache_miss_on_different_prompt(self, client, mock_ic):
        mock_ic.text_to_image.return_value = _make_pil_image()

        client.text_to_image(prompt="room A", model="sdxl")
        client.text_to_image(prompt="room B", model="sdxl")

        assert mock_ic.text_to_image.call_count == 2

    def test_negative_prompt_none_by_default(self, client, mock_ic):
        mock_ic.text_to_image.return_value = _make_pil_image()
        client.text_to_image(prompt="cozy room", model="sdxl")

        _, kwargs = mock_ic.text_to_image.call_args
        assert kwargs.get("negative_prompt") is None


# ── segment_image tests ────────────────────────────────────────────────────


class TestSegmentImage:
    def test_returns_segmentation_result(self, client, mock_ic):
        fake_masks = [{"label": "chair", "score": 0.9, "mask": MagicMock()}]
        mock_ic.image_segmentation.return_value = fake_masks

        img = _make_pil_image()
        result = client.segment_image(img, model="facebook/sam-vit-base")
        assert result is fake_masks

    def test_passes_image_and_model_to_inference_client(self, client, mock_ic):
        mock_ic.image_segmentation.return_value = []
        img = _make_pil_image()

        client.segment_image(img, model="facebook/sam-vit-base")

        mock_ic.image_segmentation.assert_called_once_with(
            img, model="facebook/sam-vit-base"
        )

    def test_default_model_is_sam(self, client, mock_ic):
        mock_ic.image_segmentation.return_value = []
        img = _make_pil_image()

        client.segment_image(img)

        _, kwargs = mock_ic.image_segmentation.call_args
        assert "sam" in kwargs.get("model", "")


# ── Retry logic tests ──────────────────────────────────────────────────────


class TestRetryLogic:
    """Test _call_with_retry via the public text_to_image method."""

    @patch("src.models.api_client.time.sleep")
    def test_retries_on_transient_error(self, mock_sleep, client, mock_ic):
        """If the first call fails and the second succeeds, no APIError is raised."""
        pil = _make_pil_image()
        mock_ic.text_to_image.side_effect = [RuntimeError("transient"), pil]

        result = client.text_to_image(prompt="a", model="m")
        assert result is pil
        assert mock_ic.text_to_image.call_count == 2

    @patch("src.models.api_client.time.sleep")
    def test_sleeps_between_retries(self, mock_sleep, client, mock_ic):
        pil = _make_pil_image()
        mock_ic.text_to_image.side_effect = [RuntimeError("err"), pil]

        client.text_to_image(prompt="a", model="m")
        # After the first failure (attempt=0) sleep(2^0 = 1) is called
        mock_sleep.assert_called_with(1)

    @patch("src.models.api_client.time.sleep")
    def test_raises_api_error_after_max_retries(self, mock_sleep, client, mock_ic):
        mock_ic.text_to_image.side_effect = RuntimeError("always fails")

        with pytest.raises(APIError, match="text_to_image failed after"):
            client.text_to_image(prompt="a", model="m")

    @patch("src.models.api_client.time.sleep")
    def test_max_retry_count_is_respected(self, mock_sleep, client, mock_ic):
        """API should be called exactly API_RETRY_COUNT times on persistent failure."""
        from src.config.constants import API_RETRY_COUNT

        mock_ic.text_to_image.side_effect = RuntimeError("nope")

        with pytest.raises(APIError):
            client.text_to_image(prompt="a", model="m")

        assert mock_ic.text_to_image.call_count == API_RETRY_COUNT

    @patch("src.models.api_client.time.sleep")
    def test_exponential_backoff_timing(self, mock_sleep, client, mock_ic):
        """Waits should be 1s, 2s (2^0, 2^1) for 3-attempt config."""
        from src.config.constants import API_RETRY_COUNT

        mock_ic.text_to_image.side_effect = RuntimeError("nope")

        with pytest.raises(APIError):
            client.text_to_image(prompt="a", model="m")

        expected_waits = [call(2**i) for i in range(API_RETRY_COUNT - 1)]
        mock_sleep.assert_has_calls(expected_waits, any_order=False)


# ── Rate-limit detection tests ─────────────────────────────────────────────


class TestRateLimitDetection:
    def test_non_http_error_is_not_rate_limit(self):
        result = HuggingFaceAPIClient._is_rate_limit_error(ValueError("oops"))
        assert result is False

    @patch("src.models.api_client.time.sleep")
    def test_rate_limit_error_is_retried(self, mock_sleep, client, mock_ic):
        """A 429-style error should trigger retry, not an immediate raise."""
        pil = _make_pil_image()
        # First call raises a generic error (simulating rate limit behaviour);
        # second call succeeds.
        mock_ic.text_to_image.side_effect = [RuntimeError("429 Rate limit"), pil]

        result = client.text_to_image(prompt="a", model="m")
        assert result is pil
        assert mock_ic.text_to_image.call_count == 2

    def test_overloaded_error_detected_as_rate_limit(self):
        """OverloadedError should be classified as a rate-limit error."""
        try:
            from huggingface_hub.errors import OverloadedError

            exc = OverloadedError("server overloaded")
            assert HuggingFaceAPIClient._is_rate_limit_error(exc) is True
        except ImportError:
            pytest.skip("OverloadedError not available in this huggingface_hub version")
