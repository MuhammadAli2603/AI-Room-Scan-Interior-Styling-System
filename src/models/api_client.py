"""
HuggingFace Inference API client.

Wraps the HuggingFace InferenceClient with:
  - MD5-keyed in-memory cache (avoids duplicate API calls)
  - Exponential-backoff retry (max 3 attempts, wait = 2^attempt seconds)
  - Rate-limit (HTTP 429 / OverloadedError) handling
  - Structured error wrapping via APIError

Methods:
    text_to_image  -- call SDXL (or any T2I model) and return a PIL Image
    segment_image  -- call SAM (or any segmentation model) and return raw masks

References:
    SDD Section 6.2 (HuggingFaceAPIClient pseudocode)
    SDD Section 8.2 (retry pattern)
    TechStack.md Section 7 (HuggingFace Hub / InferenceClient)
"""

import hashlib
import logging
import time
from typing import Any, Optional

from huggingface_hub import InferenceClient
from PIL import Image

from src.config.constants import API_RETRY_COUNT
from src.pipeline.exceptions import APIError

logger = logging.getLogger(__name__)


class HuggingFaceAPIClient:
    """
    Client for the HuggingFace Inference API.

    Wraps ``huggingface_hub.InferenceClient`` with caching and retry logic
    so that calling code does not need to manage transient failures.

    Attributes:
        _token:  HuggingFace API token (stored for diagnostics only).
        client:  Underlying ``InferenceClient`` instance.
        cache:   In-memory dict mapping MD5 cache keys to cached responses.
    """

    def __init__(self, token: str) -> None:
        """
        Initialise the client and the in-memory cache.

        Args:
            token: HuggingFace API token (must be non-empty).

        Raises:
            APIError: If the InferenceClient cannot be created.
        """
        if not token:
            raise APIError("HuggingFace API token is required but was empty.")
        self._token = token
        try:
            self.client = InferenceClient(token=token)
        except Exception as exc:
            raise APIError(
                f"Failed to initialise HuggingFace InferenceClient: {exc}"
            ) from exc
        self.cache: dict = {}

    # ── Public API ─────────────────────────────────────────────────────────

    def text_to_image(
        self,
        prompt: str,
        model: str,
        negative_prompt: Optional[str] = None,
        guidance_scale: float = 7.5,
        num_inference_steps: int = 50,
    ) -> Image.Image:
        """
        Generate an image from a text prompt.

        Results are cached by (prompt, model, guidance_scale) so identical
        calls within the same session avoid redundant API round-trips.

        Args:
            prompt:               Positive text description.
            model:                HuggingFace model ID (e.g. SDXL base).
            negative_prompt:      What to avoid in the generated image.
            guidance_scale:       Classifier-free guidance strength (default 7.5).
            num_inference_steps:  Number of denoising steps (default 50).

        Returns:
            PIL.Image.Image: The generated image.

        Raises:
            APIError: If the API call fails after all retry attempts.
        """
        cache_key = self._get_cache_key(prompt, model, guidance_scale)
        if cache_key in self.cache:
            logger.debug("Cache hit for text_to_image (key=%s).", cache_key[:8])
            return self.cache[cache_key]

        def _call() -> Image.Image:
            return self.client.text_to_image(
                prompt=prompt,
                negative_prompt=negative_prompt,
                model=model,
                guidance_scale=guidance_scale,
                num_inference_steps=num_inference_steps,
            )

        image = self._call_with_retry(_call, operation="text_to_image")
        self.cache[cache_key] = image
        return image

    def segment_image(
        self,
        image: Image.Image,
        model: str = "facebook/sam-vit-base",
    ) -> Any:
        """
        Segment an image using SAM (or any segmentation model).

        Args:
            image: PIL Image to segment.
            model: HuggingFace model ID for segmentation.

        Returns:
            Raw segmentation result from the Inference API (list of dicts with
            ``label``, ``score``, and ``mask`` fields).

        Raises:
            APIError: If the API call fails after all retry attempts.
        """

        def _call() -> Any:
            return self.client.image_segmentation(image, model=model)

        return self._call_with_retry(_call, operation="segment_image")

    # ── Private helpers ────────────────────────────────────────────────────

    def _call_with_retry(self, func, *, operation: str = "API call") -> Any:
        """
        Call ``func()`` up to ``API_RETRY_COUNT`` times with exponential backoff.

        Handles:
          - ``huggingface_hub.errors.HfHubHTTPError`` with status 429 (rate limit)
          - ``huggingface_hub.errors.OverloadedError`` (server overloaded)
          - Any other exception is also retried; logged at WARNING level.

        Args:
            func:      Zero-argument callable wrapping the actual API call.
            operation: Human-readable name used in log messages.

        Returns:
            Whatever ``func()`` returns on success.

        Raises:
            APIError: After all retries are exhausted.
        """
        last_exc: Optional[Exception] = None

        for attempt in range(API_RETRY_COUNT):
            try:
                result = func()
                if attempt > 0:
                    logger.info("%s succeeded on attempt %d.", operation, attempt + 1)
                return result

            except Exception as exc:
                last_exc = exc
                is_rate_limit = self._is_rate_limit_error(exc)
                wait = 2**attempt

                if attempt < API_RETRY_COUNT - 1:
                    if is_rate_limit:
                        logger.warning(
                            "%s rate-limited (attempt %d/%d). "
                            "Waiting %ds before retry...",
                            operation,
                            attempt + 1,
                            API_RETRY_COUNT,
                            wait,
                        )
                    else:
                        logger.warning(
                            "%s failed on attempt %d/%d (%s). "
                            "Waiting %ds before retry...",
                            operation,
                            attempt + 1,
                            API_RETRY_COUNT,
                            exc,
                            wait,
                        )
                    time.sleep(wait)
                else:
                    logger.error(
                        "%s failed after %d attempt(s): %s",
                        operation,
                        API_RETRY_COUNT,
                        exc,
                    )

        raise APIError(
            f"{operation} failed after {API_RETRY_COUNT} attempt(s): {last_exc}"
        ) from last_exc

    @staticmethod
    def _is_rate_limit_error(exc: Exception) -> bool:
        """
        Return True if *exc* represents an HTTP 429 / rate-limit response.

        Checks for both ``HfHubHTTPError`` (status 429) and
        ``OverloadedError`` from huggingface_hub.
        """
        try:
            from huggingface_hub.errors import HfHubHTTPError, OverloadedError

            if isinstance(exc, OverloadedError):
                return True
            if isinstance(exc, HfHubHTTPError):
                # response attribute carries the underlying httpx.Response
                response = getattr(exc, "response", None)
                if response is not None and getattr(response, "status_code", 0) == 429:
                    return True
        except ImportError:
            pass
        return False

    @staticmethod
    def _get_cache_key(*args: Any) -> str:
        """
        Generate a stable MD5 cache key from the given arguments.

        Args:
            *args: Any number of arguments; all are stringified then hashed.

        Returns:
            32-character hex digest string.
        """
        return hashlib.md5(str(args).encode()).hexdigest()
