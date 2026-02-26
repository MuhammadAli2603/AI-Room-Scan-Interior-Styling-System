"""
Step 7: Image Generation

Generates one styled image per input frame by calling the HuggingFace
Inference API (SDXL base model) with the prompt pair produced in Step 6.

Context inputs:
    "prompts"         (List[Tuple[str, str]]): (positive, negative) per frame.
    "frames"          (List[np.ndarray]):       Original frames from Step 1.
    "session_dir"     (str):                    Session output directory.

Context outputs:
    "generated_images" (List[np.ndarray]): One RGB image per frame.
                        Falls back to the original frame if all API retries fail.

References:
    SDD Section 4.2.6 (ImageGenerator pseudocode)
    SDD Section 8.2 (retry / fallback pattern)
    PRD FR-11.x (image generation requirements)
"""

import logging
import time
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image

from src.config.constants import (
    API_RETRY_COUNT,
    DEFAULT_GUIDANCE_SCALE,
    DEFAULT_NUM_INFERENCE_STEPS,
)
from src.config.settings import Config
from src.models.api_client import HuggingFaceAPIClient
from src.pipeline.base_step import PipelineStep
from src.pipeline.context import PipelineContext
from src.pipeline.exceptions import InputValidationError
from src.styles.style_manager import StyleManager
from src.utils.image_utils import pil_to_numpy


class ImageGenerator(PipelineStep):
    """
    Pipeline Step 7: Generate styled images from prompt pairs via SDXL API.

    For each frame, calls HuggingFaceAPIClient.text_to_image() with the
    corresponding (positive, negative) prompt produced by Step 6. On API
    failure, falls back to the original frame after exhausting retries.

    Context outputs:
        "generated_images": List[np.ndarray], one RGB image per frame.
    """

    def __init__(
        self,
        config: Config,
        logger: logging.Logger,
        api_client: Optional[HuggingFaceAPIClient] = None,
    ) -> None:
        """
        Initialise the image generator.

        Args:
            config:     Shared system configuration.
            logger:     Pre-configured logger instance.
            api_client: Optional pre-built API client (used in tests).
                        If None, a new client is created from config.hf_token.
        """
        super().__init__("Image Generation", config, logger)
        self.style_manager = StyleManager()
        self._api_client = api_client

    # ── Lazy API client ───────────────────────────────────────────────────

    @property
    def api_client(self) -> HuggingFaceAPIClient:
        """Return the API client, creating it on first access."""
        if self._api_client is None:
            self._api_client = HuggingFaceAPIClient(self.config.hf_token)
        return self._api_client

    # ── PipelineStep interface ────────────────────────────────────────────

    def _get_output_key(self) -> str:
        return "generated_images"

    def validate_input(self, context: PipelineContext) -> bool:
        """
        Validate that prompts and frames are present in the context.

        Raises:
            InputValidationError: If required keys are missing or mismatched.
        """
        for key in ("prompts", "frames"):
            if not context.has(key):
                raise InputValidationError(
                    f"Context key '{key}' is required for Step 7 "
                    f"(Image Generation) but was not found."
                )

        prompts = context.get("prompts")
        frames = context.get("frames")

        if not prompts:
            raise InputValidationError(
                "The 'prompts' list is empty. At least one prompt pair is required."
            )
        if not frames:
            raise InputValidationError(
                "The 'frames' list is empty. At least one frame is required."
            )
        if len(prompts) != len(frames):
            raise InputValidationError(
                f"Length mismatch: 'prompts' has {len(prompts)} entries "
                f"but 'frames' has {len(frames)}. They must be equal."
            )

        return True

    def execute(self, context: PipelineContext) -> List[np.ndarray]:
        """
        Generate one styled image per frame.

        For each (prompt_pair, frame) zip, calls the SDXL API. If all retries
        are exhausted, the original frame is appended as a fallback so the
        pipeline continues rather than aborting.

        Args:
            context: Pipeline context with "prompts" and "frames".

        Returns:
            List of RGB np.ndarray images, one per input frame.

        Raises:
            InputValidationError: If required context keys are missing.
            PipelineExecutionError: On unexpected non-API failures.
        """
        prompts: List[Tuple[str, str]] = context.get_required("prompts")
        frames: List[np.ndarray] = context.get_required("frames")

        model_id = self.style_manager.get_model_id()
        generated: List[np.ndarray] = []

        self.logger.info(
            "Generating %d image(s) using model '%s'...", len(frames), model_id
        )

        for i, (prompt_pair, frame) in enumerate(zip(prompts, frames), start=1):
            positive, negative = prompt_pair
            self.logger.info(
                "  [%d/%d] Generating image — prompt: %s",
                i,
                len(frames),
                positive[:80] + "..." if len(positive) > 80 else positive,
            )

            try:
                image_array = self._generate_with_retry(
                    positive=positive,
                    negative=negative,
                    model=model_id,
                    guidance_scale=self.config.guidance_scale,
                    num_inference_steps=self.config.num_inference_steps,
                )
                generated.append(image_array)
                self.logger.info(
                    "  [%d/%d] Image generated successfully.", i, len(frames)
                )

            except Exception as exc:
                self.logger.warning(
                    "  [%d/%d] All retries exhausted (%s). "
                    "Falling back to original frame.",
                    i,
                    len(frames),
                    exc,
                )
                generated.append(frame.copy())

        self.logger.info(
            "Image generation complete — %d image(s) produced.", len(generated)
        )
        return generated

    # ── Private helpers ───────────────────────────────────────────────────

    def _generate_with_retry(
        self,
        positive: str,
        negative: str,
        model: str,
        guidance_scale: float = DEFAULT_GUIDANCE_SCALE,
        num_inference_steps: int = DEFAULT_NUM_INFERENCE_STEPS,
    ) -> np.ndarray:
        """
        Call the SDXL API with exponential-backoff retry.

        Args:
            positive:             Positive prompt text.
            negative:             Negative prompt text.
            model:                HuggingFace model ID.
            guidance_scale:       Classifier-free guidance strength.
            num_inference_steps:  Denoising steps.

        Returns:
            Generated image as an RGB np.ndarray.

        Raises:
            Exception: The last exception raised after all retries fail.
        """
        last_exc: Optional[Exception] = None

        for attempt in range(API_RETRY_COUNT):
            try:
                pil_image: Image.Image = self.api_client.text_to_image(
                    prompt=positive,
                    negative_prompt=negative,
                    model=model,
                    guidance_scale=guidance_scale,
                    num_inference_steps=num_inference_steps,
                )
                return pil_to_numpy(pil_image)

            except Exception as exc:
                last_exc = exc
                wait = 2**attempt
                if attempt < API_RETRY_COUNT - 1:
                    self.logger.warning(
                        "    text_to_image attempt %d/%d failed (%s). "
                        "Waiting %ds...",
                        attempt + 1,
                        API_RETRY_COUNT,
                        exc,
                        wait,
                    )
                    time.sleep(wait)
                else:
                    self.logger.error(
                        "    text_to_image failed after %d attempt(s): %s",
                        API_RETRY_COUNT,
                        exc,
                    )

        raise last_exc  # type: ignore[misc]
