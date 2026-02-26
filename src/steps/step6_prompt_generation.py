"""
Step 6: Prompt Generation

Generates one (positive_prompt, negative_prompt) pair per input frame
based on the active styling mode.

Three modes (controlled by ``config.style_mode``):

    generic  — uses pre-defined style templates (modern / minimal / luxury)
               Context requires: "frames", "style"

    prompt   — enhances a user-supplied text prompt with quality modifiers
               Context requires: "frames", "custom_prompt"

    auto     — analyses each frame's brightness, depth, and detected objects
               to automatically derive a descriptive prompt
               Context requires: "frames", "depth_maps", "detections"

Context inputs:
    "frames"        (List[np.ndarray]):       RGB frames from Step 1.
    "depth_maps"    (List[np.ndarray]):       Depth maps from Step 2 (auto only).
    "detections"    (List[DetectionResult]):  Detections from Step 3 (auto only).
    "style"         (str):                    Style name (generic only).
    "custom_prompt" (str):                    User prompt text (prompt mode only).

Context outputs:
    "prompts" (List[Tuple[str, str]]): One (positive, negative) pair per frame.

References:
    SDD Section 4.2.5 (PromptGenerator pseudocode)
    SDD Section 7.1 (auto-prompt generation algorithm)
    PRD FR-10.x (prompt generation requirements)
"""

import logging
from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np

from src.config.constants import DEPTH_COZY, DEPTH_SPACIOUS
from src.config.settings import Config
from src.models.detection_model import DetectionResult
from src.pipeline.base_step import PipelineStep
from src.pipeline.context import PipelineContext
from src.pipeline.exceptions import InputValidationError, PipelineExecutionError
from src.styles.style_manager import StyleManager

# ── Data class ─────────────────────────────────────────────────────────────


@dataclass
class RoomAnalysis:
    """
    Characteristics of a single room frame, derived by _analyze_room().

    Attributes:
        brightness:      Mean pixel intensity normalised to [0, 1].
        room_size:       "spacious", "medium-sized", or "cozy".
        room_type:       "bedroom", "living room", "dining room", or "room".
        dominant_colors: List of colour-tone descriptors (e.g. "light and airy").
        object_count:    Number of detected furniture objects.
        color_tone:      Summary colour tone used in prompt generation.
    """

    brightness: float
    room_size: str
    room_type: str
    dominant_colors: List[str] = field(default_factory=list)
    object_count: int = 0
    color_tone: str = "balanced neutral"


# ── Pipeline step ──────────────────────────────────────────────────────────


class PromptGenerator(PipelineStep):
    """
    Pipeline Step 6: Generate (positive, negative) prompt pairs per frame.

    Dispatches to one of three internal generators based on config.style_mode.

    Context outputs:
        "prompts": List[Tuple[str, str]], one pair per frame.
    """

    def __init__(self, config: Config, logger: logging.Logger) -> None:
        super().__init__("Prompt Generation", config, logger)
        self.style_manager = StyleManager()
        self.mode = config.style_mode

    # ── PipelineStep interface ─────────────────────────────────────────────

    def _get_output_key(self) -> str:
        return "prompts"

    def validate_input(self, context: PipelineContext) -> bool:
        """
        Validate mode-specific context requirements.

        Raises:
            InputValidationError: If any required key is missing or empty.
        """
        if not context.has("frames"):
            raise InputValidationError(
                "Context key 'frames' is required for Step 6 (Prompt Generation) "
                "but was not found."
            )
        frames = context.get("frames")
        if not frames:
            raise InputValidationError(
                "The 'frames' list is empty. At least one frame is required."
            )

        if self.mode == "generic":
            if not context.has("style"):
                raise InputValidationError(
                    "Context key 'style' is required for generic mode but was not found."
                )
        elif self.mode == "prompt":
            if not context.has("custom_prompt"):
                raise InputValidationError(
                    "Context key 'custom_prompt' is required for prompt mode "
                    "but was not found."
                )
        elif self.mode == "auto":
            for key in ("depth_maps", "detections"):
                if not context.has(key):
                    raise InputValidationError(
                        f"Context key '{key}' is required for auto mode "
                        f"but was not found."
                    )

        return True

    def execute(self, context: PipelineContext) -> List[Tuple[str, str]]:
        """
        Generate prompt pairs for every frame.

        Args:
            context: Pipeline context with mode-specific required keys.

        Returns:
            List of (positive_prompt, negative_prompt) tuples — one per frame.

        Raises:
            InputValidationError: If required keys are missing/empty.
            PipelineExecutionError: If prompt generation fails.
            ValueError: If style_mode is not recognised.
        """
        self.logger.info(
            "Generating prompts for %d frame(s) in '%s' mode...",
            len(context.get("frames", [])),
            self.mode,
        )

        try:
            if self.mode == "generic":
                prompts = self._generate_generic_prompts(context)
            elif self.mode == "prompt":
                prompts = self._generate_custom_prompts(context)
            elif self.mode == "auto":
                prompts = self._generate_auto_prompts(context)
            else:
                raise ValueError(f"Unknown style_mode: '{self.mode}'")
        except (InputValidationError, ValueError):
            raise
        except Exception as exc:
            raise PipelineExecutionError(f"Prompt generation failed: {exc}") from exc

        # Log generated prompts so the user can review them (FR-10.4)
        for i, (pos, _neg) in enumerate(prompts):
            self.logger.info("  Frame %d prompt: %s", i + 1, pos)

        return prompts

    # ── Mode-specific generators ──────────────────────────────────────────

    def _generate_generic_prompts(
        self, context: PipelineContext
    ) -> List[Tuple[str, str]]:
        """Return the same style-template prompt for every frame."""
        style = context.get_required("style")
        frames = context.get_required("frames")
        positive, negative = self.style_manager.get_prompts_for_style(style)
        return [(positive, negative)] * len(frames)

    def _generate_custom_prompts(
        self, context: PipelineContext
    ) -> List[Tuple[str, str]]:
        """Enhance the user-supplied prompt and return it for every frame."""
        custom_prompt = context.get_required("custom_prompt")
        frames = context.get_required("frames")
        positive, negative = self.style_manager.enhance_custom_prompt(custom_prompt)
        return [(positive, negative)] * len(frames)

    def _generate_auto_prompts(self, context: PipelineContext) -> List[Tuple[str, str]]:
        """Analyse each frame and generate a tailored prompt."""
        frames: List[np.ndarray] = context.get_required("frames")
        depth_maps: List[np.ndarray] = context.get_required("depth_maps")
        detections: List[DetectionResult] = context.get_required("detections")

        prompts: List[Tuple[str, str]] = []
        for i, (frame, depth_map, detection) in enumerate(
            zip(frames, depth_maps, detections)
        ):
            analysis = self._analyze_room(frame, detection, depth_map)
            self.logger.debug(
                "  Frame %d auto analysis — room_type=%s, size=%s, brightness=%.2f",
                i + 1,
                analysis.room_type,
                analysis.room_size,
                analysis.brightness,
            )
            positive, negative = self.style_manager.get_auto_prompt(analysis)
            prompts.append((positive, negative))

        return prompts

    # ── Room analysis helpers ─────────────────────────────────────────────

    def _analyze_room(
        self,
        frame: np.ndarray,
        detection: DetectionResult,
        depth_map: np.ndarray,
    ) -> RoomAnalysis:
        """
        Derive room characteristics from a single frame and its metadata.

        Args:
            frame:     RGB np.ndarray (H, W, 3).
            detection: DetectionResult from Step 3.
            depth_map: float32 np.ndarray (H, W), values [0, 1].

        Returns:
            RoomAnalysis dataclass populated from the frame.
        """
        brightness = float(np.mean(frame) / 255.0)
        room_size = self._classify_room_size(float(np.mean(depth_map)))
        room_type = self._identify_room_type(detection.labels)
        dominant_colors, color_tone = self._get_dominant_colors(frame)

        return RoomAnalysis(
            brightness=brightness,
            room_size=room_size,
            room_type=room_type,
            dominant_colors=dominant_colors,
            object_count=len(detection.labels),
            color_tone=color_tone,
        )

    @staticmethod
    def _classify_room_size(avg_depth: float) -> str:
        """Map average depth to a room-size descriptor."""
        if avg_depth >= DEPTH_SPACIOUS:
            return "spacious"
        elif avg_depth >= DEPTH_COZY:
            return "medium-sized"
        else:
            return "cozy"

    @staticmethod
    def _identify_room_type(labels: List[str]) -> str:
        """
        Infer room type from detected furniture labels.

        Priority: bedroom > living room > dining room > generic.
        """
        if "bed" in labels:
            return "bedroom"
        if "couch" in labels or "tv" in labels:
            return "living room"
        if "dining table" in labels:
            return "dining room"
        return "room"

    @staticmethod
    def _get_dominant_colors(frame: np.ndarray) -> Tuple[List[str], str]:
        """
        Derive colour descriptors using LAB colour space lightness.

        Args:
            frame: RGB np.ndarray (H, W, 3), dtype uint8.

        Returns:
            Tuple of (dominant_colors list, color_tone string).
        """
        try:
            from skimage import color as skcolor

            lab = skcolor.rgb2lab(frame.astype(np.float64) / 255.0)
            avg_lightness = float(np.mean(lab[:, :, 0]))
        except Exception:
            # Fallback: use simple mean brightness if skimage fails
            avg_lightness = float(np.mean(frame)) / 255.0 * 100.0

        if avg_lightness > 70:
            tone = "light and airy"
        elif avg_lightness > 40:
            tone = "balanced neutral"
        else:
            tone = "dark and moody"

        return [tone], tone
