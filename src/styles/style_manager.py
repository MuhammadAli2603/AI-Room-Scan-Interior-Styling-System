"""
Style manager — selects prompts and model for image generation.

Uses a single base SDXL model for all styles; the visual difference is
achieved entirely through positive/negative prompt engineering.

Methods:
    get_model_id()             → always returns the SDXL base model ID
    get_prompts_for_style()    → (positive, negative) for modern/minimal/luxury
    enhance_custom_prompt()    → adds quality modifiers to a user prompt
    get_auto_prompt()          → builds a prompt from a RoomAnalysis object

References:
    SDD Section 6.3 (StyleManager interface and prompt definitions)
    SDD Section 7.1 (auto-prompt generation algorithm)
    TechStack.md Section 15.5 (single SDXL model strategy)
"""

from typing import Tuple

from src.config.constants import NEGATIVE_UNIVERSAL, QUALITY_MODIFIERS, SDXL_MODEL_ID
from src.styles.prompts import STYLE_PROMPTS


class StyleManager:
    """
    Centralised manager for style-to-prompt mapping and model selection.

    Always returns the same base SDXL model regardless of the chosen style,
    relying on prompt engineering to achieve distinct visual styles.

    Class attributes:
        BASE_MODEL: HuggingFace model ID used for all image generation calls.
    """

    BASE_MODEL: str = SDXL_MODEL_ID

    # ── Public API ─────────────────────────────────────────────────────────

    def get_model_id(self) -> str:
        """
        Return the HuggingFace model ID for image generation.

        Always returns the base SDXL model regardless of style.

        Returns:
            Model ID string (e.g. ``"stabilityai/stable-diffusion-xl-base-1.0"``).
        """
        return self.BASE_MODEL

    def get_prompts_for_style(self, style: str) -> Tuple[str, str]:
        """
        Return (positive_prompt, negative_prompt) for a named style.

        Args:
            style: One of "modern", "minimal", "luxury" (case-sensitive).

        Returns:
            Tuple of (positive_prompt, negative_prompt).

        Raises:
            ValueError: If *style* is not in the known set.
        """
        if style not in STYLE_PROMPTS:
            raise ValueError(
                f"Unknown style '{style}'. "
                f"Valid styles are: {sorted(STYLE_PROMPTS.keys())}"
            )
        cfg = STYLE_PROMPTS[style]
        return cfg["positive"], cfg["negative"]

    def enhance_custom_prompt(self, custom_prompt: str) -> Tuple[str, str]:
        """
        Append quality modifiers to a user-supplied prompt.

        Args:
            custom_prompt: Free-form text provided by the user.

        Returns:
            Tuple of (enhanced_positive_prompt, universal_negative_prompt).
        """
        positive = f"{custom_prompt.strip()}, {QUALITY_MODIFIERS}"
        return positive, NEGATIVE_UNIVERSAL

    def get_auto_prompt(self, room_analysis) -> Tuple[str, str]:
        """
        Build a prompt from a ``RoomAnalysis`` object.

        Uses the rule-based algorithm from SDD Section 7.1 to derive the
        style, lighting, and detail descriptors from the analysis fields.

        Args:
            room_analysis: A ``RoomAnalysis`` dataclass instance with at least:
                ``brightness`` (float), ``room_size`` (str), ``room_type`` (str),
                ``dominant_colors`` (List[str]), ``object_count`` (int).

        Returns:
            Tuple of (positive_prompt, universal_negative_prompt).
        """
        brightness = getattr(room_analysis, "brightness", 0.5)
        room_size = getattr(room_analysis, "room_size", "medium-sized")
        room_type = getattr(room_analysis, "room_type", "room")
        color_tone = getattr(room_analysis, "color_tone", "balanced neutral")

        # Lighting descriptor
        if brightness > 0.6:
            lighting = "bright natural lighting"
        elif brightness > 0.4:
            lighting = "balanced lighting"
        else:
            lighting = "warm ambient lighting"

        # Style and detail descriptor
        if brightness > 0.6 and room_size == "spacious":
            style = "modern minimalist"
            details = "clean lines, neutral tones, contemporary furniture"
        elif brightness < 0.4 or room_size == "cozy":
            style = "warm cozy"
            details = "soft textures, warm colors, intimate atmosphere"
        else:
            style = "comfortable contemporary"
            details = "balanced aesthetics, functional design, inviting atmosphere"

        positive = (
            f"A {room_size} {room_type} with {lighting}, "
            f"{style} style, {details}, {color_tone} palette, "
            f"{QUALITY_MODIFIERS}"
        )

        return positive, NEGATIVE_UNIVERSAL
