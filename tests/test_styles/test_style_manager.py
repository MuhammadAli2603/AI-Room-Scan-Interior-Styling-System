"""
Tests for the StyleManager and STYLE_PROMPTS config.

All tests are pure unit tests with no I/O or network calls.
"""

from unittest.mock import MagicMock

import pytest

from src.config.constants import NEGATIVE_UNIVERSAL, QUALITY_MODIFIERS, SDXL_MODEL_ID
from src.styles.prompts import STYLE_PROMPTS
from src.styles.style_manager import StyleManager

# ── Fixtures ───────────────────────────────────────────────────────────────


@pytest.fixture
def manager():
    return StyleManager()


# ── STYLE_PROMPTS config tests ─────────────────────────────────────────────


class TestStylePromptsConfig:
    def test_all_three_styles_defined(self):
        for style in ("modern", "minimal", "luxury"):
            assert style in STYLE_PROMPTS

    def test_each_style_has_positive_and_negative(self):
        for style, cfg in STYLE_PROMPTS.items():
            assert "positive" in cfg, f"'{style}' missing 'positive'"
            assert "negative" in cfg, f"'{style}' missing 'negative'"

    def test_positive_prompts_are_non_empty_strings(self):
        for style, cfg in STYLE_PROMPTS.items():
            assert isinstance(cfg["positive"], str) and cfg["positive"]

    def test_negative_prompts_are_non_empty_strings(self):
        for style, cfg in STYLE_PROMPTS.items():
            assert isinstance(cfg["negative"], str) and cfg["negative"]

    def test_positive_prompts_contain_quality_modifiers(self):
        """Quality modifiers must appear in every positive prompt."""
        # QUALITY_MODIFIERS is a long string; check a key fragment
        fragment = "professional interior photography"
        for style, cfg in STYLE_PROMPTS.items():
            assert (
                fragment in cfg["positive"]
            ), f"'{style}' positive prompt missing quality modifiers"

    def test_modern_positive_contains_expected_keywords(self):
        pos = STYLE_PROMPTS["modern"]["positive"]
        for kw in ("modern", "clean lines", "neutral color palette"):
            assert kw in pos

    def test_minimal_positive_contains_expected_keywords(self):
        pos = STYLE_PROMPTS["minimal"]["positive"]
        for kw in ("minimalist", "japandi", "scandinavian"):
            assert kw in pos

    def test_luxury_positive_contains_expected_keywords(self):
        pos = STYLE_PROMPTS["luxury"]["positive"]
        for kw in ("luxury", "marble", "velvet"):
            assert kw in pos


# ── StyleManager.get_model_id tests ───────────────────────────────────────


class TestGetModelId:
    def test_returns_sdxl_base_model(self, manager):
        assert manager.get_model_id() == SDXL_MODEL_ID

    def test_returns_same_model_always(self, manager):
        assert manager.get_model_id() == manager.get_model_id()

    def test_model_id_is_string(self, manager):
        assert isinstance(manager.get_model_id(), str)

    def test_model_id_contains_sdxl(self, manager):
        assert "stable-diffusion-xl" in manager.get_model_id()


# ── StyleManager.get_prompts_for_style tests ──────────────────────────────


class TestGetPromptsForStyle:
    @pytest.mark.parametrize("style", ["modern", "minimal", "luxury"])
    def test_returns_tuple_for_known_styles(self, manager, style):
        result = manager.get_prompts_for_style(style)
        assert isinstance(result, tuple)
        assert len(result) == 2

    @pytest.mark.parametrize("style", ["modern", "minimal", "luxury"])
    def test_both_parts_are_non_empty_strings(self, manager, style):
        positive, negative = manager.get_prompts_for_style(style)
        assert isinstance(positive, str) and positive
        assert isinstance(negative, str) and negative

    @pytest.mark.parametrize("style", ["modern", "minimal", "luxury"])
    def test_positive_matches_prompts_config(self, manager, style):
        positive, _ = manager.get_prompts_for_style(style)
        assert positive == STYLE_PROMPTS[style]["positive"]

    @pytest.mark.parametrize("style", ["modern", "minimal", "luxury"])
    def test_negative_matches_prompts_config(self, manager, style):
        _, negative = manager.get_prompts_for_style(style)
        assert negative == STYLE_PROMPTS[style]["negative"]

    def test_raises_value_error_for_unknown_style(self, manager):
        with pytest.raises(ValueError, match="Unknown style"):
            manager.get_prompts_for_style("victorian")

    def test_raises_value_error_for_empty_style(self, manager):
        with pytest.raises(ValueError):
            manager.get_prompts_for_style("")


# ── StyleManager.enhance_custom_prompt tests ──────────────────────────────


class TestEnhanceCustomPrompt:
    def test_returns_tuple_of_two_strings(self, manager):
        result = manager.enhance_custom_prompt("a modern living room")
        assert isinstance(result, tuple) and len(result) == 2

    def test_positive_contains_original_prompt(self, manager):
        positive, _ = manager.enhance_custom_prompt("rustic farmhouse kitchen")
        assert "rustic farmhouse kitchen" in positive

    def test_positive_contains_quality_modifiers(self, manager):
        positive, _ = manager.enhance_custom_prompt("any prompt")
        assert (
            QUALITY_MODIFIERS in positive
            or "professional interior photography" in positive
        )

    def test_negative_is_universal_negative(self, manager):
        _, negative = manager.enhance_custom_prompt("any prompt")
        assert negative == NEGATIVE_UNIVERSAL

    def test_strips_whitespace_from_custom_prompt(self, manager):
        positive, _ = manager.enhance_custom_prompt("  spaced prompt  ")
        assert positive.startswith("spaced prompt")


# ── StyleManager.get_auto_prompt tests ────────────────────────────────────


class TestGetAutoPrompt:
    def _make_analysis(
        self,
        brightness=0.5,
        room_size="medium-sized",
        room_type="room",
        color_tone="balanced neutral",
    ):
        analysis = MagicMock()
        analysis.brightness = brightness
        analysis.room_size = room_size
        analysis.room_type = room_type
        analysis.color_tone = color_tone
        return analysis

    def test_returns_tuple_of_two_strings(self, manager):
        analysis = self._make_analysis()
        result = manager.get_auto_prompt(analysis)
        assert isinstance(result, tuple) and len(result) == 2

    def test_negative_is_universal_negative(self, manager):
        analysis = self._make_analysis()
        _, negative = manager.get_auto_prompt(analysis)
        assert negative == NEGATIVE_UNIVERSAL

    def test_positive_contains_room_type(self, manager):
        analysis = self._make_analysis(room_type="bedroom")
        positive, _ = manager.get_auto_prompt(analysis)
        assert "bedroom" in positive

    def test_positive_contains_room_size(self, manager):
        analysis = self._make_analysis(room_size="spacious")
        positive, _ = manager.get_auto_prompt(analysis)
        assert "spacious" in positive

    def test_high_brightness_spacious_uses_modern_minimalist(self, manager):
        analysis = self._make_analysis(brightness=0.8, room_size="spacious")
        positive, _ = manager.get_auto_prompt(analysis)
        assert "modern minimalist" in positive

    def test_low_brightness_uses_warm_cozy_style(self, manager):
        analysis = self._make_analysis(brightness=0.2, room_size="medium-sized")
        positive, _ = manager.get_auto_prompt(analysis)
        assert "warm cozy" in positive

    def test_cozy_room_size_uses_warm_cozy_style(self, manager):
        analysis = self._make_analysis(brightness=0.5, room_size="cozy")
        positive, _ = manager.get_auto_prompt(analysis)
        assert "warm cozy" in positive

    def test_medium_brightness_uses_contemporary_style(self, manager):
        analysis = self._make_analysis(brightness=0.5, room_size="medium-sized")
        positive, _ = manager.get_auto_prompt(analysis)
        assert "comfortable contemporary" in positive

    def test_positive_contains_quality_modifiers(self, manager):
        analysis = self._make_analysis()
        positive, _ = manager.get_auto_prompt(analysis)
        assert "professional interior photography" in positive
