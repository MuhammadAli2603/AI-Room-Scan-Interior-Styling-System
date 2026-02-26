"""
Tests for Step 6 (Prompt Generation) and RoomAnalysis.

Strategy:
    - StyleManager methods are tested implicitly (already tested in test_style_manager.py).
    - All inputs are synthetic numpy arrays; no model or API calls.
"""

import logging

import numpy as np
import pytest

from src.config.constants import DEPTH_COZY, DEPTH_SPACIOUS
from src.config.settings import Config
from src.models.detection_model import DetectionResult
from src.pipeline.context import PipelineContext
from src.pipeline.exceptions import InputValidationError
from src.steps.step6_prompt_generation import PromptGenerator, RoomAnalysis

# ── Helpers ────────────────────────────────────────────────────────────────

H, W = 64, 64


def _make_frame(brightness=128):
    return np.full((H, W, 3), brightness, dtype=np.uint8)


def _make_depth_map(value=0.5):
    return np.full((H, W), value, dtype=np.float32)


def _make_detection(labels=None, frame_index=0):
    labels = labels or []
    boxes = [np.array([0.0, 0.0, 10.0, 10.0]) for _ in labels]
    scores = [0.9] * len(labels)
    return DetectionResult(
        frame_index=frame_index, boxes=boxes, labels=labels, scores=scores
    )


def _config_for_mode(tmp_path, mode="generic"):
    return Config(
        input_path=str(tmp_path),
        output_dir=str(tmp_path),
        style_mode=mode,
        hf_token="hf_test",
    )


def _make_context(**kwargs):
    ctx = PipelineContext()
    for k, v in kwargs.items():
        ctx.update(k, v)
    return ctx


# ── Fixtures ───────────────────────────────────────────────────────────────


@pytest.fixture
def logger():
    return logging.getLogger("test.step6")


@pytest.fixture
def generic_step(tmp_path, logger):
    return PromptGenerator(_config_for_mode(tmp_path, "generic"), logger)


@pytest.fixture
def prompt_step(tmp_path, logger):
    return PromptGenerator(_config_for_mode(tmp_path, "prompt"), logger)


@pytest.fixture
def auto_step(tmp_path, logger):
    return PromptGenerator(_config_for_mode(tmp_path, "auto"), logger)


# ── RoomAnalysis dataclass tests ───────────────────────────────────────────


class TestRoomAnalysis:
    def test_default_values(self):
        r = RoomAnalysis(brightness=0.5, room_size="spacious", room_type="bedroom")
        assert r.dominant_colors == []
        assert r.object_count == 0
        assert r.color_tone == "balanced neutral"

    def test_fields_stored_correctly(self):
        r = RoomAnalysis(
            brightness=0.8,
            room_size="cozy",
            room_type="living room",
            dominant_colors=["light and airy"],
            object_count=3,
            color_tone="light and airy",
        )
        assert r.brightness == 0.8
        assert r.room_size == "cozy"
        assert r.room_type == "living room"
        assert r.object_count == 3


# ── Validation tests ───────────────────────────────────────────────────────


class TestPromptGeneratorValidation:
    def test_raises_when_frames_missing(self, generic_step):
        ctx = _make_context(style="modern")
        with pytest.raises(InputValidationError, match="frames"):
            generic_step.validate_input(ctx)

    def test_raises_when_frames_empty(self, generic_step):
        ctx = _make_context(frames=[], style="modern")
        with pytest.raises(InputValidationError, match="empty"):
            generic_step.validate_input(ctx)

    def test_generic_requires_style(self, generic_step):
        ctx = _make_context(frames=[_make_frame()])
        with pytest.raises(InputValidationError, match="style"):
            generic_step.validate_input(ctx)

    def test_prompt_mode_requires_custom_prompt(self, prompt_step):
        ctx = _make_context(frames=[_make_frame()])
        with pytest.raises(InputValidationError, match="custom_prompt"):
            prompt_step.validate_input(ctx)

    def test_auto_mode_requires_depth_maps(self, auto_step):
        ctx = _make_context(
            frames=[_make_frame()],
            detections=[_make_detection()],
        )
        with pytest.raises(InputValidationError, match="depth_maps"):
            auto_step.validate_input(ctx)

    def test_auto_mode_requires_detections(self, auto_step):
        ctx = _make_context(
            frames=[_make_frame()],
            depth_maps=[_make_depth_map()],
        )
        with pytest.raises(InputValidationError, match="detections"):
            auto_step.validate_input(ctx)

    def test_generic_passes_with_valid_context(self, generic_step):
        ctx = _make_context(frames=[_make_frame()], style="modern")
        assert generic_step.validate_input(ctx) is True

    def test_prompt_passes_with_valid_context(self, prompt_step):
        ctx = _make_context(frames=[_make_frame()], custom_prompt="a beautiful room")
        assert prompt_step.validate_input(ctx) is True

    def test_auto_passes_with_valid_context(self, auto_step):
        ctx = _make_context(
            frames=[_make_frame()],
            depth_maps=[_make_depth_map()],
            detections=[_make_detection()],
        )
        assert auto_step.validate_input(ctx) is True


# ── Generic mode execute tests ─────────────────────────────────────────────


class TestGenericModeExecute:
    @pytest.mark.parametrize("style", ["modern", "minimal", "luxury"])
    def test_returns_one_tuple_per_frame(self, generic_step, style):
        frames = [_make_frame() for _ in range(3)]
        ctx = _make_context(frames=frames, style=style)
        prompts = generic_step.execute(ctx)
        assert len(prompts) == 3

    def test_all_tuples_are_identical_in_generic_mode(self, generic_step):
        frames = [_make_frame() for _ in range(3)]
        ctx = _make_context(frames=frames, style="modern")
        prompts = generic_step.execute(ctx)
        assert all(p == prompts[0] for p in prompts)

    def test_tuples_contain_two_strings(self, generic_step):
        ctx = _make_context(frames=[_make_frame()], style="luxury")
        pos, neg = generic_step.execute(ctx)[0]
        assert isinstance(pos, str) and pos
        assert isinstance(neg, str) and neg

    def test_modern_positive_contains_modern_keywords(self, generic_step):
        ctx = _make_context(frames=[_make_frame()], style="modern")
        pos, _ = generic_step.execute(ctx)[0]
        assert "modern" in pos.lower() or "contemporary" in pos.lower()


# ── Prompt mode execute tests ──────────────────────────────────────────────


class TestPromptModeExecute:
    def test_returns_one_tuple_per_frame(self, prompt_step):
        frames = [_make_frame() for _ in range(2)]
        ctx = _make_context(frames=frames, custom_prompt="Rustic farmhouse kitchen")
        prompts = prompt_step.execute(ctx)
        assert len(prompts) == 2

    def test_all_tuples_are_identical_in_prompt_mode(self, prompt_step):
        frames = [_make_frame() for _ in range(3)]
        ctx = _make_context(frames=frames, custom_prompt="zen bathroom")
        prompts = prompt_step.execute(ctx)
        assert all(p == prompts[0] for p in prompts)

    def test_positive_contains_user_prompt_text(self, prompt_step):
        ctx = _make_context(frames=[_make_frame()], custom_prompt="art deco office")
        pos, _ = prompt_step.execute(ctx)[0]
        assert "art deco office" in pos

    def test_positive_contains_quality_modifiers(self, prompt_step):
        ctx = _make_context(frames=[_make_frame()], custom_prompt="any room")
        pos, _ = prompt_step.execute(ctx)[0]
        assert "professional interior photography" in pos


# ── Auto mode execute tests ────────────────────────────────────────────────


class TestAutoModeExecute:
    def test_returns_one_tuple_per_frame(self, auto_step):
        frames = [_make_frame() for _ in range(3)]
        ctx = _make_context(
            frames=frames,
            depth_maps=[_make_depth_map() for _ in range(3)],
            detections=[_make_detection() for _ in range(3)],
        )
        prompts = auto_step.execute(ctx)
        assert len(prompts) == 3

    def test_tuples_contain_two_strings(self, auto_step):
        ctx = _make_context(
            frames=[_make_frame()],
            depth_maps=[_make_depth_map()],
            detections=[_make_detection()],
        )
        pos, neg = auto_step.execute(ctx)[0]
        assert isinstance(pos, str) and pos
        assert isinstance(neg, str) and neg


# ── _identify_room_type tests ─────────────────────────────────────────────


class TestIdentifyRoomType:
    def test_bed_gives_bedroom(self):
        assert PromptGenerator._identify_room_type(["bed"]) == "bedroom"

    def test_couch_gives_living_room(self):
        assert PromptGenerator._identify_room_type(["couch"]) == "living room"

    def test_tv_gives_living_room(self):
        assert PromptGenerator._identify_room_type(["tv"]) == "living room"

    def test_dining_table_gives_dining_room(self):
        assert PromptGenerator._identify_room_type(["dining table"]) == "dining room"

    def test_unknown_objects_give_generic_room(self):
        assert PromptGenerator._identify_room_type(["chair"]) == "room"

    def test_empty_labels_give_generic_room(self):
        assert PromptGenerator._identify_room_type([]) == "room"

    def test_bed_takes_priority_over_couch(self):
        assert PromptGenerator._identify_room_type(["couch", "bed"]) == "bedroom"


# ── _classify_room_size tests ─────────────────────────────────────────────


class TestClassifyRoomSize:
    def test_deep_depth_is_spacious(self):
        assert PromptGenerator._classify_room_size(DEPTH_SPACIOUS) == "spacious"

    def test_medium_depth_is_medium_sized(self):
        mid = (DEPTH_COZY + DEPTH_SPACIOUS) / 2
        assert PromptGenerator._classify_room_size(mid) == "medium-sized"

    def test_shallow_depth_is_cozy(self):
        assert PromptGenerator._classify_room_size(DEPTH_COZY - 0.01) == "cozy"

    def test_zero_depth_is_cozy(self):
        assert PromptGenerator._classify_room_size(0.0) == "cozy"


# ── _get_dominant_colors tests ────────────────────────────────────────────


class TestGetDominantColors:
    def test_bright_frame_produces_light_tone(self):
        bright_frame = np.full((H, W, 3), 230, dtype=np.uint8)
        colors, tone = PromptGenerator._get_dominant_colors(bright_frame)
        assert tone == "light and airy"

    def test_dark_frame_produces_dark_tone(self):
        dark_frame = np.full((H, W, 3), 30, dtype=np.uint8)
        colors, tone = PromptGenerator._get_dominant_colors(dark_frame)
        assert tone == "dark and moody"

    def test_returns_list_and_string(self):
        frame = np.full((H, W, 3), 128, dtype=np.uint8)
        colors, tone = PromptGenerator._get_dominant_colors(frame)
        assert isinstance(colors, list)
        assert isinstance(tone, str)

    def test_medium_frame_produces_balanced_tone(self):
        mid_frame = np.full((H, W, 3), 130, dtype=np.uint8)
        colors, tone = PromptGenerator._get_dominant_colors(mid_frame)
        # Should be either balanced neutral or light and airy depending on exact values
        assert tone in ("balanced neutral", "light and airy")


# ── Misc step tests ───────────────────────────────────────────────────────


class TestPromptGeneratorMeta:
    def test_output_key_is_prompts(self, generic_step):
        assert generic_step.output_key == "prompts"

    def test_step_name(self, generic_step):
        assert generic_step.name == "Prompt Generation"

    def test_unknown_mode_raises_value_error(self, tmp_path, logger):
        # Build a step then override mode directly
        step = PromptGenerator(_config_for_mode(tmp_path, "generic"), logger)
        step.mode = "unknown"
        ctx = _make_context(frames=[_make_frame()], style="modern")
        with pytest.raises(ValueError, match="Unknown style_mode"):
            step.execute(ctx)
