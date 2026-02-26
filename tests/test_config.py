"""
Tests for src/config/constants.py and src/config/settings.py.
"""

import os
from unittest.mock import patch

import pytest

from src.config.constants import (
    DEFAULT_GUIDANCE_SCALE,
    DEFAULT_NUM_INFERENCE_STEPS,
    DETECTION_THRESHOLD,
    FURNITURE_CLASS_IDS,
    NEGATIVE_UNIVERSAL,
    SAM_MODEL_ID,
    SDXL_MODEL_ID,
    TARGET_RESOLUTION,
    VALID_MODES,
    VALID_STYLES,
)
from src.config.settings import Config

# ── Constants tests ────────────────────────────────────────────────────────


class TestConstants:
    def test_target_resolution_is_tuple_512(self):
        assert TARGET_RESOLUTION == (512, 512)

    def test_detection_threshold_range(self):
        assert 0.0 < DETECTION_THRESHOLD < 1.0

    def test_valid_styles_contains_three(self):
        assert set(VALID_STYLES) == {"modern", "minimal", "luxury"}

    def test_valid_modes_contains_three(self):
        assert set(VALID_MODES) == {"generic", "prompt", "auto"}

    def test_sdxl_model_id_is_base_model(self):
        assert "stable-diffusion-xl-base" in SDXL_MODEL_ID

    def test_sam_model_id_is_facebook_sam(self):
        assert "facebook/sam" in SAM_MODEL_ID

    def test_negative_universal_is_non_empty_string(self):
        assert isinstance(NEGATIVE_UNIVERSAL, str)
        assert len(NEGATIVE_UNIVERSAL) > 0

    def test_furniture_class_ids_covers_required_objects(self):
        labels = set(FURNITURE_CLASS_IDS.values())
        assert "chair" in labels
        assert "couch" in labels
        assert "bed" in labels
        assert "dining table" in labels

    def test_guidance_scale_default(self):
        assert DEFAULT_GUIDANCE_SCALE == 7.5

    def test_inference_steps_default(self):
        assert DEFAULT_NUM_INFERENCE_STEPS == 50


# ── Config tests ───────────────────────────────────────────────────────────


class TestConfig:
    """Tests for Config dataclass construction and validation."""

    def _make_config(self, **kwargs) -> Config:
        """Helper: build a minimal valid Config."""
        defaults = dict(
            input_path="/tmp/input",
            output_dir="/tmp/output",
            style_mode="generic",
            hf_token="hf_test_token",
        )
        defaults.update(kwargs)
        return Config(**defaults)

    def test_valid_config_creates_successfully(self):
        cfg = self._make_config()
        assert cfg.input_path == "/tmp/input"
        assert cfg.style_mode == "generic"

    def test_default_style_is_modern(self):
        cfg = self._make_config()
        assert cfg.style == "modern"

    def test_default_guidance_scale(self):
        cfg = self._make_config()
        assert cfg.guidance_scale == DEFAULT_GUIDANCE_SCALE

    def test_default_inference_steps(self):
        cfg = self._make_config()
        assert cfg.num_inference_steps == DEFAULT_NUM_INFERENCE_STEPS

    def test_raises_on_empty_hf_token(self):
        with pytest.raises(ValueError, match="HF_TOKEN"):
            self._make_config(hf_token="")

    def test_raises_on_empty_input_path(self):
        with pytest.raises(ValueError, match="input_path"):
            self._make_config(input_path="")

    def test_raises_on_empty_output_dir(self):
        with pytest.raises(ValueError, match="output_dir"):
            self._make_config(output_dir="")

    def test_raises_on_invalid_style_mode(self):
        with pytest.raises(ValueError, match="style_mode"):
            self._make_config(style_mode="invalid_mode")

    def test_output_video_path_property(self):
        cfg = self._make_config()
        cfg.session_dir = "/tmp/session"
        assert cfg.output_video_path == os.path.join("/tmp/session", "output_video.mp4")

    def test_intermediate_dir_property(self):
        cfg = self._make_config()
        cfg.session_dir = "/tmp/session"
        assert cfg.intermediate_dir == os.path.join("/tmp/session", "intermediate")

    def test_generated_dir_property(self):
        cfg = self._make_config()
        cfg.session_dir = "/tmp/session"
        assert cfg.generated_dir == os.path.join("/tmp/session", "generated")

    def test_from_env_loads_hf_token(self):
        with patch.dict(os.environ, {"HF_TOKEN": "hf_env_token"}, clear=False):
            with patch("src.config.settings.load_dotenv"):
                cfg = Config.from_env(
                    input_path="/tmp/input",
                    output_dir="/tmp/out",
                    style_mode="auto",
                )
        assert cfg.hf_token == "hf_env_token"

    def test_from_env_raises_if_no_token(self):
        env = {k: v for k, v in os.environ.items() if k != "HF_TOKEN"}
        with patch.dict(os.environ, env, clear=True):
            with patch("src.config.settings.load_dotenv"):
                with pytest.raises(ValueError, match="HF_TOKEN"):
                    Config.from_env(
                        input_path="/tmp/input",
                        output_dir="/tmp/out",
                        style_mode="auto",
                    )
