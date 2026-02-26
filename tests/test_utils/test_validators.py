"""
Tests for src/utils/validators.py
"""

import pytest

from src.pipeline.exceptions import InputValidationError
from src.utils.validators import (
    validate_image_count,
    validate_input_path,
    validate_input_type,
    validate_mode,
    validate_prompt,
    validate_style,
)


class TestValidateInputPath:
    def test_accepts_existing_video_file(self, tmp_path):
        f = tmp_path / "room.mp4"
        f.write_bytes(b"fake")
        result = validate_input_path(str(f))
        assert result == str(f)

    def test_accepts_existing_image_file(self, tmp_path):
        f = tmp_path / "room.jpg"
        f.write_bytes(b"fake")
        result = validate_input_path(str(f))
        assert result == str(f)

    def test_accepts_directory_with_images(self, tmp_path):
        (tmp_path / "img1.jpg").write_bytes(b"x")
        (tmp_path / "img2.png").write_bytes(b"x")
        result = validate_input_path(str(tmp_path))
        assert result == str(tmp_path)

    def test_raises_on_empty_string(self):
        with pytest.raises(InputValidationError, match="empty"):
            validate_input_path("")

    def test_raises_on_nonexistent_path(self):
        with pytest.raises(InputValidationError, match="does not exist"):
            validate_input_path("/no/such/path.mp4")

    def test_raises_on_empty_image_directory(self, tmp_path):
        with pytest.raises(InputValidationError, match="No supported images"):
            validate_input_path(str(tmp_path))

    def test_raises_on_unsupported_file_extension(self, tmp_path):
        f = tmp_path / "file.txt"
        f.write_bytes(b"x")
        with pytest.raises(InputValidationError, match="Unsupported file type"):
            validate_input_path(str(f))


class TestValidateInputType:
    def test_video_file_returns_video(self, tmp_path):
        f = tmp_path / "clip.mp4"
        f.write_bytes(b"x")
        assert validate_input_type(str(f)) == "video"

    def test_image_file_returns_image(self, tmp_path):
        f = tmp_path / "photo.png"
        f.write_bytes(b"x")
        assert validate_input_type(str(f)) == "image"

    def test_directory_returns_image(self, tmp_path):
        assert validate_input_type(str(tmp_path)) == "image"

    def test_avi_returns_video(self, tmp_path):
        f = tmp_path / "clip.avi"
        f.write_bytes(b"x")
        assert validate_input_type(str(f)) == "video"


class TestValidateImageCount:
    def test_accepts_min_images(self):
        validate_image_count(["a.jpg", "b.jpg", "c.jpg"])  # MIN_IMAGES = 3

    def test_accepts_max_images(self):
        paths = [f"img{i}.jpg" for i in range(6)]  # MAX_IMAGES = 6
        validate_image_count(paths)

    def test_raises_on_too_few(self):
        with pytest.raises(InputValidationError, match="At least"):
            validate_image_count(["a.jpg", "b.jpg"])

    def test_raises_on_too_many(self):
        paths = [f"img{i}.jpg" for i in range(7)]
        with pytest.raises(InputValidationError, match="At most"):
            validate_image_count(paths)


class TestValidatePrompt:
    def test_accepts_valid_prompt(self):
        prompt = "A cozy scandinavian bedroom with warm lighting"
        result = validate_prompt(prompt)
        assert result == prompt

    def test_strips_whitespace(self):
        result = validate_prompt("  valid prompt text here  ")
        assert result == "valid prompt text here"

    def test_raises_on_empty(self):
        with pytest.raises(InputValidationError, match="empty"):
            validate_prompt("")

    def test_raises_on_too_short(self):
        with pytest.raises(InputValidationError, match="too short"):
            validate_prompt("short")

    def test_raises_on_too_long(self):
        with pytest.raises(InputValidationError, match="too long"):
            validate_prompt("x" * 501)

    def test_raises_on_none_equivalent(self):
        with pytest.raises(InputValidationError):
            validate_prompt("   ")


class TestValidateStyle:
    def test_accepts_modern(self):
        assert validate_style("modern") == "modern"

    def test_accepts_minimal(self):
        assert validate_style("minimal") == "minimal"

    def test_accepts_luxury(self):
        assert validate_style("luxury") == "luxury"

    def test_normalises_uppercase(self):
        assert validate_style("MODERN") == "modern"

    def test_raises_on_unknown_style(self):
        with pytest.raises(InputValidationError, match="Unknown style"):
            validate_style("rustic")


class TestValidateMode:
    def test_accepts_generic(self):
        assert validate_mode("generic") == "generic"

    def test_accepts_prompt(self):
        assert validate_mode("prompt") == "prompt"

    def test_accepts_auto(self):
        assert validate_mode("auto") == "auto"

    def test_normalises_uppercase(self):
        assert validate_mode("AUTO") == "auto"

    def test_raises_on_unknown_mode(self):
        with pytest.raises(InputValidationError, match="Unknown mode"):
            validate_mode("manual")
