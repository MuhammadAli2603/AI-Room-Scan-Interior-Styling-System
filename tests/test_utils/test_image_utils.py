"""
Tests for src/utils/image_utils.py
"""

import os

import numpy as np
import pytest
from PIL import Image

from src.utils.image_utils import (
    load_image,
    numpy_to_pil,
    pil_to_numpy,
    resize_image,
    save_image,
    validate_image_file,
)


@pytest.fixture
def sample_rgb_array():
    """128x128 solid-blue RGB image as numpy array."""
    img = np.zeros((128, 128, 3), dtype=np.uint8)
    img[:, :, 2] = 255  # Blue channel
    return img


@pytest.fixture
def sample_png(tmp_path, sample_rgb_array):
    """Write a real PNG to a temp file and return the path."""
    path = str(tmp_path / "test.png")
    import cv2

    bgr = cv2.cvtColor(sample_rgb_array, cv2.COLOR_RGB2BGR)
    cv2.imwrite(path, bgr)
    return path


class TestLoadImage:
    def test_loads_valid_png(self, sample_png):
        img = load_image(sample_png)
        assert isinstance(img, np.ndarray)
        assert img.ndim == 3
        assert img.shape[2] == 3

    def test_returns_rgb_not_bgr(self, sample_png):
        img = load_image(sample_png)
        # Our test image is solid blue (R=0, G=0, B=255)
        # If BGR conversion is wrong we'd get R=255 instead
        assert int(img[0, 0, 2]) == 255  # Blue channel should be 255
        assert int(img[0, 0, 0]) == 0  # Red channel should be 0

    def test_raises_file_not_found(self):
        with pytest.raises(FileNotFoundError, match="not found"):
            load_image("/nonexistent/path/image.png")

    def test_raises_on_unsupported_extension(self, tmp_path):
        p = tmp_path / "file.bmp"
        p.write_bytes(b"fake")
        with pytest.raises(ValueError, match="Unsupported image format"):
            load_image(str(p))


class TestSaveImage:
    def test_saves_image_to_disk(self, tmp_path, sample_rgb_array):
        path = str(tmp_path / "out.png")
        save_image(sample_rgb_array, path)
        assert os.path.exists(path)

    def test_creates_parent_directories(self, tmp_path, sample_rgb_array):
        path = str(tmp_path / "deep" / "nested" / "out.png")
        save_image(sample_rgb_array, path)
        assert os.path.exists(path)

    def test_raises_on_wrong_shape(self, tmp_path):
        bad_img = np.zeros((100, 100), dtype=np.uint8)  # grayscale, no channel dim
        with pytest.raises(ValueError, match="3-channel"):
            save_image(bad_img, str(tmp_path / "out.png"))


class TestResizeImage:
    def test_resizes_to_target(self, sample_rgb_array):
        resized = resize_image(sample_rgb_array, target_size=(64, 64))
        assert resized.shape == (64, 64, 3)

    def test_default_target_is_512(self, sample_rgb_array):
        resized = resize_image(sample_rgb_array)
        assert resized.shape == (512, 512, 3)

    def test_returns_numpy_array(self, sample_rgb_array):
        resized = resize_image(sample_rgb_array, (256, 256))
        assert isinstance(resized, np.ndarray)


class TestValidateImageFile:
    def test_returns_true_for_valid_png(self, sample_png):
        assert validate_image_file(sample_png) is True

    def test_returns_false_for_nonexistent(self):
        assert validate_image_file("/no/such/file.png") is False

    def test_returns_false_for_unsupported_extension(self, tmp_path):
        p = tmp_path / "file.bmp"
        p.write_bytes(b"fake")
        assert validate_image_file(str(p)) is False

    def test_returns_false_for_directory(self, tmp_path):
        assert validate_image_file(str(tmp_path)) is False


class TestConversions:
    def test_numpy_to_pil_returns_pil_image(self, sample_rgb_array):
        pil_img = numpy_to_pil(sample_rgb_array)
        assert isinstance(pil_img, Image.Image)
        assert pil_img.mode == "RGB"

    def test_numpy_to_pil_preserves_size(self, sample_rgb_array):
        pil_img = numpy_to_pil(sample_rgb_array)
        assert pil_img.size == (128, 128)  # PIL uses (W, H)

    def test_pil_to_numpy_returns_ndarray(self, sample_rgb_array):
        pil_img = numpy_to_pil(sample_rgb_array)
        back = pil_to_numpy(pil_img)
        assert isinstance(back, np.ndarray)
        assert back.shape == sample_rgb_array.shape

    def test_pil_to_numpy_converts_rgba_to_rgb(self):
        rgba = Image.new("RGBA", (10, 10), (255, 0, 0, 128))
        arr = pil_to_numpy(rgba)
        assert arr.shape[2] == 3

    def test_round_trip_preserves_values(self, sample_rgb_array):
        pil_img = numpy_to_pil(sample_rgb_array)
        restored = pil_to_numpy(pil_img)
        np.testing.assert_array_equal(sample_rgb_array, restored)
