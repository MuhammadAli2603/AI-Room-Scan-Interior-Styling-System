"""
Tests for src/steps/step1_input_processing.py (InputProcessor — Step 1).

Strategy:
    - Real image files are created with cv2 in tmp_path fixtures.
    - Video extraction is tested using a real tiny MP4 written by cv2.VideoWriter.
    - No network calls or heavy models required.
"""

import logging

import cv2
import numpy as np
import pytest

from src.config.settings import Config
from src.pipeline.context import PipelineContext
from src.pipeline.exceptions import InputValidationError
from src.steps.step1_input_processing import InputProcessor

# ── Fixtures ───────────────────────────────────────────────────────────────


@pytest.fixture
def config(tmp_path):
    return Config(
        input_path=str(tmp_path / "input"),
        output_dir=str(tmp_path / "output"),
        style_mode="generic",
        hf_token="hf_test",
    )


@pytest.fixture
def logger():
    return logging.getLogger("test.step1")


@pytest.fixture
def step(config, logger):
    return InputProcessor(config, logger)


@pytest.fixture
def image_dir(tmp_path):
    """Create a directory with 3 valid 100×100 PNG images."""
    d = tmp_path / "images"
    d.mkdir()
    for i in range(3):
        img = np.full((100, 100, 3), i * 80, dtype=np.uint8)
        bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(d / f"room_{i:02d}.png"), bgr)
    return str(d)


@pytest.fixture
def single_image(tmp_path):
    """Create a single valid 200×150 PNG image."""
    path = str(tmp_path / "room.png")
    img = np.full((150, 200, 3), 128, dtype=np.uint8)
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    cv2.imwrite(path, bgr)
    return path


@pytest.fixture
def tiny_video(tmp_path):
    """
    Create a minimal 30-frame MP4 at 30 FPS (≈ 1 second) using cv2.VideoWriter.
    Returns the path to the video file.
    """
    path = str(tmp_path / "room.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(path, fourcc, 30, (64, 64))
    for i in range(30):
        frame = np.full((64, 64, 3), i * 8, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return path


def _make_context(input_path: str) -> PipelineContext:
    ctx = PipelineContext()
    ctx.update("input_path", input_path)
    return ctx


# ── validate_input tests ───────────────────────────────────────────────────


class TestValidateInput:
    def test_passes_with_valid_image_dir(self, step, image_dir):
        ctx = _make_context(image_dir)
        assert step.validate_input(ctx) is True

    def test_passes_with_valid_single_image(self, step, single_image):
        ctx = _make_context(single_image)
        assert step.validate_input(ctx) is True

    def test_raises_when_input_path_missing_from_context(self, step):
        ctx = PipelineContext()  # no "input_path" key
        with pytest.raises(InputValidationError, match="input_path"):
            step.validate_input(ctx)

    def test_raises_when_path_does_not_exist(self, step, tmp_path):
        ctx = _make_context(str(tmp_path / "nonexistent"))
        with pytest.raises(InputValidationError):
            step.validate_input(ctx)


# ── execute with image directory ───────────────────────────────────────────


class TestExecuteWithImageDirectory:
    def test_returns_list_of_frames(self, step, image_dir):
        ctx = _make_context(image_dir)
        frames = step.execute(ctx)
        assert isinstance(frames, list)
        assert len(frames) == 3

    def test_all_frames_are_numpy_arrays(self, step, image_dir):
        ctx = _make_context(image_dir)
        frames = step.execute(ctx)
        for f in frames:
            assert isinstance(f, np.ndarray)

    def test_frames_resized_to_512x512(self, step, image_dir):
        ctx = _make_context(image_dir)
        frames = step.execute(ctx)
        for f in frames:
            assert f.shape == (512, 512, 3), f"Expected (512,512,3), got {f.shape}"

    def test_frames_are_uint8(self, step, image_dir):
        ctx = _make_context(image_dir)
        frames = step.execute(ctx)
        for f in frames:
            assert f.dtype == np.uint8

    def test_input_type_stored_as_image(self, step, image_dir):
        ctx = _make_context(image_dir)
        step.execute(ctx)
        assert ctx.get("input_type") == "image"

    def test_raises_on_too_few_images(self, step, tmp_path):
        """Directory with only 1 image should raise (MIN_IMAGES=3)."""
        d = tmp_path / "one_img"
        d.mkdir()
        img = np.zeros((50, 50, 3), dtype=np.uint8)
        cv2.imwrite(str(d / "single.png"), img)
        ctx = _make_context(str(d))
        with pytest.raises(InputValidationError, match="Minimum required"):
            step.execute(ctx)

    def test_truncates_to_max_images(self, step, tmp_path):
        """Directory with 8 images should only return MAX_IMAGES=6."""
        d = tmp_path / "many_imgs"
        d.mkdir()
        for i in range(8):
            img = np.full((50, 50, 3), i * 30, dtype=np.uint8)
            cv2.imwrite(str(d / f"img_{i:02d}.png"), img)
        ctx = _make_context(str(d))
        frames = step.execute(ctx)
        assert len(frames) == 6


# ── execute with single image ──────────────────────────────────────────────


class TestExecuteWithSingleImage:
    def test_single_image_returns_one_frame(self, step, single_image):
        ctx = _make_context(single_image)
        frames = step.execute(ctx)
        assert len(frames) == 1

    def test_single_image_resized_correctly(self, step, single_image):
        ctx = _make_context(single_image)
        frames = step.execute(ctx)
        assert frames[0].shape == (512, 512, 3)

    def test_single_image_input_type_is_image(self, step, single_image):
        ctx = _make_context(single_image)
        step.execute(ctx)
        assert ctx.get("input_type") == "image"


# ── execute with video ─────────────────────────────────────────────────────


class TestExecuteWithVideo:
    def test_video_returns_frames(self, step, tiny_video):
        ctx = _make_context(tiny_video)
        frames = step.execute(ctx)
        # 30 frames at 30 FPS → 1 frame extracted at 1 FPS
        assert isinstance(frames, list)
        assert len(frames) >= 1

    def test_video_frames_resized_to_512x512(self, step, tiny_video):
        ctx = _make_context(tiny_video)
        frames = step.execute(ctx)
        for f in frames:
            assert f.shape == (512, 512, 3)

    def test_video_input_type_stored(self, step, tiny_video):
        ctx = _make_context(tiny_video)
        step.execute(ctx)
        assert ctx.get("input_type") == "video"

    def test_video_frames_are_rgb_not_bgr(self, step, tmp_path):
        """
        Write a video where every frame is solid red (R=255, G=0, B=0).
        After extraction and BGR→RGB conversion the first channel should be 255.
        """
        path = str(tmp_path / "red.mp4")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(path, fourcc, 30, (64, 64))
        for _ in range(30):
            # OpenCV VideoWriter expects BGR; red in BGR = (0, 0, 255)
            red_bgr = np.zeros((64, 64, 3), dtype=np.uint8)
            red_bgr[:, :, 2] = 255
            writer.write(red_bgr)
        writer.release()

        ctx = _make_context(path)
        frames = step.execute(ctx)
        # After cvtColor BGR→RGB: red channel (index 0) should be dominant.
        # We allow a tolerance of ±10 because MP4 codec compression is lossy
        # and may shift values slightly (e.g. 255→252). The key check is that
        # channel 0 (R) is high and channel 2 (B) is low — proving the
        # BGR→RGB swap happened correctly.
        assert int(frames[0][0, 0, 0]) >= 200  # Red channel is high
        assert int(frames[0][0, 0, 2]) <= 10  # Blue channel is low


# ── Output key & step metadata ─────────────────────────────────────────────


class TestStepMetadata:
    def test_output_key_is_frames(self, step):
        assert step.output_key == "frames"

    def test_step_name(self, step):
        assert step.name == "Input Processing"

    def test_is_video_detects_mp4(self, step):
        assert step._is_video("clip.mp4") is True

    def test_is_video_detects_avi(self, step):
        assert step._is_video("clip.avi") is True

    def test_is_video_returns_false_for_image(self, step):
        assert step._is_video("room.jpg") is False

    def test_is_video_returns_false_for_png(self, step):
        assert step._is_video("room.png") is False
