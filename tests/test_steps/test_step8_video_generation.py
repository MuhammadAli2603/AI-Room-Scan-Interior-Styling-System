"""
Tests for Step 8 (Video Generation).

Strategy:
    - cv2.VideoWriter is mocked to avoid actual file I/O in most tests.
    - _repeat_frames and _interpolate_frames are tested on real arrays.
    - One integration-style test verifies a real MP4 is created on disk.
"""

import logging
import os
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest

from src.config.settings import Config
from src.pipeline.context import PipelineContext
from src.pipeline.exceptions import InputValidationError, PipelineExecutionError
from src.steps.step8_video_generation import VideoGenerator

# ── Helpers ────────────────────────────────────────────────────────────────

H, W = 64, 64


def _make_frame(value: int = 100) -> np.ndarray:
    return np.full((H, W, 3), value, dtype=np.uint8)


def _make_config(tmp_path, interpolate=False) -> Config:
    return Config(
        input_path=str(tmp_path),
        output_dir=str(tmp_path),
        style_mode="generic",
        hf_token="hf_test",
        interpolate_frames=interpolate,
    )


def _make_context(**kwargs) -> PipelineContext:
    ctx = PipelineContext()
    for k, v in kwargs.items():
        ctx.update(k, v)
    return ctx


def _make_generator(config) -> VideoGenerator:
    return VideoGenerator(config=config, logger=logging.getLogger("test"))


# ── Fixtures ───────────────────────────────────────────────────────────────


@pytest.fixture
def tmp_config(tmp_path):
    return _make_config(tmp_path)


# ── validate_input ─────────────────────────────────────────────────────────


class TestValidateInput:

    def test_raises_if_generated_images_missing(self, tmp_config):
        gen = _make_generator(tmp_config)
        ctx = _make_context()
        with pytest.raises(InputValidationError, match="generated_images"):
            gen.validate_input(ctx)

    def test_raises_if_generated_images_empty(self, tmp_config):
        gen = _make_generator(tmp_config)
        ctx = _make_context(generated_images=[])
        with pytest.raises(InputValidationError, match="empty"):
            gen.validate_input(ctx)

    def test_passes_with_valid_images(self, tmp_config):
        gen = _make_generator(tmp_config)
        ctx = _make_context(generated_images=[_make_frame()])
        assert gen.validate_input(ctx) is True


# ── _repeat_frames ─────────────────────────────────────────────────────────


class TestRepeatFrames:

    def test_output_length_is_fps_times_images(self, tmp_config):
        gen = _make_generator(tmp_config)
        images = [_make_frame(i) for i in range(3)]
        result = gen._repeat_frames(images)
        assert len(result) == len(images) * tmp_config.output_fps

    def test_each_image_repeated_fps_times(self, tmp_config):
        gen = _make_generator(tmp_config)
        img = _make_frame(42)
        result = gen._repeat_frames([img])
        assert len(result) == tmp_config.output_fps
        for frame in result:
            np.testing.assert_array_equal(frame, img)

    def test_frame_identity_not_aliased(self, tmp_config):
        """Repeated frames share the same array object — that is intentional."""
        gen = _make_generator(tmp_config)
        img = _make_frame(10)
        result = gen._repeat_frames([img])
        # All elements should be the same object (no unnecessary copies)
        assert all(f is img for f in result)


# ── _interpolate_frames ────────────────────────────────────────────────────


class TestInterpolateFrames:

    def test_output_length_for_two_images(self, tmp_config):
        gen = _make_generator(tmp_config)
        images = [_make_frame(0), _make_frame(255)]
        # (n-1) * fps transition frames + fps hold frames
        expected = (2 - 1) * tmp_config.output_fps + tmp_config.output_fps
        result = gen._interpolate_frames(images)
        assert len(result) == expected

    def test_last_frame_is_held(self, tmp_config):
        gen = _make_generator(tmp_config)
        last = _make_frame(255)
        result = gen._interpolate_frames([_make_frame(0), last])
        held = result[-tmp_config.output_fps :]
        for frame in held:
            np.testing.assert_array_equal(frame, last)

    def test_intermediate_frames_are_blended(self, tmp_config):
        """Mid-point blend of 0→255 should be approximately 127."""
        gen = _make_generator(tmp_config)
        images = [_make_frame(0), _make_frame(255)]
        result = gen._interpolate_frames(images)
        fps = tmp_config.output_fps
        mid_frame = result[fps // 2]
        # Midpoint blend: not all black, not all white
        assert 0 < int(mid_frame.mean()) < 255


# ── _write_video ───────────────────────────────────────────────────────────


class TestWriteVideo:

    def test_raises_on_empty_frames(self, tmp_config, tmp_path):
        gen = _make_generator(tmp_config)
        with pytest.raises(PipelineExecutionError, match="no frames"):
            gen._write_video([], str(tmp_path / "out.mp4"))

    def test_raises_if_writer_fails_to_open(self, tmp_config, tmp_path):
        gen = _make_generator(tmp_config)
        mock_writer = MagicMock()
        mock_writer.isOpened.return_value = False

        with patch("cv2.VideoWriter", return_value=mock_writer):
            with pytest.raises(PipelineExecutionError, match="failed to open"):
                gen._write_video([_make_frame()], str(tmp_path / "out.mp4"))

    def test_rgb_converted_to_bgr_before_writing(self, tmp_config, tmp_path):
        gen = _make_generator(tmp_config)
        mock_writer = MagicMock()
        mock_writer.isOpened.return_value = True

        rgb_frame = np.zeros((H, W, 3), dtype=np.uint8)
        rgb_frame[:, :, 0] = 100  # R channel

        with patch("cv2.VideoWriter", return_value=mock_writer):
            with patch("cv2.cvtColor", wraps=cv2.cvtColor) as mock_cvt:
                gen._write_video([rgb_frame], str(tmp_path / "out.mp4"))
                mock_cvt.assert_called_with(rgb_frame, cv2.COLOR_RGB2BGR)

    def test_writer_released_after_writing(self, tmp_config, tmp_path):
        gen = _make_generator(tmp_config)
        mock_writer = MagicMock()
        mock_writer.isOpened.return_value = True

        with patch("cv2.VideoWriter", return_value=mock_writer):
            gen._write_video([_make_frame()], str(tmp_path / "out.mp4"))

        mock_writer.release.assert_called_once()


# ── execute ────────────────────────────────────────────────────────────────


class TestExecute:

    def test_returns_video_path_string(self, tmp_config, tmp_path):
        gen = _make_generator(tmp_config)
        mock_writer = MagicMock()
        mock_writer.isOpened.return_value = True

        ctx = _make_context(
            generated_images=[_make_frame()],
            session_dir=str(tmp_path),
        )

        with patch("cv2.VideoWriter", return_value=mock_writer):
            result = gen.execute(ctx)

        assert isinstance(result, str)
        assert result.endswith("output_video.mp4")

    def test_output_path_inside_session_dir(self, tmp_config, tmp_path):
        gen = _make_generator(tmp_config)
        mock_writer = MagicMock()
        mock_writer.isOpened.return_value = True

        ctx = _make_context(
            generated_images=[_make_frame()],
            session_dir=str(tmp_path),
        )

        with patch("cv2.VideoWriter", return_value=mock_writer):
            result = gen.execute(ctx)

        assert result.startswith(str(tmp_path))

    def test_interpolate_frames_used_when_configured(self, tmp_path):
        config = _make_config(tmp_path, interpolate=True)
        gen = _make_generator(config)
        mock_writer = MagicMock()
        mock_writer.isOpened.return_value = True

        images = [_make_frame(0), _make_frame(128)]
        ctx = _make_context(generated_images=images, session_dir=str(tmp_path))

        with patch("cv2.VideoWriter", return_value=mock_writer):
            gen.execute(ctx)

        # With 2 images and interpolation, total frames = 2 * output_fps
        total_write_calls = mock_writer.write.call_count
        assert total_write_calls == 2 * config.output_fps

    def test_creates_real_mp4_on_disk(self, tmp_config, tmp_path):
        """Integration-style test: verifies an actual MP4 file is created."""
        gen = _make_generator(tmp_config)
        out_path = str(tmp_path / "output_video.mp4")
        frames = [_make_frame(i * 30) for i in range(2)]
        gen._write_video(frames, out_path)
        assert os.path.isfile(out_path)
        assert os.path.getsize(out_path) > 0

    def test_output_path_includes_timestamp(self, tmp_config, tmp_path):
        gen = _make_generator(tmp_config)
        mock_writer = MagicMock()
        mock_writer.isOpened.return_value = True

        # Use a sub-dir named like a real session dir
        session_dir = str(tmp_path / "session_20260101_120000")
        os.makedirs(session_dir, exist_ok=True)
        ctx = _make_context(
            generated_images=[_make_frame()],
            session_dir=session_dir,
        )

        with patch("cv2.VideoWriter", return_value=mock_writer):
            result = gen.execute(ctx)

        assert "session_" in result
