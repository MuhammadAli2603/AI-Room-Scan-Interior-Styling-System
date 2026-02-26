"""
Integration tests for the full 8-step pipeline.

Strategy:
    - All external calls (HuggingFace API, torch.hub, YOLO) are mocked.
    - cv2.VideoWriter is mocked to avoid real media I/O.
    - Heavy model methods (_load_model, predict/detect) are patched at the
      method level so no network downloads occur.
    - The pipeline is run end-to-end from PipelineOrchestrator.execute()
      through to a context containing "video_path".

These tests verify that:
    1. All 8 steps wire together correctly.
    2. The context accumulates keys from each step in order.
    3. API failures in Step 7 trigger fallback (original frame) behaviour.
    4. Generic, prompt, and auto modes all complete without error.
"""

import logging
import os
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest
from PIL import Image

from src.config.settings import Config
from src.models.api_client import HuggingFaceAPIClient
from src.pipeline.orchestrator import PipelineOrchestrator
from src.steps.step1_input_processing import InputProcessor
from src.steps.step2_depth_estimation import DepthEstimator
from src.steps.step3_object_detection import ObjectDetector
from src.steps.step4_segmentation import Segmenter
from src.steps.step5_scene_understanding import SceneAnalyzer
from src.steps.step6_prompt_generation import PromptGenerator
from src.steps.step7_image_generation import ImageGenerator
from src.steps.step8_video_generation import VideoGenerator

# ── Constants ──────────────────────────────────────────────────────────────

H, W = 64, 64
N_FRAMES = 3  # must be >= MIN_IMAGES (3)


# ── Shared fixtures ────────────────────────────────────────────────────────


@pytest.fixture
def sample_frame():
    return np.full((H, W, 3), 100, dtype=np.uint8)


@pytest.fixture
def sample_pil_image():
    arr = np.full((H, W, 3), 150, dtype=np.uint8)
    return Image.fromarray(arr, mode="RGB")


@pytest.fixture
def tmp_config(tmp_path):
    return Config(
        input_path=str(tmp_path / "input"),
        output_dir=str(tmp_path / "outputs"),
        style_mode="generic",
        hf_token="hf_test",
    )


# ── Mock factories ─────────────────────────────────────────────────────────


def _mock_api_client(pil_image: Image.Image) -> HuggingFaceAPIClient:
    """Return a mock API client that always returns pil_image."""
    client = MagicMock(spec=HuggingFaceAPIClient)
    client.text_to_image.return_value = pil_image
    client.segment_image.return_value = []
    return client


def _build_orchestrator(config, logger, api_client) -> PipelineOrchestrator:
    orchestrator = PipelineOrchestrator(config, logger)
    orchestrator.register_step(InputProcessor(config, logger))
    orchestrator.register_step(DepthEstimator(config, logger))
    orchestrator.register_step(ObjectDetector(config, logger))
    orchestrator.register_step(Segmenter(config, logger, api_client=api_client))
    orchestrator.register_step(SceneAnalyzer(config, logger))
    orchestrator.register_step(PromptGenerator(config, logger))
    orchestrator.register_step(ImageGenerator(config, logger, api_client=api_client))
    orchestrator.register_step(VideoGenerator(config, logger))
    return orchestrator


def _create_input_images(input_dir: str, frame: np.ndarray, n: int = N_FRAMES) -> None:
    """Write n JPEG images to input_dir."""
    os.makedirs(input_dir, exist_ok=True)
    bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    for i in range(n):
        cv2.imwrite(os.path.join(input_dir, f"frame_{i:03d}.jpg"), bgr)


# ── Shared context patcher ─────────────────────────────────────────────────


def _pipeline_patches(depth_val: float = 0.5):
    """
    Return a list of (patch target, kwargs) for the heavy model methods.

    Patches MiDaSWrapper._load_model, MiDaSWrapper.predict,
    YOLOWrapper._load_model, YOLOWrapper.detect, and cv2.VideoWriter.
    """
    depth_map = np.full((H, W), depth_val, dtype=np.float32)
    mock_writer = MagicMock()
    mock_writer.isOpened.return_value = True

    return depth_map, mock_writer


# ── Helper: run pipeline with image-dir input ─────────────────────────────


def _run_pipeline_with_image_dir(
    config,
    tmp_path,
    sample_frame,
    pil_image,
    style_mode="generic",
    style="modern",
    custom_prompt="",
    n_frames=N_FRAMES,
):
    """
    Seed an image directory, patch all externals, and execute the pipeline.

    Returns the final PipelineContext.
    """
    logger = logging.getLogger("integration_test")

    # Create input image files
    input_dir = str(tmp_path / "input")
    _create_input_images(input_dir, sample_frame, n_frames)
    config.input_path = input_dir

    depth_map, mock_writer = _pipeline_patches()
    api_client = _mock_api_client(pil_image)
    orchestrator = _build_orchestrator(config, logger, api_client)

    with patch(
        "src.models.depth_model.MiDaSWrapper._load_model", return_value=None
    ), patch(
        "src.models.depth_model.MiDaSWrapper.predict", return_value=depth_map
    ), patch(
        "src.models.detection_model.YOLOWrapper._load_model", return_value=None
    ), patch(
        "src.models.detection_model.YOLOWrapper.detect",
        return_value={"boxes": [], "labels": [], "scores": []},
    ), patch(
        "cv2.VideoWriter", return_value=mock_writer
    ):
        context = orchestrator.execute(
            input_path=input_dir,
            style_mode=style_mode,
            style=style,
            custom_prompt=custom_prompt,
        )

    return context


# ── Tests: generic mode ────────────────────────────────────────────────────


class TestGenericMode:

    def test_pipeline_completes_without_error(
        self, tmp_config, tmp_path, sample_frame, sample_pil_image
    ):
        context = _run_pipeline_with_image_dir(
            tmp_config,
            tmp_path,
            sample_frame,
            sample_pil_image,
            style_mode="generic",
            style="modern",
        )
        assert context is not None

    def test_context_has_video_path(
        self, tmp_config, tmp_path, sample_frame, sample_pil_image
    ):
        context = _run_pipeline_with_image_dir(
            tmp_config,
            tmp_path,
            sample_frame,
            sample_pil_image,
            style_mode="generic",
            style="modern",
        )
        assert context.has("video_path")
        assert context.get("video_path").endswith("output_video.mp4")

    def test_context_has_all_step_outputs(
        self, tmp_config, tmp_path, sample_frame, sample_pil_image
    ):
        context = _run_pipeline_with_image_dir(
            tmp_config,
            tmp_path,
            sample_frame,
            sample_pil_image,
            style_mode="generic",
            style="modern",
        )
        for key in (
            "frames",
            "depth_maps",
            "detections",
            "segmentations",
            "scene_data",
            "prompts",
            "generated_images",
            "video_path",
        ):
            assert context.has(key), f"Missing context key: '{key}'"

    def test_generated_images_count_matches_frames(
        self, tmp_config, tmp_path, sample_frame, sample_pil_image
    ):
        context = _run_pipeline_with_image_dir(
            tmp_config,
            tmp_path,
            sample_frame,
            sample_pil_image,
            style_mode="generic",
            style="luxury",
        )
        assert len(context.get("generated_images")) == len(context.get("frames"))

    def test_timing_recorded_for_all_steps(
        self, tmp_config, tmp_path, sample_frame, sample_pil_image
    ):
        context = _run_pipeline_with_image_dir(
            tmp_config,
            tmp_path,
            sample_frame,
            sample_pil_image,
        )
        assert len(context.timing) == 8


# ── Tests: prompt mode ────────────────────────────────────────────────────


class TestPromptMode:

    def test_pipeline_completes_in_prompt_mode(
        self, tmp_path, sample_frame, sample_pil_image
    ):
        config = Config(
            input_path=str(tmp_path / "input"),
            output_dir=str(tmp_path / "outputs"),
            style_mode="prompt",
            hf_token="hf_test",
            custom_prompt="Cozy Scandinavian bedroom",
        )
        context = _run_pipeline_with_image_dir(
            config,
            tmp_path,
            sample_frame,
            sample_pil_image,
            style_mode="prompt",
            custom_prompt="Cozy Scandinavian bedroom",
        )
        assert context.has("video_path")

    def test_custom_prompt_used_in_generation(
        self, tmp_path, sample_frame, sample_pil_image
    ):
        config = Config(
            input_path=str(tmp_path / "input"),
            output_dir=str(tmp_path / "outputs"),
            style_mode="prompt",
            hf_token="hf_test",
            custom_prompt="Dark moody library",
        )
        logger = logging.getLogger("test")
        input_dir = str(tmp_path / "input")
        _create_input_images(input_dir, sample_frame)

        api_client = _mock_api_client(sample_pil_image)
        mock_writer = MagicMock()
        mock_writer.isOpened.return_value = True
        depth_map = np.full((H, W), 0.5, dtype=np.float32)

        orchestrator = _build_orchestrator(config, logger, api_client)

        with patch(
            "src.models.depth_model.MiDaSWrapper._load_model", return_value=None
        ), patch(
            "src.models.depth_model.MiDaSWrapper.predict", return_value=depth_map
        ), patch(
            "src.models.detection_model.YOLOWrapper._load_model", return_value=None
        ), patch(
            "src.models.detection_model.YOLOWrapper.detect",
            return_value={"boxes": [], "labels": [], "scores": []},
        ), patch(
            "cv2.VideoWriter", return_value=mock_writer
        ):
            context = orchestrator.execute(
                input_path=input_dir,
                style_mode="prompt",
                custom_prompt="Dark moody library",
            )

        # Verify prompt contains user's text
        prompts = context.get("prompts")
        assert any("Dark moody library" in pos for pos, _ in prompts)


# ── Tests: auto mode ──────────────────────────────────────────────────────


class TestAutoMode:

    def test_pipeline_completes_in_auto_mode(
        self, tmp_path, sample_frame, sample_pil_image
    ):
        config = Config(
            input_path=str(tmp_path / "input"),
            output_dir=str(tmp_path / "outputs"),
            style_mode="auto",
            hf_token="hf_test",
        )
        context = _run_pipeline_with_image_dir(
            config,
            tmp_path,
            sample_frame,
            sample_pil_image,
            style_mode="auto",
        )
        assert context.has("video_path")

    def test_auto_prompts_are_non_empty(self, tmp_path, sample_frame, sample_pil_image):
        config = Config(
            input_path=str(tmp_path / "input"),
            output_dir=str(tmp_path / "outputs"),
            style_mode="auto",
            hf_token="hf_test",
        )
        context = _run_pipeline_with_image_dir(
            config,
            tmp_path,
            sample_frame,
            sample_pil_image,
            style_mode="auto",
        )
        prompts = context.get("prompts")
        assert all(pos.strip() and neg.strip() for pos, neg in prompts)


# ── Tests: API failure fallback ───────────────────────────────────────────


class TestAPIFailureFallback:

    def test_pipeline_continues_on_api_failure(
        self, tmp_config, tmp_path, sample_frame, sample_pil_image
    ):
        """Pipeline should complete even when image generation API always fails."""
        logger = logging.getLogger("test")
        input_dir = str(tmp_path / "input")
        _create_input_images(input_dir, sample_frame, N_FRAMES)

        failing_client = MagicMock(spec=HuggingFaceAPIClient)
        failing_client.text_to_image.side_effect = RuntimeError("API unavailable")
        failing_client.segment_image.return_value = []

        mock_writer = MagicMock()
        mock_writer.isOpened.return_value = True
        depth_map = np.full((H, W), 0.5, dtype=np.float32)

        orchestrator = _build_orchestrator(tmp_config, logger, failing_client)

        with patch(
            "src.models.depth_model.MiDaSWrapper._load_model", return_value=None
        ), patch(
            "src.models.depth_model.MiDaSWrapper.predict", return_value=depth_map
        ), patch(
            "src.models.detection_model.YOLOWrapper._load_model", return_value=None
        ), patch(
            "src.models.detection_model.YOLOWrapper.detect",
            return_value={"boxes": [], "labels": [], "scores": []},
        ), patch(
            "cv2.VideoWriter", return_value=mock_writer
        ), patch(
            "time.sleep"
        ):
            context = orchestrator.execute(
                input_path=input_dir,
                style_mode="generic",
                style="modern",
            )

        # Pipeline must still complete and "generated_images" contains fallback frames
        assert context.has("generated_images")
        generated = context.get("generated_images")
        assert len(generated) == N_FRAMES
        # Each fallback frame is a valid RGB array (resized to 512x512 by Step 1)
        for gen_frame in generated:
            assert isinstance(gen_frame, np.ndarray)
            assert gen_frame.ndim == 3
            assert gen_frame.shape[2] == 3
