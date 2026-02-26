"""
Tests for src/main.py (CLI entry point).

Strategy:
    - parse_args() and validate_args() are tested with synthetic argv lists.
    - main() is tested with all external calls mocked (no real pipeline).
"""

from unittest.mock import MagicMock, patch

import pytest

from src.main import parse_args, validate_args
from src.pipeline.exceptions import InputValidationError

# ── parse_args ─────────────────────────────────────────────────────────────


class TestParseArgs:

    def _parse(self, *args):
        return parse_args(list(args))

    def test_required_input_and_mode(self):
        args = self._parse("--input", "/path/to/room", "--mode", "generic")
        assert args.input == "/path/to/room"
        assert args.mode == "generic"

    def test_default_style_is_modern(self):
        args = self._parse("--input", "/p", "--mode", "generic")
        assert args.style == "modern"

    def test_custom_style_luxury(self):
        args = self._parse("--input", "/p", "--mode", "generic", "--style", "luxury")
        assert args.style == "luxury"

    def test_default_output_dir(self):
        args = self._parse("--input", "/p", "--mode", "generic")
        assert args.output == "./outputs"

    def test_custom_output_dir(self):
        args = self._parse("--input", "/p", "--mode", "generic", "--output", "/my/out")
        assert args.output == "/my/out"

    def test_prompt_arg(self):
        args = self._parse("--input", "/p", "--mode", "prompt", "--prompt", "Cool room")
        assert args.prompt == "Cool room"

    def test_save_intermediate_flag(self):
        args = self._parse("--input", "/p", "--mode", "auto", "--save-intermediate")
        assert args.save_intermediate is True

    def test_save_intermediate_default_is_false(self):
        args = self._parse("--input", "/p", "--mode", "auto")
        assert args.save_intermediate is False

    def test_guidance_scale_default(self):
        args = self._parse("--input", "/p", "--mode", "generic")
        from src.config.constants import DEFAULT_GUIDANCE_SCALE

        assert args.guidance_scale == DEFAULT_GUIDANCE_SCALE

    def test_guidance_scale_custom(self):
        args = self._parse(
            "--input", "/p", "--mode", "generic", "--guidance-scale", "9.0"
        )
        assert args.guidance_scale == 9.0

    def test_steps_default(self):
        args = self._parse("--input", "/p", "--mode", "generic")
        from src.config.constants import DEFAULT_NUM_INFERENCE_STEPS

        assert args.steps == DEFAULT_NUM_INFERENCE_STEPS

    def test_log_level_default(self):
        args = self._parse("--input", "/p", "--mode", "generic")
        assert args.log_level == "INFO"

    def test_log_level_debug(self):
        args = self._parse("--input", "/p", "--mode", "generic", "--log-level", "DEBUG")
        assert args.log_level == "DEBUG"

    def test_invalid_mode_raises_system_exit(self):
        with pytest.raises(SystemExit):
            self._parse("--input", "/p", "--mode", "invalid_mode")

    def test_missing_input_raises_system_exit(self):
        with pytest.raises(SystemExit):
            self._parse("--mode", "generic")

    def test_missing_mode_raises_system_exit(self):
        with pytest.raises(SystemExit):
            self._parse("--input", "/p")


# ── validate_args ──────────────────────────────────────────────────────────


class TestValidateArgs:

    def _args(self, mode="generic", style="modern", prompt=""):
        args = parse_args(["--input", "/p", "--mode", mode])
        args.style = style
        args.prompt = prompt
        return args

    def test_prompt_mode_without_prompt_raises(self):
        args = self._args(mode="prompt", prompt="")
        with pytest.raises(InputValidationError, match="--prompt"):
            validate_args(args)

    def test_prompt_mode_with_whitespace_prompt_raises(self):
        args = self._args(mode="prompt", prompt="   ")
        with pytest.raises(InputValidationError, match="--prompt"):
            validate_args(args)

    def test_prompt_mode_with_valid_prompt_passes(self):
        args = self._args(mode="prompt", prompt="Scandinavian bedroom")
        validate_args(args)  # should not raise

    def test_generic_mode_with_valid_style_passes(self):
        args = self._args(mode="generic", style="luxury")
        validate_args(args)  # should not raise

    def test_auto_mode_passes_without_prompt(self):
        args = self._args(mode="auto", prompt="")
        validate_args(args)  # should not raise


# ── main() ────────────────────────────────────────────────────────────────


class TestMain:
    """Test the main() function with all heavy dependencies mocked."""

    def _run_main(self, argv, mock_context=None, pipeline_raises=None):
        """Helper to invoke main() with mocked pipeline."""
        if mock_context is None:
            mock_context = MagicMock()
            mock_context.has.return_value = True
            mock_context.get.side_effect = lambda k, d=None: {
                "video_path": "/out/video.mp4",
                "session_dir": "/out/session_xyz",
            }.get(k, d)
            mock_context.timing = {}

        mock_orchestrator = MagicMock()
        if pipeline_raises:
            mock_orchestrator.execute.side_effect = pipeline_raises
        else:
            mock_orchestrator.execute.return_value = mock_context

        with patch("src.main.load_dotenv"), patch(
            "src.main.setup_logger", return_value=MagicMock()
        ), patch("src.main.build_pipeline", return_value=mock_orchestrator), patch(
            "src.main._save_intermediate"
        ), patch.dict(
            "os.environ", {"HF_TOKEN": "hf_test"}
        ):
            from src.main import main

            return main(argv)

    def test_returns_0_on_success(self):
        code = self._run_main(["--input", "/p", "--mode", "generic"])
        assert code == 0

    def test_returns_1_on_missing_prompt(self):
        # No mock_orchestrator needed — fails at validate_args
        with patch("src.main.load_dotenv"), patch(
            "src.main.setup_logger", return_value=MagicMock()
        ), patch.dict("os.environ", {"HF_TOKEN": "hf_test"}):
            from src.main import main

            code = main(["--input", "/p", "--mode", "prompt"])
        assert code == 1

    def test_returns_1_on_pipeline_error(self):
        from src.pipeline.exceptions import PipelineExecutionError

        code = self._run_main(
            ["--input", "/p", "--mode", "generic"],
            pipeline_raises=PipelineExecutionError("boom"),
        )
        assert code == 1

    def test_returns_1_on_input_validation_error(self):
        code = self._run_main(
            ["--input", "/p", "--mode", "generic"],
            pipeline_raises=InputValidationError("bad input"),
        )
        assert code == 1

    def test_all_three_modes_complete(self):
        for mode, extra in [
            ("generic", []),
            ("prompt", ["--prompt", "A nice room"]),
            ("auto", []),
        ]:
            argv = ["--input", "/p", "--mode", mode] + extra
            code = self._run_main(argv)
            assert code == 0, f"mode '{mode}' returned non-zero exit code"

    def test_pipeline_wired_with_8_steps(self):
        """Verify build_pipeline registers all 8 steps."""
        from src.config.settings import Config
        from src.main import build_pipeline

        config = Config(
            input_path="/p",
            output_dir="/out",
            style_mode="generic",
            hf_token="hf_test",
        )
        logger = MagicMock()

        with patch("src.main.HuggingFaceAPIClient"):
            orchestrator = build_pipeline(config, logger)

        assert len(orchestrator.steps) == 8
