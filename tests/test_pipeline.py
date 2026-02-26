"""
Tests for pipeline core: PipelineContext, PipelineStep, PipelineOrchestrator.
"""

import logging

import pytest

from src.config.settings import Config
from src.pipeline.base_step import PipelineStep
from src.pipeline.context import PipelineContext
from src.pipeline.exceptions import PipelineExecutionError
from src.pipeline.orchestrator import PipelineOrchestrator

# ── Fixtures ───────────────────────────────────────────────────────────────


@pytest.fixture
def config():
    return Config(
        input_path="/tmp/input",
        output_dir="/tmp/output",
        style_mode="generic",
        hf_token="hf_test",
    )


@pytest.fixture
def logger():
    return logging.getLogger("test")


# ── PipelineContext tests ───────────────────────────────────────────────────


class TestPipelineContext:
    def test_update_and_get(self):
        ctx = PipelineContext()
        ctx.update("frames", [1, 2, 3])
        assert ctx.get("frames") == [1, 2, 3]

    def test_get_default_when_missing(self):
        ctx = PipelineContext()
        assert ctx.get("missing_key", default="fallback") == "fallback"

    def test_get_required_raises_on_missing_key(self):
        ctx = PipelineContext()
        with pytest.raises(KeyError, match="required_data"):
            ctx.get_required("required_data")

    def test_get_required_returns_value_when_present(self):
        ctx = PipelineContext()
        ctx.update("depth_maps", ["d1", "d2"])
        assert ctx.get_required("depth_maps") == ["d1", "d2"]

    def test_has_returns_true_for_existing_key(self):
        ctx = PipelineContext()
        ctx.update("frames", [])
        assert ctx.has("frames") is True

    def test_has_returns_false_for_missing_key(self):
        ctx = PipelineContext()
        assert ctx.has("nonexistent") is False

    def test_has_returns_true_for_none_value(self):
        ctx = PipelineContext()
        ctx.update("nullable", None)
        assert ctx.has("nullable") is True

    def test_clear_removes_all_data(self):
        ctx = PipelineContext()
        ctx.update("a", 1)
        ctx.update("b", 2)
        ctx.clear()
        assert not ctx.has("a")
        assert not ctx.has("b")

    def test_record_timing(self):
        ctx = PipelineContext()
        ctx.record_timing("Input Processing", 1.23)
        assert ctx.timing["Input Processing"] == 1.23

    def test_update_overwrites_existing(self):
        ctx = PipelineContext()
        ctx.update("key", "old_value")
        ctx.update("key", "new_value")
        assert ctx.get("key") == "new_value"

    def test_repr_shows_keys(self):
        ctx = PipelineContext()
        ctx.update("frames", [])
        assert "frames" in repr(ctx)


# ── PipelineStep tests (via concrete subclass) ─────────────────────────────


class DummyStep(PipelineStep):
    """Minimal concrete step for testing the ABC contract."""

    def _get_output_key(self) -> str:
        return "dummy_output"

    def validate_input(self, context: PipelineContext) -> bool:
        return True

    def execute(self, context: PipelineContext):
        return "dummy_result"


class FailingStep(PipelineStep):
    """Step that always raises during execute()."""

    def _get_output_key(self) -> str:
        return "fail_output"

    def validate_input(self, context: PipelineContext) -> bool:
        return True

    def execute(self, context: PipelineContext):
        raise RuntimeError("Intentional failure")


class TestPipelineStep:
    def test_output_key_set_on_init(self, config, logger):
        step = DummyStep("Test Step", config, logger)
        assert step.output_key == "dummy_output"

    def test_name_set_on_init(self, config, logger):
        step = DummyStep("Test Step", config, logger)
        assert step.name == "Test Step"

    def test_execute_returns_result(self, config, logger):
        step = DummyStep("Test Step", config, logger)
        ctx = PipelineContext()
        result = step.execute(ctx)
        assert result == "dummy_result"

    def test_repr_contains_name(self, config, logger):
        step = DummyStep("Test Step", config, logger)
        assert "Test Step" in repr(step)


# ── PipelineOrchestrator tests ─────────────────────────────────────────────


class TestPipelineOrchestrator:
    def test_register_step_adds_to_list(self, config, logger):
        orch = PipelineOrchestrator(config, logger)
        step = DummyStep("Test", config, logger)
        orch.register_step(step)
        assert len(orch.steps) == 1

    def test_get_progress_zero_before_execution(self, config, logger):
        orch = PipelineOrchestrator(config, logger)
        orch.register_step(DummyStep("Test", config, logger))
        assert orch.get_progress() == 0.0

    def test_get_progress_zero_with_no_steps(self, config, logger):
        orch = PipelineOrchestrator(config, logger)
        assert orch.get_progress() == 0.0

    def test_execute_stores_output_in_context(self, config, logger, tmp_path):
        config.output_dir = str(tmp_path)
        orch = PipelineOrchestrator(config, logger)
        orch.register_step(DummyStep("Test", config, logger))
        ctx = orch.execute("/tmp/input.mp4", "generic", "modern")
        assert ctx.get("dummy_output") == "dummy_result"

    def test_execute_seeds_context_with_input_path(self, config, logger, tmp_path):
        config.output_dir = str(tmp_path)
        orch = PipelineOrchestrator(config, logger)
        ctx = orch.execute("/tmp/test.mp4", "generic", "modern")
        assert ctx.get("input_path") == "/tmp/test.mp4"

    def test_execute_seeds_style_mode(self, config, logger, tmp_path):
        config.output_dir = str(tmp_path)
        orch = PipelineOrchestrator(config, logger)
        ctx = orch.execute("/tmp/test.mp4", "prompt", custom_prompt="cozy room")
        assert ctx.get("style_mode") == "prompt"
        assert ctx.get("custom_prompt") == "cozy room"

    def test_execute_raises_pipeline_error_on_step_failure(
        self, config, logger, tmp_path
    ):
        config.output_dir = str(tmp_path)
        orch = PipelineOrchestrator(config, logger)
        orch.register_step(FailingStep("Failing Step", config, logger))
        with pytest.raises(PipelineExecutionError, match="Failing Step"):
            orch.execute("/tmp/test.mp4", "generic")

    def test_execute_records_timing_for_completed_steps(self, config, logger, tmp_path):
        config.output_dir = str(tmp_path)
        orch = PipelineOrchestrator(config, logger)
        orch.register_step(DummyStep("Step One", config, logger))
        ctx = orch.execute("/tmp/test.mp4", "generic")
        assert "Step One" in ctx.timing

    def test_execute_creates_session_directory(self, config, logger, tmp_path):
        config.output_dir = str(tmp_path)
        orch = PipelineOrchestrator(config, logger)
        ctx = orch.execute("/tmp/test.mp4", "auto")
        session_dir = ctx.get("session_dir")
        assert session_dir is not None
        assert "session_" in session_dir

    def test_multiple_steps_execute_in_order(self, config, logger, tmp_path):
        """Steps must run in registration order."""
        config.output_dir = str(tmp_path)
        execution_order = []

        class OrderStep(PipelineStep):
            def __init__(self, label, *args, **kwargs):
                self.label = label
                super().__init__(f"Order {label}", *args, **kwargs)

            def _get_output_key(self):
                return f"out_{self.label}"

            def validate_input(self, ctx):
                return True

            def execute(self, ctx):
                execution_order.append(self.label)
                return self.label

        orch = PipelineOrchestrator(config, logger)
        orch.register_step(OrderStep("A", config, logger))
        orch.register_step(OrderStep("B", config, logger))
        orch.register_step(OrderStep("C", config, logger))
        orch.execute("/tmp/test.mp4", "generic")
        assert execution_order == ["A", "B", "C"]
