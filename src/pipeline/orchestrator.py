"""
Pipeline orchestrator — coordinates sequential execution of all steps.

The orchestrator owns the PipelineContext and drives each registered
step in order: validate → execute → store result → (optionally) save
intermediate output. Timing is recorded per step and surfaced at the end.

References:
    SDD Section 4.1.1 (PipelineOrchestrator design and execute() pseudocode)
"""

import logging
import os
import time
from datetime import datetime
from typing import List

from src.config.settings import Config
from src.pipeline.base_step import PipelineStep
from src.pipeline.context import PipelineContext
from src.pipeline.exceptions import PipelineExecutionError


class PipelineOrchestrator:
    """
    Drives the complete 8-step AI room styling pipeline.

    Steps are registered in order via register_step(). Calling execute()
    runs them sequentially, passing the shared PipelineContext through each
    step. Timing and progress are tracked throughout.

    Attributes:
        config: System configuration.
        logger: Pipeline-level logger.
        steps: Ordered list of registered PipelineStep instances.
        context: Shared data context for inter-step communication.

    Example:
        orchestrator = PipelineOrchestrator(config, logger)
        orchestrator.register_step(InputProcessor(config, logger))
        orchestrator.register_step(DepthEstimator(config, logger))
        # … register remaining steps …
        result_context = orchestrator.execute(input_path, style_mode, style)
    """

    def __init__(self, config: Config, logger: logging.Logger) -> None:
        """
        Initialise the orchestrator.

        Args:
            config: Shared system configuration.
            logger: Pre-configured pipeline logger.
        """
        self.config = config
        self.logger = logger
        self.steps: List[PipelineStep] = []
        self.context: PipelineContext = PipelineContext()

    # ── Step registration ──────────────────────────────────────────────────

    def register_step(self, step: PipelineStep) -> None:
        """
        Append a step to the execution queue.

        Steps execute in the order they are registered.

        Args:
            step: A fully initialised PipelineStep subclass instance.
        """
        self.steps.append(step)
        self.logger.debug("Registered step [%d]: %s", len(self.steps), step.name)

    # ── Execution ─────────────────────────────────────────────────────────

    def execute(
        self,
        input_path: str,
        style_mode: str,
        style: str = "modern",
        custom_prompt: str = "",
    ) -> PipelineContext:
        """
        Execute all registered steps sequentially.

        Seeds the context with initial values, then iterates through each
        step: validating inputs, executing, storing outputs, and recording
        timing. Saves intermediate results when config.save_intermediate
        is True.

        Args:
            input_path: Path to the input video or image directory.
            style_mode: Pipeline mode ('generic', 'prompt', 'auto').
            style: Style name for generic mode (default: 'modern').
            custom_prompt: User prompt text for prompt mode.

        Returns:
            The populated PipelineContext after all steps complete.

        Raises:
            PipelineExecutionError: If any step fails during execution.
        """
        pipeline_start = time.time()

        # ── Seed context with initial values ──────────────────────────────
        self.context.update("input_path", input_path)
        self.context.update("style_mode", style_mode)
        self.context.update("style", style)
        self.context.update("custom_prompt", custom_prompt)
        self.context.metadata["input_path"] = input_path
        self.context.metadata["style_mode"] = style_mode
        self.context.metadata["started_at"] = datetime.now().isoformat()

        # ── Create session output directory ───────────────────────────────
        session_dir = self._create_session_dir()
        self.config.session_dir = session_dir
        self.context.update("session_dir", session_dir)

        self.logger.info("Pipeline starting — %d steps registered", len(self.steps))
        self.logger.info("Session directory: %s", session_dir)
        self.logger.info("Mode: %s | Style: %s", style_mode, style)

        # ── Execute each step ──────────────────────────────────────────────
        for i, step in enumerate(self.steps, start=1):
            step_label = f"Step {i}/{len(self.steps)}: {step.name}"
            self.logger.info("=" * 60)
            self.logger.info("  STARTING %s", step_label)
            self.logger.info("=" * 60)

            step_start = time.time()

            try:
                # Validate inputs before executing
                step.validate_input(self.context)

                # Execute step
                step_output = step.execute(self.context)

                # Store output in context
                self.context.update(step.output_key, step_output)

            except Exception as exc:
                self.logger.error("%s FAILED: %s", step_label, str(exc), exc_info=True)
                raise PipelineExecutionError(
                    f"Pipeline failed at {step_label}: {exc}"
                ) from exc

            step_duration = time.time() - step_start
            self.context.record_timing(step.name, step_duration)
            self.logger.info("  COMPLETED %s in %.2fs", step_label, step_duration)
            self.logger.info("-" * 60)

        # ── Summary ───────────────────────────────────────────────────────
        total_duration = time.time() - pipeline_start
        self._log_summary(total_duration)

        return self.context

    # ── Progress ──────────────────────────────────────────────────────────

    def get_progress(self) -> float:
        """
        Return pipeline progress as a fraction between 0.0 and 1.0.

        Computed from steps that have recorded timing vs. total steps.

        Returns:
            Float in [0.0, 1.0]. Returns 0.0 if no steps registered.
        """
        if not self.steps:
            return 0.0
        completed = len(self.context.timing)
        return min(completed / len(self.steps), 1.0)

    # ── Private helpers ───────────────────────────────────────────────────

    def _create_session_dir(self) -> str:
        """
        Create a timestamped session directory under config.output_dir.

        Returns:
            Absolute path to the created session directory.
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        session_dir = os.path.join(self.config.output_dir, f"session_{timestamp}")
        os.makedirs(os.path.join(session_dir, "intermediate", "frames"), exist_ok=True)
        os.makedirs(
            os.path.join(session_dir, "intermediate", "depth_maps"), exist_ok=True
        )
        os.makedirs(
            os.path.join(session_dir, "intermediate", "detections"), exist_ok=True
        )
        os.makedirs(
            os.path.join(session_dir, "intermediate", "segmentations"), exist_ok=True
        )
        os.makedirs(os.path.join(session_dir, "generated"), exist_ok=True)
        return session_dir

    def _log_summary(self, total_duration: float) -> None:
        """
        Log a formatted summary of all step timings.

        Args:
            total_duration: Total elapsed wall-clock time in seconds.
        """
        self.logger.info("=" * 60)
        self.logger.info("  PIPELINE COMPLETE")
        self.logger.info(
            "  Total time: %.2fs (%.1f min)", total_duration, total_duration / 60
        )
        self.logger.info("  Step breakdown:")
        for step_name, duration in self.context.timing.items():
            pct = (duration / total_duration * 100) if total_duration > 0 else 0
            self.logger.info("    %-30s %.2fs (%4.1f%%)", step_name, duration, pct)
        self.logger.info("=" * 60)
