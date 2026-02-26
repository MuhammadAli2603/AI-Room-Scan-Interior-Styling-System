"""
Abstract base class for all pipeline steps.

Every pipeline step (InputProcessor, DepthEstimator, …, VideoGenerator)
must subclass PipelineStep and implement the three abstract methods.
This enforces a consistent interface so the orchestrator can drive any
step without knowing its internals.

References:
    SDD Section 4.1.2 (PipelineStep ABC design)
"""

import logging
from abc import ABC, abstractmethod
from typing import Any

from src.config.settings import Config
from src.pipeline.context import PipelineContext


class PipelineStep(ABC):
    """
    Abstract base class that every pipeline step must extend.

    Subclasses must implement:
        execute(context)       — core processing logic
        validate_input(context)— pre-flight checks on required context keys
        _get_output_key()      — the context key this step writes to

    The orchestrator calls validate_input() then execute() for each step.
    If validate_input() raises, the orchestrator aborts before executing.

    Attributes:
        name: Human-readable step name used in logs and error messages.
        config: Shared Config instance for all settings.
        logger: Logger scoped to this step's name.
        output_key: Context key this step populates (from _get_output_key()).
    """

    def __init__(
        self,
        name: str,
        config: Config,
        logger: logging.Logger,
    ) -> None:
        """
        Initialise the pipeline step.

        Args:
            name: Human-readable step name (e.g. 'Input Processing').
            config: Shared system configuration object.
            logger: Pre-configured logger instance.
        """
        self.name = name
        self.config = config
        self.logger = logger
        self.output_key: str = self._get_output_key()

    @abstractmethod
    def execute(self, context: PipelineContext) -> Any:
        """
        Execute this pipeline step's core logic.

        Reads inputs from context via context.get_required(), performs
        processing, and returns the result. The orchestrator stores the
        return value in context under self.output_key.

        Args:
            context: Pipeline context populated by all previous steps.

        Returns:
            Step output (type varies by step — see each subclass).

        Raises:
            PipelineExecutionError: On unrecoverable processing failure.
        """

    @abstractmethod
    def validate_input(self, context: PipelineContext) -> bool:
        """
        Validate that all required inputs are present in the context.

        Called by the orchestrator before execute(). Should raise
        InputValidationError (or return False) if required data is absent.

        Args:
            context: Pipeline context to inspect.

        Returns:
            True if all required inputs are present.

        Raises:
            InputValidationError: If a required context key is missing.
        """

    @abstractmethod
    def _get_output_key(self) -> str:
        """
        Return the context key this step writes its output to.

        Must be unique across all pipeline steps to prevent accidental
        overwrites. Convention: lowercase, underscored noun phrase.

        Returns:
            Context key string (e.g. 'frames', 'depth_maps').
        """

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name='{self.name}', output_key='{self.output_key}')"
