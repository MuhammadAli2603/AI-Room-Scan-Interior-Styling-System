"""
Custom exception hierarchy for the AI Room Scan & Interior Styling System.

All pipeline errors descend from PipelineError so callers can catch
the base class when they want to handle any pipeline failure uniformly,
or catch a specific subclass for targeted error recovery.

References:
    SDD Section 8.1 (error hierarchy)
"""


class PipelineError(Exception):
    """
    Base exception for all pipeline errors.

    Catch this class to handle any error originating inside the pipeline.
    """


class InputValidationError(PipelineError):
    """
    Raised when input data fails validation checks.

    Examples:
        - File path does not exist
        - Unsupported file format
        - Video too short or too long
        - Fewer than MIN_IMAGES or more than MAX_IMAGES provided
        - Custom prompt too short or too long
    """


class ModelLoadError(PipelineError):
    """
    Raised when a local model (MiDaS, YOLO) fails to load.

    Examples:
        - torch.hub.load() fails due to network error
        - Corrupt model file
        - Incompatible model weights
    """


class APIError(PipelineError):
    """
    Raised when a HuggingFace API call fails after all retries.

    Examples:
        - 429 Rate limit exceeded (after max retries)
        - 503 Service unavailable
        - Network timeout
        - Unexpected response format
    """


class PipelineExecutionError(PipelineError):
    """
    Raised when a pipeline step fails during execution.

    Wraps the original exception as __cause__ to preserve the full
    traceback. Step index and step name are included in the message.

    Example:
        raise PipelineExecutionError(
            "Pipeline failed at step 2 (Depth Estimation)"
        ) from original_exception
    """


class OutputGenerationError(PipelineError):
    """
    Raised when final output cannot be produced.

    Examples:
        - Video writer fails to open output file
        - Disk space exhausted during image saving
        - All frames failed to generate (no fallback available)
    """
