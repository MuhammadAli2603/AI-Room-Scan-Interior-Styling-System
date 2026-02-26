"""
Input validation functions for the AI Room Scan & Interior Styling System.

All validation functions raise InputValidationError on failure so the
pipeline can surface clear, user-facing messages without exposing
internal stack traces.

References:
    PRD Section 3.1 (input requirements FR-1.x, FR-2.x)
    PRD Section 3.3 (styling mode requirements)
    SDD Section 8.2 (Pattern 3: Input Validation)
"""

import os
from typing import List

from src.config.constants import (
    IMAGE_EXTENSIONS,
    MAX_IMAGES,
    MAX_PROMPT_LENGTH,
    MIN_IMAGES,
    MIN_PROMPT_LENGTH,
    VALID_MODES,
    VALID_STYLES,
    VIDEO_EXTENSIONS,
)
from src.pipeline.exceptions import InputValidationError


def validate_input_path(path: str) -> str:
    """
    Ensure the input path exists and is a supported file or directory.

    Accepted inputs:
      - A single video file (.mp4, .avi, .mov, .mkv)
      - A directory containing image files (.jpg, .jpeg, .png)

    Args:
        path: User-supplied input path.

    Returns:
        The validated path (unchanged).

    Raises:
        InputValidationError: If the path is empty, does not exist,
                              or is neither a recognised video nor image dir.
    """
    if not path or not path.strip():
        raise InputValidationError("Input path must not be empty.")

    if not os.path.exists(path):
        raise InputValidationError(f"Input path does not exist: {path}")

    # Single video file
    if os.path.isfile(path):
        ext = os.path.splitext(path)[1].lower()
        if ext in VIDEO_EXTENSIONS:
            return path
        if ext in IMAGE_EXTENSIONS:
            return path
        raise InputValidationError(
            f"Unsupported file type '{ext}'. "
            f"Supported video: {VIDEO_EXTENSIONS}. "
            f"Supported image: {IMAGE_EXTENSIONS}."
        )

    # Directory of images
    if os.path.isdir(path):
        images = _find_images_in_dir(path)
        if not images:
            raise InputValidationError(
                f"No supported images found in directory: {path}. "
                f"Supported formats: {IMAGE_EXTENSIONS}"
            )
        return path

    raise InputValidationError(f"Input path is neither a file nor a directory: {path}")


def validate_input_type(path: str) -> str:
    """
    Determine whether the input path represents a video or images.

    Args:
        path: A valid path (already checked by validate_input_path).

    Returns:
        'video' if the path is a video file.
        'image' if the path is a single image or a directory of images.

    Raises:
        InputValidationError: If the type cannot be determined.
    """
    if os.path.isfile(path):
        ext = os.path.splitext(path)[1].lower()
        if ext in VIDEO_EXTENSIONS:
            return "video"
        if ext in IMAGE_EXTENSIONS:
            return "image"

    if os.path.isdir(path):
        return "image"

    raise InputValidationError(f"Cannot determine input type for: {path}")


def validate_image_count(paths: List[str]) -> None:
    """
    Ensure the number of input images is within the allowed range.

    Args:
        paths: List of image file paths.

    Raises:
        InputValidationError: If count is outside [MIN_IMAGES, MAX_IMAGES].
    """
    count = len(paths)
    if count < MIN_IMAGES:
        raise InputValidationError(
            f"At least {MIN_IMAGES} images are required; got {count}."
        )
    if count > MAX_IMAGES:
        raise InputValidationError(
            f"At most {MAX_IMAGES} images are allowed; got {count}."
        )


def validate_prompt(prompt: str) -> str:
    """
    Validate a user-provided custom prompt.

    Rules (PRD FR-9.1):
      - Must not be empty
      - Length between MIN_PROMPT_LENGTH and MAX_PROMPT_LENGTH characters

    Args:
        prompt: User-supplied text prompt.

    Returns:
        The validated prompt string (stripped of leading/trailing whitespace).

    Raises:
        InputValidationError: If the prompt fails length validation.
    """
    stripped = prompt.strip() if prompt else ""

    if not stripped:
        raise InputValidationError("Custom prompt must not be empty.")

    if len(stripped) < MIN_PROMPT_LENGTH:
        raise InputValidationError(
            f"Prompt is too short ({len(stripped)} chars). "
            f"Minimum is {MIN_PROMPT_LENGTH} characters."
        )

    if len(stripped) > MAX_PROMPT_LENGTH:
        raise InputValidationError(
            f"Prompt is too long ({len(stripped)} chars). "
            f"Maximum is {MAX_PROMPT_LENGTH} characters."
        )

    return stripped


def validate_style(style: str) -> str:
    """
    Ensure the style name is one of the supported generic styles.

    Args:
        style: User-supplied style name.

    Returns:
        The lowercased, validated style name.

    Raises:
        InputValidationError: If the style is not in VALID_STYLES.
    """
    normalised = style.lower().strip() if style else ""
    if normalised not in VALID_STYLES:
        raise InputValidationError(
            f"Unknown style '{style}'. " f"Valid styles: {VALID_STYLES}"
        )
    return normalised


def validate_mode(mode: str) -> str:
    """
    Ensure the pipeline mode is one of the supported modes.

    Args:
        mode: User-supplied mode string.

    Returns:
        The lowercased, validated mode string.

    Raises:
        InputValidationError: If the mode is not in VALID_MODES.
    """
    normalised = mode.lower().strip() if mode else ""
    if normalised not in VALID_MODES:
        raise InputValidationError(
            f"Unknown mode '{mode}'. " f"Valid modes: {VALID_MODES}"
        )
    return normalised


# ── Private helpers ────────────────────────────────────────────────────────


def _find_images_in_dir(directory: str) -> List[str]:
    """
    Return a sorted list of image file paths found in a directory.

    Args:
        directory: Path to a directory.

    Returns:
        Sorted list of absolute paths to supported image files.
    """
    images = []
    for filename in sorted(os.listdir(directory)):
        ext = os.path.splitext(filename)[1].lower()
        if ext in IMAGE_EXTENSIONS:
            images.append(os.path.join(directory, filename))
    return images
