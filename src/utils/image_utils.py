"""
Image utility functions for loading, saving, and preprocessing frames.

All pipeline steps that handle images should use these helpers rather
than calling OpenCV or Pillow directly, so that colour space conversions
and error handling are consistent throughout the system.

References:
    SDD Section 4.2.1 (_resize_frame, _load_images)
    TechStack.md Section 5 (OpenCV, NumPy, Pillow usage)
"""

import os
from typing import Tuple

import cv2
import numpy as np
from PIL import Image

from src.config.constants import IMAGE_EXTENSIONS, TARGET_RESOLUTION


def load_image(path: str) -> np.ndarray:
    """
    Load an image file and return it as an RGB numpy array.

    Args:
        path: Absolute or relative path to a JPEG or PNG file.

    Returns:
        Image as np.ndarray of shape (H, W, 3), dtype uint8, in RGB order.

    Raises:
        FileNotFoundError: If the path does not exist.
        ValueError: If the file is not a supported image format or cannot
                    be decoded by OpenCV.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Image file not found: {path}")

    ext = os.path.splitext(path)[1].lower()
    if ext not in IMAGE_EXTENSIONS:
        raise ValueError(
            f"Unsupported image format '{ext}'. "
            f"Supported formats: {IMAGE_EXTENSIONS}"
        )

    # OpenCV reads in BGR; convert to RGB for consistent internal representation
    bgr = cv2.imread(path)
    if bgr is None:
        raise ValueError(f"OpenCV could not decode image: {path}")

    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def save_image(image: np.ndarray, path: str) -> None:
    """
    Save an RGB numpy array to disk as a PNG file.

    Creates parent directories automatically.

    Args:
        image: Image as np.ndarray (H, W, 3), dtype uint8, RGB order.
        path: Destination file path (should end in .png).

    Raises:
        ValueError: If image has unexpected shape or dtype.
        OSError: If the file cannot be written.
    """
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected 3-channel image (H, W, 3), got shape {image.shape}")

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    # Convert RGB → BGR for OpenCV writer
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    success = cv2.imwrite(path, bgr)
    if not success:
        raise OSError(f"Failed to write image to: {path}")


def resize_image(
    image: np.ndarray,
    target_size: Tuple[int, int] = TARGET_RESOLUTION,
) -> np.ndarray:
    """
    Resize an image to the target (width, height) using LANCZOS interpolation.

    LANCZOS4 is preferred for downscaling; it produces the sharpest results
    at the cost of slightly more compute time.

    Args:
        image: Input image as np.ndarray (H, W, 3).
        target_size: (width, height) tuple. Defaults to TARGET_RESOLUTION.

    Returns:
        Resized image as np.ndarray (target_height, target_width, 3).
    """
    return cv2.resize(image, target_size, interpolation=cv2.INTER_LANCZOS4)


def validate_image_file(path: str) -> bool:
    """
    Return True if the path points to a valid, decodable image file.

    Does NOT raise; designed to be used in filtering/validation loops.

    Args:
        path: File path to check.

    Returns:
        True if the file exists, has a supported extension, and OpenCV
        can decode it. False otherwise.
    """
    if not os.path.isfile(path):
        return False

    ext = os.path.splitext(path)[1].lower()
    if ext not in IMAGE_EXTENSIONS:
        return False

    img = cv2.imread(path)
    return img is not None


def numpy_to_pil(image: np.ndarray) -> Image.Image:
    """
    Convert an RGB numpy array to a PIL Image.

    Args:
        image: np.ndarray (H, W, 3), dtype uint8, RGB order.

    Returns:
        PIL.Image.Image in RGB mode.
    """
    return Image.fromarray(image.astype(np.uint8), mode="RGB")


def pil_to_numpy(image: Image.Image) -> np.ndarray:
    """
    Convert a PIL Image to an RGB numpy array.

    Handles palette (P) and RGBA images by converting to RGB first.

    Args:
        image: PIL.Image.Image in any mode.

    Returns:
        np.ndarray (H, W, 3), dtype uint8, RGB order.
    """
    if image.mode != "RGB":
        image = image.convert("RGB")
    return np.array(image, dtype=np.uint8)
