"""
Video utility functions for validation and frame extraction.

Used by Step 1 (InputProcessor) when processing video input.
All frames are returned in RGB order (not OpenCV's default BGR).

References:
    SDD Section 4.2.1 (_extract_video_frames)
    PRD FR-2.1 to FR-2.5 (video input requirements)
    TechStack.md Section 5.1 (OpenCV video I/O)
"""

import os
from typing import Dict, List

import cv2
import numpy as np

from src.config.constants import EXTRACTION_FPS, MAX_VIDEO_SIZE_MB, VIDEO_EXTENSIONS


def validate_video(path: str) -> bool:
    """
    Return True if the path points to a valid, readable video file.

    Checks:
      - File exists and has a supported extension
      - File size is within MAX_VIDEO_SIZE_MB
      - OpenCV can open it and read at least one frame

    Does NOT raise; designed for use in pre-flight validation loops.

    Args:
        path: File path to check.

    Returns:
        True if all checks pass, False otherwise.
    """
    if not os.path.isfile(path):
        return False

    ext = os.path.splitext(path)[1].lower()
    if ext not in VIDEO_EXTENSIONS:
        return False

    size_mb = os.path.getsize(path) / (1024 * 1024)
    if size_mb > MAX_VIDEO_SIZE_MB:
        return False

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        cap.release()
        return False

    ret, _ = cap.read()
    cap.release()
    return ret


def get_video_info(path: str) -> Dict:
    """
    Return metadata about a video file.

    Args:
        path: Path to a video file that can be opened by OpenCV.

    Returns:
        Dict with keys:
            fps (float): Frame rate.
            duration_s (float): Duration in seconds.
            frame_count (int): Total frame count.
            width (int): Frame width in pixels.
            height (int): Frame height in pixels.
            size_mb (float): File size in megabytes.

    Raises:
        ValueError: If OpenCV cannot open the file.
    """
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video file: {path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    duration_s = frame_count / fps if fps > 0 else 0.0
    size_mb = os.path.getsize(path) / (1024 * 1024)

    return {
        "fps": fps,
        "duration_s": duration_s,
        "frame_count": frame_count,
        "width": width,
        "height": height,
        "size_mb": size_mb,
    }


def extract_frames(
    path: str,
    target_fps: int = EXTRACTION_FPS,
) -> List[np.ndarray]:
    """
    Extract frames from a video at the specified rate.

    Reads every Nth frame where N = round(video_fps / target_fps), so
    that one frame is captured per second when target_fps=1 (per PRD FR-2.4).

    Args:
        path: Path to a valid video file.
        target_fps: How many frames to extract per second of video.
                    Default is EXTRACTION_FPS (1 FPS).

    Returns:
        List of frames as np.ndarray (H, W, 3) in RGB order.

    Raises:
        ValueError: If the video cannot be opened or yields no frames.
        FileNotFoundError: If the path does not exist.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Video file not found: {path}")

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video file: {path}")

    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    # How many source frames to skip between extractions
    frame_interval = max(1, round(video_fps / target_fps))

    frames: List[np.ndarray] = []
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % frame_interval == 0:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(rgb_frame)

        frame_idx += 1

    cap.release()

    if not frames:
        raise ValueError(f"No frames could be extracted from: {path}")

    return frames
