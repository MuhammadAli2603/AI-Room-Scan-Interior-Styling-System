"""
Output manager — saves intermediate and final results to the session directory.

Called by the orchestrator (when config.save_intermediate is True) after
each relevant pipeline step to persist data for inspection or debugging.

Output layout (matches SDD Section 5.3):

    outputs/
    └── session_<TIMESTAMP>/
        ├── intermediate/
        │   ├── frames/          frame_001.png …
        │   ├── depth_maps/      depth_001.png …
        │   ├── detections/      detections.json
        │   └── segmentations/   (reserved)
        ├── generated/           generated_001_<style>_<ts>.png …
        ├── output_video.mp4
        └── metadata.json

References:
    SDD Section 5.3 (output directory structure)
    PRD FR-12.x (output requirements)
"""

import json
import logging
import os
from datetime import datetime
from typing import Any, Dict, List

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class OutputManager:
    """
    Persists pipeline artifacts to the structured session directory.

    All methods are safe to call even if the relevant directory does not yet
    exist — they create it on demand.
    """

    def __init__(self, session_dir: str) -> None:
        """
        Initialise the manager for a given session directory.

        Args:
            session_dir: Root directory for this pipeline session.
        """
        self.session_dir = session_dir

    # ── Intermediate results ──────────────────────────────────────────────

    def save_frames(self, frames: List[np.ndarray]) -> None:
        """
        Save raw input frames to ``intermediate/frames/``.

        Args:
            frames: List of RGB np.ndarray frames from Step 1.
        """
        out_dir = self._ensure_dir("intermediate", "frames")
        for i, frame in enumerate(frames, start=1):
            path = os.path.join(out_dir, f"frame_{i:03d}.png")
            bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            cv2.imwrite(path, bgr)
        logger.debug("Saved %d frame(s) to %s", len(frames), out_dir)

    def save_depth_maps(self, depth_maps: List[np.ndarray]) -> None:
        """
        Save normalised depth maps to ``intermediate/depth_maps/``.

        Each float32 map in [0, 1] is scaled to uint8 [0, 255] for PNG storage.

        Args:
            depth_maps: List of float32 np.ndarray depth maps from Step 2.
        """
        out_dir = self._ensure_dir("intermediate", "depth_maps")
        for i, dmap in enumerate(depth_maps, start=1):
            path = os.path.join(out_dir, f"depth_{i:03d}.png")
            uint8_map = (dmap * 255).clip(0, 255).astype(np.uint8)
            cv2.imwrite(path, uint8_map)
        logger.debug("Saved %d depth map(s) to %s", len(depth_maps), out_dir)

    def save_detection_json(self, detections: List[Any]) -> None:
        """
        Serialise detection results to ``intermediate/detections/detections.json``.

        Args:
            detections: List of DetectionResult dataclass instances from Step 3.
        """
        out_dir = self._ensure_dir("intermediate", "detections")
        path = os.path.join(out_dir, "detections.json")

        serialisable = []
        for det in detections:
            serialisable.append(
                {
                    "frame_index": int(getattr(det, "frame_index", 0)),
                    "labels": list(getattr(det, "labels", [])),
                    "scores": [float(s) for s in getattr(det, "scores", [])],
                    "boxes": [
                        b.tolist() if hasattr(b, "tolist") else list(b)
                        for b in getattr(det, "boxes", [])
                    ],
                }
            )

        with open(path, "w", encoding="utf-8") as fh:
            json.dump(serialisable, fh, indent=2)
        logger.debug("Saved detection JSON to %s", path)

    def save_generated_images(
        self,
        images: List[np.ndarray],
        style: str = "unknown",
    ) -> List[str]:
        """
        Save final generated images to ``generated/``.

        Filenames include a zero-padded index, style name, and timestamp
        to satisfy PRD FR-12.3 (descriptive, unique filenames).

        Args:
            images: List of RGB np.ndarray images from Step 7.
            style:  Style name used for generation (e.g. "modern").

        Returns:
            List of absolute file paths written.
        """
        out_dir = self._ensure_dir("generated")
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        paths: List[str] = []

        for i, img in enumerate(images, start=1):
            filename = f"generated_{i:03d}_{style}_{timestamp}.png"
            path = os.path.join(out_dir, filename)
            bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            cv2.imwrite(path, bgr)
            paths.append(path)

        logger.debug("Saved %d generated image(s) to %s", len(images), out_dir)
        return paths

    def save_metadata(self, metadata: Dict[str, Any]) -> None:
        """
        Write pipeline metadata to ``metadata.json`` in the session root.

        Args:
            metadata: Arbitrary dict (timings, config snapshot, paths, etc.).
        """
        path = os.path.join(self.session_dir, "metadata.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(metadata, fh, indent=2, default=str)
        logger.debug("Saved metadata to %s", path)

    # ── Private helpers ───────────────────────────────────────────────────

    def _ensure_dir(self, *parts: str) -> str:
        """
        Create and return a sub-directory under the session root.

        Args:
            *parts: Path components relative to session_dir.

        Returns:
            Absolute path to the (created) directory.
        """
        path = os.path.join(self.session_dir, *parts)
        os.makedirs(path, exist_ok=True)
        return path
