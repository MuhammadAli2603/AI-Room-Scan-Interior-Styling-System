"""
MiDaS depth estimation model wrapper.

Wraps the Intel ISL MiDaS model loaded via torch.hub. Lazy loading is
used so the heavy model download only happens on the first inference call,
not at import time. All inference runs on CPU.

The model outputs an inverse depth map (closer objects → larger values).
We normalise the output to [0, 1] for consistency across frames.

References:
    TechStack.md Section 6.1 (MiDaS model specifications)
    SDD Section 4.2.2 (_load_model, _get_transform pseudocode)
"""

import logging
from typing import Optional

import numpy as np
import torch

from src.config.constants import MIDAS_HUB_REPO, MIDAS_MODEL_TYPE
from src.pipeline.exceptions import ModelLoadError

logger = logging.getLogger(__name__)


class MiDaSWrapper:
    """
    Lazy-loading wrapper around the MiDaS depth estimation model.

    The model and transforms are downloaded from torch.hub on the first
    call to predict(). Subsequent calls reuse the already-loaded model.

    Usage:
        wrapper = MiDaSWrapper(model_type="DPT_Large")
        depth_map = wrapper.predict(frame_rgb)   # np.ndarray (H, W), float32

    Attributes:
        model_type: MiDaS variant to load ('DPT_Large', 'DPT_Hybrid',
                    or 'MiDaS_small').
        device: Always torch.device("cpu").
        _model: Loaded PyTorch model (None until first predict() call).
        _transform: MiDaS preprocessing transform (None until loaded).
    """

    def __init__(self, model_type: str = MIDAS_MODEL_TYPE) -> None:
        """
        Initialise the wrapper (does NOT load the model yet).

        Args:
            model_type: MiDaS variant. Default is MIDAS_MODEL_TYPE ("DPT_Large").
        """
        self.model_type = model_type
        self.device = torch.device("cpu")
        self._model: Optional[torch.nn.Module] = None
        self._transform = None

    # ── Public API ─────────────────────────────────────────────────────────

    def predict(self, frame: np.ndarray) -> np.ndarray:
        """
        Run MiDaS on a single RGB frame and return a normalised depth map.

        Loads the model on the first call (lazy initialisation).

        Args:
            frame: RGB image as np.ndarray (H, W, 3), dtype uint8.

        Returns:
            Depth map as np.ndarray (H, W), dtype float32, values in [0, 1].
            Larger values = closer to camera (inverse depth convention).

        Raises:
            ModelLoadError: If the model cannot be loaded from torch.hub.
            ValueError: If the input frame has an unexpected shape.
        """
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(f"Expected RGB frame (H, W, 3), got shape {frame.shape}")

        # Lazy load on first call
        if self._model is None:
            self._load_model()

        # The MiDaS transform already adds a batch dim via unsqueeze(0) at the end
        t = self._transform(frame)
        input_tensor = (t.unsqueeze(0) if t.ndim == 3 else t).to(self.device)

        with torch.no_grad():
            prediction = self._model(input_tensor)
            prediction = torch.nn.functional.interpolate(
                prediction.unsqueeze(1),
                size=frame.shape[:2],  # (H, W)
                mode="bicubic",
                align_corners=False,
            ).squeeze()

        depth = prediction.cpu().numpy().astype(np.float32)
        return self._normalise(depth)

    def is_loaded(self) -> bool:
        """Return True if the model has been loaded into memory."""
        return self._model is not None

    # ── Private helpers ────────────────────────────────────────────────────

    def _load_model(self) -> None:
        """
        Download and initialise the MiDaS model from torch.hub.

        Sets self._model and self._transform.

        Raises:
            ModelLoadError: On any failure during model loading.
        """
        logger.info(
            "Loading MiDaS model '%s' from torch.hub ('%s')...",
            self.model_type,
            MIDAS_HUB_REPO,
        )
        try:
            self._model = torch.hub.load(
                MIDAS_HUB_REPO,
                self.model_type,
                pretrained=True,
                trust_repo=True,
            )
            self._model.to(self.device)
            self._model.eval()

            transforms = torch.hub.load(
                MIDAS_HUB_REPO,
                "transforms",
                trust_repo=True,
            )
            if self.model_type in ("DPT_Large", "DPT_Hybrid"):
                self._transform = transforms.dpt_transform
            else:
                self._transform = transforms.small_transform

            logger.info("MiDaS '%s' loaded successfully on CPU.", self.model_type)

        except Exception as exc:
            raise ModelLoadError(
                f"Failed to load MiDaS model '{self.model_type}' "
                f"from '{MIDAS_HUB_REPO}': {exc}"
            ) from exc

    @staticmethod
    def _normalise(depth: np.ndarray) -> np.ndarray:
        """
        Normalise a depth map to the range [0, 1].

        Handles edge case where min == max (flat/empty depth) by returning
        a zero array to avoid division by zero.

        Args:
            depth: Raw MiDaS output, float32, arbitrary value range.

        Returns:
            Normalised depth map, float32, values in [0, 1].
        """
        d_min = depth.min()
        d_max = depth.max()
        if d_max - d_min < 1e-6:
            return np.zeros_like(depth, dtype=np.float32)
        return ((depth - d_min) / (d_max - d_min)).astype(np.float32)
