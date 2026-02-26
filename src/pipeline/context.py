"""
Pipeline context — shared data store for inter-step communication.

Each pipeline step reads its inputs from the context and writes its
outputs back into it. This decouples steps from each other; no step
holds a direct reference to another.

References:
    SDD Section 4.1.3 (PipelineContext design)
"""

from typing import Any, Dict


class PipelineContext:
    """
    Shared data container that flows through the entire pipeline.

    Steps store their outputs here via update() and retrieve inputs
    from previous steps via get() or get_required(). The context also
    tracks per-step timing and arbitrary metadata.

    Example:
        context = PipelineContext()
        context.update("frames", [frame1, frame2])
        frames = context.get_required("frames")  # List of np.ndarray

    Attributes:
        metadata: Free-form dict for pipeline-level info (input type, etc.).
        timing: Maps step name → elapsed seconds for performance tracking.
    """

    def __init__(self) -> None:
        self._data: Dict[str, Any] = {}
        self.metadata: Dict[str, Any] = {}
        self.timing: Dict[str, float] = {}

    # ── Data access ───────────────────────────────────────────────────────

    def update(self, key: str, value: Any) -> None:
        """
        Store a value in the context under the given key.

        Overwrites any existing value silently (pipeline steps always
        own their output key exclusively).

        Args:
            key: Context key (e.g. 'frames', 'depth_maps').
            value: Any Python object to store.
        """
        self._data[key] = value

    def get(self, key: str, default: Any = None) -> Any:
        """
        Retrieve a value from the context, returning default if absent.

        Args:
            key: Context key to look up.
            default: Value returned when key is not present.

        Returns:
            Stored value or default.
        """
        return self._data.get(key, default)

    def get_required(self, key: str) -> Any:
        """
        Retrieve a value, raising KeyError if the key is missing.

        Use this inside pipeline steps when the key MUST be present
        (i.e. a previous step is responsible for populating it).

        Args:
            key: Context key to look up.

        Returns:
            Stored value.

        Raises:
            KeyError: If the key is not found in the context.
        """
        if key not in self._data:
            raise KeyError(
                f"Required context key '{key}' not found. "
                f"Available keys: {list(self._data.keys())}"
            )
        return self._data[key]

    def has(self, key: str) -> bool:
        """
        Check whether a key exists in the context.

        Args:
            key: Context key to check.

        Returns:
            True if the key is present (even if the value is None).
        """
        return key in self._data

    def keys(self):
        """Return all keys currently stored in the context."""
        return self._data.keys()

    def clear(self) -> None:
        """Remove all data from the context (does not affect metadata/timing)."""
        self._data.clear()

    # ── Timing helpers ────────────────────────────────────────────────────

    def record_timing(self, step_name: str, duration: float) -> None:
        """
        Record elapsed time for a completed step.

        Args:
            step_name: Name of the pipeline step.
            duration: Elapsed time in seconds.
        """
        self.timing[step_name] = duration

    # ── Representation ────────────────────────────────────────────────────

    def __repr__(self) -> str:
        keys = list(self._data.keys())
        return f"PipelineContext(keys={keys}, timing={self.timing})"
