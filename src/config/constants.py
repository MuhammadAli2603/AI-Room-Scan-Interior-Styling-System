"""
System-wide constants for the AI Room Scan & Interior Styling System.

All magic numbers and fixed values live here. Never hardcode these
values in pipeline steps or model wrappers — import from this module.

References:
    PRD.md Section 3 (functional requirements)
    TechStack.md Section 6 (model specifications)
    SDD Section 5.1 (data structures)
"""

# ── Image / Video Processing ───────────────────────────────────────────────
TARGET_RESOLUTION: tuple = (512, 512)
"""Target width x height for all processed frames."""

EXTRACTION_FPS: int = 1
"""Frames extracted per second from video input (PRD FR-2.4)."""

OUTPUT_FPS: int = 30
"""Output video frame rate (PRD FR-13.2)."""

MAX_IMAGE_SIZE_MB: int = 10
"""Maximum allowed size per input image in megabytes (PRD FR-1.4)."""

MAX_VIDEO_SIZE_MB: int = 100
"""Maximum allowed size for input video in megabytes (PRD FR-2.5)."""

MIN_VIDEO_DURATION_S: int = 10
"""Minimum video duration in seconds (PRD FR-2.2)."""

MAX_VIDEO_DURATION_S: int = 20
"""Maximum video duration in seconds (PRD FR-2.2)."""

MIN_IMAGES: int = 3
"""Minimum number of input images (PRD FR-1.1)."""

MAX_IMAGES: int = 6
"""Maximum number of input images (PRD FR-1.1)."""

# ── Supported File Extensions ──────────────────────────────────────────────
VIDEO_EXTENSIONS: tuple = (".mp4", ".avi", ".mov", ".mkv")
"""Supported video file extensions."""

IMAGE_EXTENSIONS: tuple = (".jpg", ".jpeg", ".png")
"""Supported image file extensions (PRD FR-1.1)."""

# ── Model: Depth Estimation (MiDaS) ───────────────────────────────────────
MIDAS_MODEL_TYPE: str = "MiDaS_small"
"""MiDaS variant to load. MiDaS_small = ResNet backbone, no timm required, Python 3.13 compatible."""

MIDAS_HUB_REPO: str = "isl-org/MiDaS"
"""torch.hub repository for MiDaS model (new official org)."""

# ── Model: Object Detection (YOLOv8) ──────────────────────────────────────
YOLO_MODEL_NAME: str = "yolov8n.pt"
"""YOLOv8 nano model — fastest on CPU, ~6MB (TechStack 6.2)."""

DETECTION_THRESHOLD: float = 0.5
"""Minimum confidence score for detections (PRD FR-5.4)."""

FURNITURE_CLASS_IDS: dict = {
    56: "chair",
    57: "couch",
    59: "bed",
    60: "dining table",
    61: "toilet",
    62: "tv",
}
"""
COCO class IDs for furniture/room objects to detect (TechStack 6.2).
Mapped to human-readable label strings.
"""

# ── Model: Segmentation (SAM via API) ─────────────────────────────────────
SAM_MODEL_ID: str = "facebook/sam-vit-base"
"""HuggingFace model ID for SAM ViT-Base (TechStack 6.3)."""

# ── Model: Image Generation (SDXL via API) ────────────────────────────────
SDXL_MODEL_ID: str = "stabilityai/stable-diffusion-xl-base-1.0"
"""
Base SDXL model used for ALL styles via prompt engineering.
Single model approach — see TechStack Section 15.5 for rationale.
"""

DEFAULT_GUIDANCE_SCALE: float = 7.5
"""How closely the model follows the prompt (PRD FR-11.5)."""

DEFAULT_NUM_INFERENCE_STEPS: int = 50
"""Denoising steps; higher = better quality, slower (PRD FR-11.6)."""

# ── API / Retry ────────────────────────────────────────────────────────────
API_RETRY_COUNT: int = 3
"""Maximum retry attempts for failed API calls (PRD API-2.1)."""

API_TIMEOUT_S: int = 60
"""HTTP timeout in seconds for API requests."""

API_RATE_LIMIT_STATUS: int = 429
"""HTTP status code for rate limit exceeded."""

# ── Styling ────────────────────────────────────────────────────────────────
VALID_STYLES: tuple = ("modern", "minimal", "luxury")
"""Allowed style names for generic mode (PRD FR-8.1)."""

VALID_MODES: tuple = ("generic", "prompt", "auto")
"""Allowed pipeline modes."""

MIN_PROMPT_LENGTH: int = 10
"""Minimum characters for a user-provided prompt."""

MAX_PROMPT_LENGTH: int = 500
"""Maximum characters for a user-provided prompt (PRD FR-9.1)."""

# ── Quality: Universal Negative Prompt ────────────────────────────────────
NEGATIVE_UNIVERSAL: str = (
    "blurry, low quality, distorted, deformed, ugly, "
    "bad architecture, unrealistic, cartoon, oversaturated, "
    "watermark, text, signature, duplicate"
)
"""
Applied to all generated images to suppress common artifacts.
Style-specific negatives are added on top of this in StyleManager.
"""

QUALITY_MODIFIERS: str = (
    "professional interior photography, 8k uhd, sharp focus, "
    "high detail, realistic lighting, architectural digest"
)
"""Appended to all positive prompts to improve output quality."""

# ── Auto-Prompt Thresholds ─────────────────────────────────────────────────
BRIGHTNESS_HIGH: float = 0.6
"""Brightness value above which a room is considered 'bright'."""

BRIGHTNESS_LOW: float = 0.3
"""Brightness value below which a room is considered 'dim'."""

DEPTH_SPACIOUS: float = 0.6
"""Average depth value above which a room is considered 'spacious'."""

DEPTH_COZY: float = 0.4
"""Average depth value below which a room is considered 'cozy'."""
