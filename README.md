# AI Room Scan & Interior Styling System

An automated interior design pipeline that transforms room images or videos into professionally redesigned visualizations using depth estimation, object detection, segmentation, and generative AI — all running on CPU with no GPU required.

---

## Architecture Overview

```
Input (images / video)
        │
        ▼
Step 1 ── Input Processing     (OpenCV frame extraction, resize to 512×512)
Step 2 ── Depth Estimation     (MiDaS DPT_Large via torch.hub)
Step 3 ── Object Detection     (YOLOv8 nano — furniture classes)
Step 4 ── Segmentation         (SAM facebook/sam-vit-base via HF API)
Step 5 ── Scene Understanding  (mask + depth alignment)
Step 6 ── Prompt Generation    (generic / prompt / auto mode)
Step 7 ── Image Generation     (SDXL base via HF Inference API)
Step 8 ── Video Generation     (OpenCV MP4 assembly at 30 FPS)
        │
        ▼
outputs/session_<timestamp>/
    ├── output_video.mp4
    ├── generated/          ← styled PNG images (one per frame)
    └── intermediate/       ← frames, depth maps, detections (optional)
```

---

## System Requirements

| Component | Requirement |
|-----------|-------------|
| OS        | Windows 10/11, macOS 12+, Ubuntu 20.04+ |
| Python    | 3.10 – 3.13 |
| RAM       | 8 GB minimum (16 GB recommended) |
| Disk      | ~2 GB free (models cache) |
| GPU       | Not required — CPU-only |
| Internet  | Required for HuggingFace API calls |

---

## Installation

### 1. Clone the repository

```bash
git clone <repo-url>
cd "AI Room Scan & Interior Styling System 2"
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> **Note:** PyTorch (~700 MB) and MiDaS (~340 MB) are downloaded on first run. YOLOv8 nano (~6 MB) auto-downloads on first use.

### 4. Configure environment variables

```bash
cp .env.example .env
```

Edit `.env` and set your HuggingFace token:

```
HF_TOKEN=hf_your_token_here
```

Get a free token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens). The Inference API free tier is sufficient for testing.

---

## Usage

All commands are run from the project root with the virtual environment activated.

### Mode 1 — Generic Style

Apply a pre-defined interior design style to your room.

```bash
# Modern style (default)
python -m src.main --input ./data/samples --mode generic --style modern

# Minimal (Japandi / zen aesthetic)
python -m src.main --input ./data/samples --mode generic --style minimal

# Luxury (marble, gold, velvet)
python -m src.main --input ./data/samples --mode generic --style luxury
```

Available styles: `modern`, `minimal`, `luxury`

### Mode 2 — Prompt Mode

Describe your desired interior in natural language.

```bash
python -m src.main \
  --input ./data/samples \
  --mode prompt \
  --prompt "Scandinavian living room with natural wood accents, warm lighting, and linen sofas"
```

> The prompt must be 50–500 characters.

### Mode 3 — Auto Mode

The system analyses each frame (brightness, depth, detected objects) and generates a tailored prompt automatically.

```bash
python -m src.main --input ./data/samples/room.mp4 --mode auto
```

### Video input

```bash
python -m src.main --input ./data/samples/walkthrough.mp4 --mode generic --style modern
```

Frames are extracted at 1 FPS (e.g. a 15-second video → 15 styled frames).

### Full option reference

```
python -m src.main --help

options:
  --input PATH           Path to video file or image directory (required)
  --mode MODE            Pipeline mode: generic | prompt | auto (required)
  --style STYLE          Style for generic mode: modern | minimal | luxury (default: modern)
  --prompt TEXT          Custom prompt text (required for --mode prompt)
  --output DIR           Output directory (default: ./outputs)
  --guidance-scale N     Stable Diffusion guidance scale (default: 7.5)
  --steps N              Inference denoising steps (default: 50)
  --save-intermediate    Save frames, depth maps, and detections to disk
  --log-level LEVEL      Logging verbosity: DEBUG | INFO | WARNING (default: INFO)
```

---

## Output Structure

Each pipeline run creates a timestamped session directory:

```
outputs/
└── session_20260222_143000/
    ├── output_video.mp4          ← final styled video at 30 FPS
    ├── generated/
    │   ├── frame_001_modern.png  ← styled image per frame
    │   └── frame_002_modern.png
    └── intermediate/             ← only when --save-intermediate is set
        ├── frames/               ← extracted input frames
        ├── depth_maps/           ← MiDaS depth visualizations
        ├── detections/           ← YOLO detection JSON
        └── segmentations/        ← SAM mask outputs
```

---

## Troubleshooting

### `HF_TOKEN is required` error
- Ensure `.env` exists and contains `HF_TOKEN=hf_...`
- Run `cp .env.example .env` then edit the file

### `401 Unauthorized` from HuggingFace API
- Your token may be invalid or expired — generate a new one at huggingface.co/settings/tokens
- Ensure the token has **read** permissions

### `429 Too Many Requests` (rate limit)
- The system automatically retries with exponential backoff (up to 3 attempts)
- If it persists, wait a few minutes and retry — the HF free tier has rate limits

### MiDaS download hangs or fails
- MiDaS (~340 MB) downloads via `torch.hub` on first use
- Ensure a stable internet connection; the download is cached in `~/.cache/torch/hub/`

### YOLO model not found
- `yolov8n.pt` is included in the project root and loaded automatically
- If missing, it will auto-download (~6 MB) on first use

### Output video won't play
- Ensure a media player supporting H.264/MP4 codec is installed (VLC recommended)
- On Windows, Windows Media Player may require codec packs

### `cv2.VideoWriter failed to open`
- Check that the output directory exists and is writable
- Verify OpenCV installation: `python -c "import cv2; print(cv2.__version__)"`

---

## Running Tests

```bash
# Run all tests
python -m pytest tests/ -v

# With coverage report
python -m pytest tests/ --cov=src --cov-report=term-missing

# Run a specific test module
python -m pytest tests/test_integration.py -v
```

Coverage target: ≥ 70% (current: ~89%)

---

## Project Structure

```
.
├── src/
│   ├── config/
│   │   ├── constants.py       ← all magic numbers and model IDs
│   │   └── settings.py        ← Config dataclass, env loading
│   ├── models/
│   │   ├── api_client.py      ← HuggingFace InferenceClient wrapper
│   │   ├── depth_model.py     ← MiDaS wrapper (lazy loading)
│   │   └── detection_model.py ← YOLOv8 wrapper + DetectionResult
│   ├── pipeline/
│   │   ├── base_step.py       ← PipelineStep ABC
│   │   ├── context.py         ← PipelineContext (shared data store)
│   │   ├── exceptions.py      ← custom exception hierarchy
│   │   └── orchestrator.py    ← PipelineOrchestrator
│   ├── steps/
│   │   ├── step1_input_processing.py
│   │   ├── step2_depth_estimation.py
│   │   ├── step3_object_detection.py
│   │   ├── step4_segmentation.py
│   │   ├── step5_scene_understanding.py
│   │   ├── step6_prompt_generation.py
│   │   ├── step7_image_generation.py
│   │   └── step8_video_generation.py
│   ├── styles/
│   │   ├── prompts.py         ← STYLE_PROMPTS dict
│   │   └── style_manager.py   ← StyleManager class
│   ├── utils/
│   │   ├── image_utils.py     ← load/save/resize/convert
│   │   ├── logger.py          ← setup_logger()
│   │   ├── output_manager.py  ← session directory and file saving
│   │   ├── validators.py      ← input validation functions
│   │   └── video_utils.py     ← video validation and frame extraction
│   └── main.py                ← CLI entry point
├── tests/                     ← pytest test suite (392 tests)
├── data/
│   ├── samples/               ← place input images/videos here
│   ├── models/                ← local model files (auto-populated)
│   └── cache/                 ← intermediate cache
├── outputs/                   ← pipeline output sessions
├── .env.example               ← copy to .env and add HF_TOKEN
├── .flake8                    ← linter configuration
├── requirements.txt
└── yolov8n.pt                 ← YOLOv8 nano weights
```

---

## Key Design Decisions

| Decision | Choice | Reason |
|----------|--------|--------|
| Image generation | SDXL base via HF API | Local CPU: ~5–10 min/image; API: ~20–30s |
| Depth estimation | MiDaS DPT_Large (local) | Best quality at ~2–3s/frame on CPU |
| Object detection | YOLOv8 nano (local) | Fastest CPU inference ~1–2s/frame |
| Segmentation | SAM via HF API | Local CPU too slow (~10+ min/frame) |
| Style approach | Single SDXL + prompt engineering | Simpler than multiple fine-tuned models |
| Retry strategy | Exponential backoff, max 3 attempts | Handles transient API errors gracefully |
