# How to Run — AI Room Interior Styler

Step-by-step guide to setting up and running the system, including the
graphical user interface (GUI) and the command-line interface (CLI).

---

## Table of Contents

1. [Prerequisites](#1-prerequisites)
2. [First-Time Setup](#2-first-time-setup)
3. [Running the GUI (Recommended)](#3-running-the-gui-recommended)
4. [Running the CLI (Advanced)](#4-running-the-cli-advanced)
5. [Understanding Your Results](#5-understanding-your-results)
6. [Troubleshooting](#6-troubleshooting)

---

## 1. Prerequisites

Before you start, make sure the following are in place.

### 1.1 Python version

```
Python 3.10, 3.11, or 3.12   ← supported
Python 3.13+                  ← not supported (timm incompatibility)
```

Check your version:

```bash
python --version
```

### 1.2 Hardware

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| RAM       | 4 GB    | 8 GB+       |
| Disk      | 2 GB free | 4 GB free |
| Internet  | Required | Required   |
| GPU       | Not needed | Not needed (CPU only) |

### 1.3 HuggingFace API token

The system calls two HuggingFace-hosted models:

- **Stable Diffusion XL** — generates the styled room images
- **SAM (Segment Anything)** — identifies objects in your photos

You need a free HuggingFace account and a **read** token.

**How to get your token:**

1. Go to [https://huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)
2. Click **New token**
3. Name it (e.g. `room-styler`) and select **Read** access
4. Click **Generate a token**
5. Copy the token — it starts with `hf_...`

---

## 2. First-Time Setup

Do this once before running the application for the first time.

### Step 2.1 — Open a terminal in the project folder

**Windows:**

1. Open File Explorer
2. Navigate to `AI Room Scan & Interior Styling System 2`
3. Click the address bar, type `cmd`, press Enter

OR right-click inside the folder → **Open in Terminal**

### Step 2.2 — Create a virtual environment

```bash
python -m venv venv
```

### Step 2.3 — Activate the virtual environment

```bash
venv\Scripts\activate
```

You should see `(venv)` appear at the start of your terminal prompt.

> **Important:** You must activate the virtual environment every time you
> open a new terminal before running the app.

### Step 2.4 — Install dependencies

```bash
pip install -r requirements.txt
```

This installs PyTorch, OpenCV, Pillow, YOLOv8, and all other required
packages. It may take 3–10 minutes the first time.

### Step 2.5 — Set your HuggingFace token

1. Copy the `.env.example` file to `.env`:

   ```bash
   copy .env.example .env
   ```

2. Open `.env` in Notepad or any text editor:

   ```bash
   notepad .env
   ```

3. Replace `your_token_here` with your actual token:

   ```
   HF_TOKEN=hf_aBcDeFgHiJkLmNoPqRsTuVwXyZ123456
   ```

4. Save and close the file.

> **Never share your `.env` file or commit it to Git.** It is already
> listed in `.gitignore` for safety.

---

## 3. Running the GUI (Recommended)

The GUI is a 4-step wizard — no command-line knowledge needed.

### Step 3.1 — Activate the virtual environment (if not already active)

```bash
venv\Scripts\activate
```

### Step 3.2 — Launch the GUI

```bash
python gui.py
```

A window titled **"AI Room Interior Styler"** will appear in the centre
of your screen.

---

### Step 3.3 — Select your room photos

![Page 1: Image Selection](docs/gui_page1.png)
*(Screenshot: image-selection page)*

1. Click **Browse Images…**
2. A file picker dialog opens — navigate to your room photos
3. Select **1 to 6 images** (hold Ctrl to select multiple)
4. Click **Open**
5. Thumbnail previews of your selected photos appear below
6. Click **Next: Choose Style →**

**Supported formats:** JPEG (`.jpg`, `.jpeg`) and PNG (`.png`)

> **Tip:** For best results use photos taken in good lighting from a
> roughly front-facing angle. Avoid heavily cluttered or very dark rooms.

---

### Step 3.4 — Choose your styling mode

![Page 2: Style Selection](docs/gui_page2.png)
*(Screenshot: style-selection page)*

Pick one of the three modes:

#### 🎨 Pre-Defined Style

Choose from three professionally crafted interior styles:

| Style   | Description |
|---------|-------------|
| **Modern**  | Clean lines, neutral palette, contemporary furniture |
| **Minimal** | Japandi influence, warm whites, natural materials, zen calm |
| **Luxury**  | Marble flooring, gold/brass accents, velvet, crystal chandelier |

Select your preferred style using the radio buttons, then click **Generate →**

#### ✍️ Custom Prompt

Type a free-form description of your ideal room. At least 10 characters
are required.

**Example prompts:**

```
Scandinavian bedroom with natural oak furniture, white linen, warm Edison lighting

Industrial loft living room with exposed brick, leather sofa, and Edison bulbs

Bohemian bedroom with rattan furniture, macrame wall art, and earthy tones
```

Click **Generate →** when you are happy with your description.

#### 🤖 Auto Detect

No input needed — the AI analyses the brightness, depth, and detected
furniture in your photos and automatically chooses the most fitting style.
Just click **Generate →**

---

### Step 3.5 — Watch the pipeline run

![Page 3: Progress](docs/gui_page3.png)
*(Screenshot: progress page)*

The progress page shows each of the 8 pipeline steps:

| Step | What happens |
|------|-------------|
| ⬜ → 🔵 → ✅ | Input Processing — loads and resizes your images |
| | Depth Estimation — MiDaS maps near/far distances |
| | Object Detection — YOLOv8 finds furniture |
| | Segmentation — SAM isolates detected objects |
| | Scene Understanding — combines depth + objects |
| | Prompt Generation — builds the SDXL prompt |
| | Image Generation — SDXL renders styled images via API |
| | Video Generation — assembles images into an MP4 |

Total time is typically **15–30 seconds** (mostly API wait time for
image generation).

---

### Step 3.6 — View your generated images

![Page 4: Results](docs/gui_page4.png)
*(Screenshot: results page)*

The results page shows thumbnails of all generated images.

- **Click any image** to open it full-size in your default image viewer
- **Open Output Folder** opens the session folder in File Explorer so
  you can access the MP4 video and all other outputs
- **New Session** returns to Step 1 to style another room

---

## 4. Running the CLI (Advanced)

The CLI gives you full control over every parameter.

### Basic syntax

```bash
python -m src.main --input PATH --mode MODE [options]
```

### Examples

**Generic mode — modern style:**

```bash
python -m src.main \
  --input ./data/samples/bedroom \
  --mode generic \
  --style modern
```

**Generic mode — luxury style:**

```bash
python -m src.main \
  --input ./data/samples/living_room \
  --mode generic \
  --style luxury
```

**Prompt mode — custom description:**

```bash
python -m src.main \
  --input ./data/samples/bedroom \
  --mode prompt \
  --prompt "Scandinavian bedroom with natural oak furniture and warm lighting"
```

**Auto mode:**

```bash
python -m src.main \
  --input ./data/samples/living_room \
  --mode auto
```

**Save intermediate results (depth maps, detections, generated PNGs):**

```bash
python -m src.main \
  --input ./data/samples/bedroom \
  --mode generic \
  --style modern \
  --save-intermediate
```

### Full option reference

| Option | Default | Description |
|--------|---------|-------------|
| `--input PATH` | *(required)* | Directory of 3–6 images or path to video file |
| `--mode MODE` | *(required)* | `generic`, `prompt`, or `auto` |
| `--style STYLE` | `modern` | `modern`, `minimal`, or `luxury` (generic mode only) |
| `--prompt TEXT` | `""` | Custom room description (prompt mode only) |
| `--output DIR` | `./outputs` | Directory where results are saved |
| `--save-intermediate` | off | Also save PNGs, depth maps, detection JSON |
| `--guidance-scale N` | `7.5` | SDXL guidance scale (higher = follows prompt more closely) |
| `--steps N` | `50` | SDXL denoising steps (higher = better quality, slower) |
| `--log-level LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING`, or `ERROR` |

---

## 5. Understanding Your Results

Every run creates a timestamped session folder inside `outputs/`:

```
outputs/
└── session_20260223_143022/        ← your session
    ├── output_video.mp4            ← final MP4 (30 FPS, 4 seconds)
    ├── metadata.json               ← run parameters and timing
    ├── generated/                  ← generated PNG images (--save-intermediate)
    │   ├── generated_001_modern_20260223_143035.png
    │   ├── generated_002_modern_20260223_143035.png
    │   ├── generated_003_modern_20260223_143035.png
    │   └── generated_004_modern_20260223_143035.png
    └── intermediate/               ← debug artifacts (--save-intermediate)
        ├── frames/                 ← resized input frames (512×512)
        ├── depth_maps/             ← MiDaS depth maps
        ├── detections/             ← YOLO detection JSON
        └── segmentations/          ← SAM mask data
```

**Key output files:**

| File | Description |
|------|-------------|
| `output_video.mp4` | 30 FPS MP4; each image held for ~1 second |
| `generated/*.png` | Styled images at 1024×1024 pixels |
| `metadata.json` | Style, timings, and input path for reproducibility |

> The GUI saves generated images **automatically** using `--save-intermediate`
> mode. When using the CLI, add `--save-intermediate` if you want the PNGs.

---

## 6. Troubleshooting

### "HF_TOKEN is required" error

Your `.env` file is missing or the token is not set correctly.

**Fix:**
1. Open `.env` in a text editor
2. Make sure it contains `HF_TOKEN=hf_your_actual_token`
3. There should be no spaces around the `=` sign
4. Save the file and try again

---

### "No images selected" / "No module named 'src'"

You are not running the command from the project root folder.

**Fix:**

```bash
# Navigate to the project folder first
cd "C:\Users\hb\Desktop\Internship\AI Room Scan & Interior Styling System 2"

# Then launch
python gui.py
```

---

### GUI window appears but images don't generate

The pipeline ran but all API calls failed (likely rate-limited or token issue).

**Fix:**
1. Check that your HF_TOKEN is valid at [https://huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)
2. Wait 60 seconds and try again (rate limit resets)
3. Check your internet connection

---

### "Expected 3 images" or similar validation error

The pipeline internally requires at least 3 images. The GUI handles this
automatically by duplicating your selection. If you see this error in the
CLI, make sure your input directory contains 3–6 image files.

---

### MiDaS model downloads slowly on first run

The MiDaS depth model (~30 MB) downloads from torch.hub on the very first
run. This is normal — subsequent runs are instant (cached at
`~/.cache/torch/hub/`).

---

### "too many values to unpack" or timm errors

This typically means a newer timm version was accidentally installed.

**Fix:**

```bash
pip uninstall timm -y
```

The system uses `MiDaS_small` which does not require timm.

---

### Output video won't play

The video uses the `mp4v` codec. If it won't play:

- **Windows:** Try opening with VLC Media Player (free download)
- Or convert with: `ffmpeg -i output_video.mp4 -c:v libx264 output_h264.mp4`

---

### Still stuck?

Open the log file for the failed run — it contains detailed step-by-step
information:

```
outputs/pipeline_YYYYMMDD_HHMMSS.log
```

Or run with `--log-level DEBUG` for maximum detail:

```bash
python -m src.main --input ./data/samples/bedroom --mode auto --log-level DEBUG
```
