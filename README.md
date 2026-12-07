# Image-to-Audio Agent

A three-stage multimodal pipeline that transforms any input image into a realistic stereo ambient soundscape using local open-weight models.

## Pipeline Architecture

```text
Input Image (PNG / JPG / WebP)
        │
        ▼
1. services/vision   — microsoft/Florence-2-large (<MORE_DETAILED_CAPTION>)
        │  Rich visual scene description
        ▼
2. services/prompt   — microsoft/Phi-3.5-mini-instruct + PromptSanitizer
        │  Layered field-recording acoustic prompt
        ▼
3. services/audio    — stabilityai/stable-audio-open-1.0
        │  Peak-normalized 16-bit stereo WAV
        ▼
Streamlit Web UI (app.py) & CLI (cli.py)
```

Each model service is lazily loaded and automatically unloaded from GPU VRAM before the next stage runs (`UNLOAD_MODELS_BETWEEN_STAGES=true`), making the full pipeline practical on consumer GPUs (8–12 GB VRAM). On high-VRAM GPUs (24 GB+), set `UNLOAD_MODELS_BETWEEN_STAGES=false` to keep models resident for faster repeated runs.

## Project Structure

```text
image-to-audio-agent/
├── core/                  # Shared configuration, BaseModelService lifecycle, prompt loader, WAV I/O
├── services/
│   ├── vision/            # Florence-2 vision captioning service + prompts/task.j2
│   ├── prompt/            # Phi-3.5 acoustic prompt service, sanitizer + prompts/{system,user}.j2
│   └── audio/             # Stable Audio Open diffusion service + prompts/negative.j2
├── pipeline/              # Unified ImageToAudioPipeline orchestrator with stage progress callbacks
├── tests/                 # Fast unit tests (no GPU or model weights required)
├── app.py                 # Streamlit web application
├── cli.py                 # Command-line interface
├── .env.example           # Environment configuration template
├── pyproject.toml         # Package metadata, Ruff, Pyright, and Pytest settings
└── requirements.txt       # Runtime dependencies
```

## Prerequisites

- **Python**: 3.10 or newer
- **GPU**: NVIDIA CUDA-capable GPU (required for `stabilityai/stable-audio-open-1.0`)
- **Hugging Face Access**:
  1. Create a Hugging Face access token at `https://huggingface.co/settings/tokens`.
  2. Accept the gated repository license for `stabilityai/stable-audio-open-1.0` at `https://huggingface.co/stabilityai/stable-audio-open-1.0`.

## Quick Start

### 1. Create a virtual environment and install dependencies

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> Install the CUDA-enabled PyTorch wheel matching your driver from `https://pytorch.org/get-started/locally/` if `pip install -r requirements.txt` installs the CPU-only build on your platform.

### 2. Configure `.env`

Copy `.env.example` to `.env` and set your Hugging Face token:

```powershell
Copy-Item .env.example .env
```

| Variable | Default | Description |
| :--- | :--- | :--- |
| `HF_TOKEN` | *(required)* | Hugging Face token with access to gated Stable Audio Open weights |
| `HF_HOME` | `.hf-cache` | Local root directory for Hugging Face model cache |
| `HUGGINGFACE_HUB_CACHE` | `.hf-cache/hub` | Explicit Hugging Face Hub cache path |
| `VISION_MODEL` | `microsoft/Florence-2-large` | Vision captioning checkpoint |
| `VISION_TASK` | `<MORE_DETAILED_CAPTION>` | Florence-2 task token |
| `TEXT_MODEL` | `microsoft/Phi-3.5-mini-instruct` | LLM checkpoint for acoustic prompt synthesis |
| `AUDIO_MODEL` | `stabilityai/stable-audio-open-1.0` | Text-to-audio diffusion checkpoint |
| `UNLOAD_MODELS_BETWEEN_STAGES` | `true` | Unload each model from GPU VRAM between stages |

## Usage

### Streamlit Web UI

```powershell
streamlit run app.py
```

Features:
- Upload PNG, JPG, JPEG, or WebP images with live stage progress and execution timings
- Tune duration, inference steps, guidance scale, seed, and extra negative terms
- Edit the generated acoustic prompt and re-synthesize audio directly without re-running vision/LLM stages
- Play back and download normalized `.wav` files directly in the browser

### Command-Line Interface

```powershell
python cli.py --image .\sample.jpg --duration 10 --steps 150 --guidance-scale 7.0 --seed 0
```

Useful flags:
- `--negative "sirens, barking"` — append extra terms to the built-in quality and anti-music negative prompt
- `--override-negative` — replace the built-in negative prompt entirely with `--negative`
- `--output-dir outputs` — choose where generated WAV files are saved
- `--keep-loaded` — keep models resident in VRAM across stages
- `--log-level INFO` — enable detailed model loading logs

## Testing

Run the unit test suite (requires no GPU or downloaded model weights):

```powershell
python -m pytest -v
```
