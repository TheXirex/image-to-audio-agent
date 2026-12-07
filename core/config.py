"""Environment-driven configuration for the image-to-audio pipeline."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_VISION_MODEL = "microsoft/Florence-2-large"
DEFAULT_TEXT_MODEL = "microsoft/Phi-3.5-mini-instruct"
DEFAULT_AUDIO_MODEL = "stabilityai/stable-audio-open-1.0"


@dataclass(frozen=True)
class GenerationConfig:
    """Default audio synthesis parameters shared across pipeline, CLI, and UI."""

    duration_s: float = 10.0
    num_inference_steps: int = 150
    guidance_scale: float = 7.0
    seed: int = 0
    num_waveforms: int = 1
    negative_prompt: str | None = None


@dataclass(frozen=True)
class Settings:
    """Runtime settings resolved from environment variables and defaults."""

    project_root: Path
    outputs_dir: Path
    hf_cache_dir: Path
    hf_hub_cache_dir: Path
    hf_token: str | None
    vision_model: str = DEFAULT_VISION_MODEL
    vision_task: str | None = None
    text_model: str = DEFAULT_TEXT_MODEL
    audio_model: str = DEFAULT_AUDIO_MODEL
    unload_models_between_stages: bool = True
    defaults: GenerationConfig = field(default_factory=GenerationConfig)


def _load_dotenv_file(env_path: Path) -> None:
    """Load key-value pairs from a `.env` file without overriding existing env vars."""
    if not env_path.is_file():
        return

    try:
        from dotenv import load_dotenv

        load_dotenv(env_path, override=False)
        return
    except ImportError:
        pass

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def _parse_bool(raw: str | None, default: bool) -> bool:
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _resolve_path(raw: str | None, default: Path, base_dir: Path) -> Path:
    if not raw or not raw.strip():
        return default
    candidate = Path(raw.strip())
    return candidate if candidate.is_absolute() else (base_dir / candidate)


def load_settings(project_root: Path | None = None) -> Settings:
    """Load and normalize application settings from `.env` and environment variables."""
    root = (project_root or Path(__file__).resolve().parent.parent).resolve()
    _load_dotenv_file(root / ".env")

    hf_cache_dir = _resolve_path(os.getenv("HF_HOME"), root / ".hf-cache", root)
    hf_hub_cache_dir = _resolve_path(
        os.getenv("HUGGINGFACE_HUB_CACHE"),
        hf_cache_dir / "hub",
        root,
    )
    outputs_dir = _resolve_path(os.getenv("OUTPUTS_DIR"), root / "outputs", root)

    hf_cache_dir.mkdir(parents=True, exist_ok=True)
    hf_hub_cache_dir.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("HF_HOME", str(hf_cache_dir))
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(hf_hub_cache_dir))
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

    hf_token = (os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACEHUB_API_TOKEN") or "").strip() or None
    vision_task = (os.getenv("VISION_TASK") or "").strip() or None

    return Settings(
        project_root=root,
        outputs_dir=outputs_dir,
        hf_cache_dir=hf_cache_dir,
        hf_hub_cache_dir=hf_hub_cache_dir,
        hf_token=hf_token,
        vision_model=(os.getenv("VISION_MODEL") or DEFAULT_VISION_MODEL).strip(),
        vision_task=vision_task,
        text_model=(os.getenv("TEXT_MODEL") or DEFAULT_TEXT_MODEL).strip(),
        audio_model=(os.getenv("AUDIO_MODEL") or DEFAULT_AUDIO_MODEL).strip(),
        unload_models_between_stages=_parse_bool(
            os.getenv("UNLOAD_MODELS_BETWEEN_STAGES"),
            default=True,
        ),
    )
