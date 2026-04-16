import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class AgentSettings:
	project_root: Path
	hf_cache_dir: Path
	hf_hub_cache_dir: Path
	prompts_dir: Path
	hf_token: str | None
	vision_model: str = "microsoft/Florence-2-large"
	text_model: str = "microsoft/Phi-3.5-mini-instruct"
	audio_model: str = "stabilityai/stable-audio-open-1.0"


_configured = False


def load_settings() -> AgentSettings:
	global _configured

	project_root = Path(__file__).resolve().parents[3]
	load_dotenv(project_root / ".env")

	hf_cache_dir = project_root / ".hf-cache"
	hf_hub_cache_dir = hf_cache_dir / "hub"
	hf_cache_dir.mkdir(parents=True, exist_ok=True)
	hf_hub_cache_dir.mkdir(parents=True, exist_ok=True)

	if not _configured:
		os.environ["HF_HOME"] = str(hf_cache_dir)
		os.environ["HUGGINGFACE_HUB_CACHE"] = str(hf_hub_cache_dir)
		os.environ["TRANSFORMERS_CACHE"] = str(hf_cache_dir)
		os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
		_configured = True

	hf_token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACEHUB_API_TOKEN")

	return AgentSettings(
		project_root=project_root,
		hf_cache_dir=hf_cache_dir,
		hf_hub_cache_dir=hf_hub_cache_dir,
		prompts_dir=project_root / "src" / "image_to_audio_agent" / "prompts",
		hf_token=hf_token,
	)
