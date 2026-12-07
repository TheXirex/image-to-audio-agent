"""Phi-3.5 acoustic prompt synthesis service with lazy GPU lifecycle management."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from core.base_service import BaseModelService
from core.config import Settings
from core.prompt_loader import PromptLoader

from .sanitizer import PromptSanitizer

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"


class PromptService(BaseModelService):
    """Translates visual scene captions into Stable Audio Open soundscape prompts."""

    def __init__(
        self,
        settings: Settings,
        sanitizer: PromptSanitizer | None = None,
    ) -> None:
        super().__init__(settings)
        self._prompts = PromptLoader(PROMPTS_DIR)
        self._sanitizer = sanitizer or PromptSanitizer()
        self._model: Any = None
        self._tokenizer: Any = None
        self._pipe: Any = None

    def _load_resources(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

        if torch.cuda.is_available():
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            device_map: str | dict[str, Any] = "cuda"
        else:
            dtype = torch.float32
            device_map = "cpu"

        try:
            self._model = AutoModelForCausalLM.from_pretrained(
                self._settings.text_model,
                device_map=device_map,
                torch_dtype=dtype,
                attn_implementation="sdpa",
                cache_dir=str(self._settings.hf_cache_dir),
                token=self._settings.hf_token,
            )
        except Exception:
            self._model = AutoModelForCausalLM.from_pretrained(
                self._settings.text_model,
                device_map=device_map,
                torch_dtype=dtype,
                attn_implementation="eager",
                cache_dir=str(self._settings.hf_cache_dir),
                token=self._settings.hf_token,
            )

        self._model.eval()
        self._tokenizer = AutoTokenizer.from_pretrained(
            self._settings.text_model,
            cache_dir=str(self._settings.hf_cache_dir),
            token=self._settings.hf_token,
        )
        self._pipe = pipeline(
            "text-generation",
            model=self._model,
            tokenizer=self._tokenizer,
        )

    def render_messages(self, scene_caption: str) -> list[dict[str, str]]:
        """Render the system and user chat messages for a given scene caption."""
        system_prompt = self._prompts.render("system.j2")
        user_prompt = self._prompts.render("user.j2", scene_caption=scene_caption)
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

    def build_audio_prompt(self, scene_caption: str, max_new_tokens: int = 96) -> str:
        """Generate and sanitize a concise acoustic prompt from a visual caption."""
        import torch

        if not self.is_loaded:
            self.load()

        messages = self.render_messages(scene_caption)
        with torch.inference_mode():
            output = self._pipe(
                messages,
                max_new_tokens=max_new_tokens,
                return_full_text=False,
                do_sample=False,
                use_cache=True,
            )

        generated = str(output[0]["generated_text"]).strip()
        return self._sanitizer.sanitize(generated)

    def _unload_resources(self) -> None:
        if self._model is not None:
            try:
                self._model.to("cpu")
            except Exception:
                pass
            self._model = None
        self._tokenizer = None
        self._pipe = None
