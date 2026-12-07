"""Stable Audio Open 1.0 diffusion service with lazy GPU lifecycle management."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from core.base_service import BaseModelService
from core.config import Settings
from core.prompt_loader import PromptLoader

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"


class AudioService(BaseModelService):
    """Synthesizes stereo ambient audio waveforms using Stable Audio Open."""

    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        self._prompts = PromptLoader(PROMPTS_DIR)
        self._default_negative_prompt = self._prompts.render("negative.j2")
        self._pipe: Any = None

    @property
    def default_negative_prompt(self) -> str:
        """Return the built-in negative prompt guarding against music and noise artifacts."""
        return self._default_negative_prompt

    @property
    def sampling_rate(self) -> int:
        """Return the output audio sampling rate of the loaded VAE."""
        if self._pipe is None:
            raise RuntimeError("AudioService must be loaded before accessing sampling_rate.")
        return int(self._pipe.vae.sampling_rate)

    def resolve_negative_prompt(
        self,
        custom_negative_prompt: str | None = None,
        *,
        override_defaults: bool = False,
    ) -> str:
        """Combine custom negative terms with default quality guards unless overridden."""
        custom = (custom_negative_prompt or "").strip()
        if not custom:
            return self._default_negative_prompt
        if override_defaults:
            return custom

        seen: set[str] = set()
        merged: list[str] = []
        for raw_term in f"{self._default_negative_prompt}, {custom}".split(","):
            term = raw_term.strip()
            key = term.lower()
            if term and key not in seen:
                seen.add(key)
                merged.append(term)
        return ", ".join(merged)

    def _load_resources(self) -> None:
        import torch
        from diffusers import StableAudioPipeline

        if not torch.cuda.is_available():
            raise RuntimeError(
                f"{self._settings.audio_model} requires a CUDA-capable GPU for practical inference."
            )

        try:
            pipe = StableAudioPipeline.from_pretrained(
                self._settings.audio_model,
                torch_dtype=torch.float16,
                cache_dir=str(self._settings.hf_cache_dir),
                token=self._settings.hf_token,
            )
        except Exception as exc:
            message = str(exc).lower()
            if any(token in message for token in ("401", "403", "gated", "unauthorized")):
                raise RuntimeError(
                    f"Access denied for gated model '{self._settings.audio_model}'. "
                    "Accept the model license on Hugging Face Hub and set a valid HF_TOKEN in .env."
                ) from exc
            raise

        self._pipe = pipe.to("cuda")

    def generate_audio(
        self,
        prompt: str,
        negative_prompt: str | None = None,
        *,
        override_negative_defaults: bool = False,
        duration_s: float | None = None,
        num_inference_steps: int | None = None,
        num_waveforms_per_prompt: int | None = None,
        guidance_scale: float | None = None,
        seed: int | None = None,
    ) -> Any:
        """Generate a stereo waveform tensor matching the given acoustic prompt."""
        import torch

        if not self.is_loaded:
            self.load()

        defaults = self._settings.defaults
        resolved_negative = self.resolve_negative_prompt(
            negative_prompt,
            override_defaults=override_negative_defaults,
        )
        resolved_duration = defaults.duration_s if duration_s is None else duration_s
        resolved_steps = (
            defaults.num_inference_steps if num_inference_steps is None else num_inference_steps
        )
        resolved_waveforms = (
            defaults.num_waveforms
            if num_waveforms_per_prompt is None
            else num_waveforms_per_prompt
        )
        resolved_guidance = defaults.guidance_scale if guidance_scale is None else guidance_scale
        resolved_seed = defaults.seed if seed is None else seed

        generator = torch.Generator("cuda").manual_seed(int(resolved_seed))
        with torch.inference_mode():
            result = self._pipe(
                prompt,
                negative_prompt=resolved_negative,
                num_inference_steps=int(resolved_steps),
                guidance_scale=float(resolved_guidance),
                audio_end_in_s=float(resolved_duration),
                num_waveforms_per_prompt=int(resolved_waveforms),
                generator=generator,
            )
        return result.audios[0]

    def _unload_resources(self) -> None:
        if self._pipe is not None:
            try:
                self._pipe.to("cpu")
            except Exception:
                pass
            self._pipe = None
