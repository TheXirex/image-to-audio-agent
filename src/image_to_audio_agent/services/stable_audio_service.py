import gc

import torch

from diffusers import StableAudioPipeline

from image_to_audio_agent.core.prompt_loader import PromptLoader
from image_to_audio_agent.core.settings import AgentSettings


class StableAudioService:
	def __init__(self, settings: AgentSettings) -> None:
		if not torch.cuda.is_available():
			raise RuntimeError("stabilityai/stable-audio-open-1.0 requires CUDA GPU for practical inference.")

		self._prompts = PromptLoader(settings.prompts_dir)
		self._default_negative_prompt = self._prompts.render("audio_negative.j2")

		self._pipe = StableAudioPipeline.from_pretrained(
			settings.audio_model,
			torch_dtype=torch.float16,
			cache_dir=str(settings.hf_cache_dir),
			token=settings.hf_token,
		)
		self._pipe = self._pipe.to("cuda")

	@property
	def sampling_rate(self) -> int:
		return self._pipe.vae.sampling_rate

	def generate_audio(
		self,
		prompt: str,
		negative_prompt: str | None = None,
		duration_s: float = 8.0,
		num_inference_steps: int = 250,
		num_waveforms_per_prompt: int = 3,
		guidance_scale: float = 5.0,
		seed: int = 0,
	):
		chosen_negative_prompt = negative_prompt or self._default_negative_prompt
		generator = torch.Generator("cuda").manual_seed(seed)
		result = self._pipe(
			prompt,
			negative_prompt=chosen_negative_prompt,
			num_inference_steps=num_inference_steps,
			guidance_scale=guidance_scale,
			audio_end_in_s=duration_s,
			num_waveforms_per_prompt=num_waveforms_per_prompt,
			generator=generator,
		)
		return result.audios[0]

	def unload(self) -> None:
		if hasattr(self, "_pipe") and self._pipe is not None:
			try:
				self._pipe.to("cpu")
			except Exception:
				pass
			self._pipe = None
		if hasattr(self, "_default_negative_prompt"):
			self._default_negative_prompt = None
		if hasattr(self, "_prompts"):
			self._prompts = None
		gc.collect()
		if torch.cuda.is_available():
			torch.cuda.empty_cache()
