from dataclasses import dataclass
from pathlib import Path

from PIL.Image import Image

from image_to_audio_agent.core.io_utils import build_output_audio_path, save_wav
from image_to_audio_agent.core.settings import load_settings
from image_to_audio_agent.services import FlorenceService, PhiService, StableAudioService


@dataclass
class PipelineResult:
	caption: str
	audio_prompt: str
	audio_path: Path


class ImageToAudioAgent:
	def __init__(self) -> None:
		self._settings = load_settings()
		self._florence = FlorenceService(self._settings)
		self._phi = PhiService(self._settings)
		self._stable_audio = StableAudioService(self._settings)

	def run(
		self,
		image: Image,
		output_dir: Path | None = None,
		negative_prompt: str | None = None,
		duration_s: float = 8.0,
		num_inference_steps: int = 250,
		guidance_scale: float = 5.0,
		seed: int = 0,
	) -> PipelineResult:
		caption = ""
		audio_prompt = ""
		audio_tensor = None
		try:
			caption = self._florence.caption_image(image)
		finally:
			self._florence.unload()

		try:
			audio_prompt = self._phi.build_audio_prompt(caption)
		finally:
			self._phi.unload()

		try:
			audio_tensor = self._stable_audio.generate_audio(
				prompt=audio_prompt,
				negative_prompt=negative_prompt,
				duration_s=duration_s,
				num_inference_steps=num_inference_steps,
				guidance_scale=guidance_scale,
				seed=seed,
			)
			outputs_dir = output_dir or (self._settings.project_root / "outputs")
			audio_path = build_output_audio_path(outputs_dir)
			save_wav(audio_path, audio_tensor, self._stable_audio.sampling_rate)
			return PipelineResult(caption=caption, audio_prompt=audio_prompt, audio_path=audio_path)
		finally:
			self._stable_audio.unload()
