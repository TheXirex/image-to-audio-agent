import gc

import torch
from PIL.Image import Image
from transformers import AutoModelForCausalLM, AutoProcessor

from image_to_audio_agent.core.prompt_loader import PromptLoader
from image_to_audio_agent.core.settings import AgentSettings


class FlorenceService:
	def __init__(self, settings: AgentSettings) -> None:
		self._settings = settings
		self._prompts = PromptLoader(settings.prompts_dir)
		self._task = self._prompts.render("vision_task.j2")
		self._device = "cuda:0" if torch.cuda.is_available() else "cpu"
		self._dtype = torch.float16 if torch.cuda.is_available() else torch.float32

		self._model = AutoModelForCausalLM.from_pretrained(
			settings.vision_model,
			torch_dtype=self._dtype,
			attn_implementation="eager",
			cache_dir=str(settings.hf_cache_dir),
			token=settings.hf_token,
			trust_remote_code=True,
		).to(self._device)
		self._processor = AutoProcessor.from_pretrained(
			settings.vision_model,
			cache_dir=str(settings.hf_cache_dir),
			token=settings.hf_token,
			trust_remote_code=True,
		)

		self._model.generation_config.early_stopping = False

	def caption_image(self, image: Image, max_new_tokens: int = 128) -> str:
		inputs = self._processor(text=self._task, images=image, return_tensors="pt").to(self._device, self._dtype)

		generated_ids = self._model.generate(
			input_ids=inputs["input_ids"],
			pixel_values=inputs["pixel_values"],
			max_new_tokens=max_new_tokens,
			num_beams=1,
			do_sample=False,
			early_stopping=False,
		)
		generated_text = self._processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
		parsed_answer = self._processor.post_process_generation(
			generated_text,
			task=self._task,
			image_size=(image.width, image.height),
		)
		return parsed_answer.get(self._task, generated_text).strip()

	def unload(self) -> None:
		if hasattr(self, "_model") and self._model is not None:
			self._model.to("cpu")
			self._model = None
		if hasattr(self, "_processor"):
			self._processor = None
		gc.collect()
		if torch.cuda.is_available():
			torch.cuda.empty_cache()
