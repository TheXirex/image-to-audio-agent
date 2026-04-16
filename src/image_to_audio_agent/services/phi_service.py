import gc
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

from image_to_audio_agent.core.prompt_loader import PromptLoader
from image_to_audio_agent.core.settings import AgentSettings


class PhiService:
	def __init__(self, settings: AgentSettings) -> None:
		self._settings = settings
		self._prompts = PromptLoader(settings.prompts_dir)
		self._model = AutoModelForCausalLM.from_pretrained(
			settings.text_model,
			device_map="cuda" if torch.cuda.is_available() else "auto",
			torch_dtype="auto",
			attn_implementation="eager",
			cache_dir=str(settings.hf_cache_dir),
			token=settings.hf_token,
		)
		self._tokenizer = AutoTokenizer.from_pretrained(
			settings.text_model,
			cache_dir=str(settings.hf_cache_dir),
			token=settings.hf_token,
		)
		self._pipe = pipeline(
			"text-generation",
			model=self._model,
			tokenizer=self._tokenizer,
		)
		self._forbidden_terms = {
			"crunching",
			"crackle",
			"crackling",
			"clicking",
			"click",
			"static",
			"hiss",
			"hissing",
			"buzz",
			"buzzing",
		}

	def build_audio_prompt(self, florence_caption: str, max_new_tokens: int = 64) -> str:
		system_prompt = self._prompts.render("text_system.j2")
		user_prompt = self._prompts.render("text_user.j2", florence_caption=florence_caption)

		messages = [
			{
				"role": "system",
				"content": system_prompt,
			},
			{
				"role": "user",
				"content": user_prompt,
			},
		]

		generation_args = {
			"max_new_tokens": max_new_tokens,
			"return_full_text": False,
			"do_sample": False,
			"use_cache": True,
		}

		output = self._pipe(messages, **generation_args)
		generated = output[0]["generated_text"].strip()
		return self._sanitize_prompt(generated)

	def _sanitize_prompt(self, prompt: str) -> str:
		items = [item.strip() for item in prompt.split(",") if item.strip()]
		non_wind_items: list[str] = []
		wind_items: list[str] = []
		for item in items:
			normalized = re.sub(r"[^a-zA-Z\s-]", "", item).strip().lower()
			words = normalized.split()
			if not words:
				continue
			if any(word in self._forbidden_terms for word in words):
				continue
			if self._is_wind_item(words):
				wind_items.append(self._soften_wind_item(item))
			else:
				non_wind_items.append(item)

		cleaned_items = non_wind_items
		if wind_items:
			# Keep wind as a single background layer and never dominant.
			cleaned_items.append(wind_items[0])

		if not cleaned_items:
			return "distant ambience, light movement"

		# Keep the prompt informative but concise for the audio model.
		return ", ".join(cleaned_items[:8])

	def _is_wind_item(self, words: list[str]) -> bool:
		wind_terms = {"wind", "breeze", "gust", "gusting", "windy"}
		return any(word in wind_terms for word in words)

	def _soften_wind_item(self, item: str) -> str:
		normalized = item.lower()
		if "wind" in normalized:
			return "light wind"
		if "breeze" in normalized:
			return "light breeze"
		return "light wind"

	def unload(self) -> None:
		if hasattr(self, "_model") and self._model is not None:
			try:
				self._model.to("cpu")
			except Exception:
				pass
			self._model = None
		if hasattr(self, "_tokenizer"):
			self._tokenizer = None
		if hasattr(self, "_pipe"):
			self._pipe = None
		gc.collect()
		if torch.cuda.is_available():
			torch.cuda.empty_cache()
