"""Florence-2 vision captioning service with lazy GPU lifecycle management."""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

from core.base_service import BaseModelService
from core.config import Settings
from core.prompt_loader import PromptLoader

if TYPE_CHECKING:
    from PIL.Image import Image

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"


class VisionService(BaseModelService):
    """Extracts rich visual scene descriptions from images using Florence-2."""

    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        self._prompts = PromptLoader(PROMPTS_DIR)
        self._task = settings.vision_task or self._prompts.render("task.j2")
        self._device: str | None = None
        self._dtype: Any = None
        self._model: Any = None
        self._processor: Any = None

    @property
    def task_token(self) -> str:
        """Return the active Florence-2 task token."""
        return self._task

    def _load_resources(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoProcessor

        self._device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self._dtype = torch.float16 if torch.cuda.is_available() else torch.float32

        self._model = AutoModelForCausalLM.from_pretrained(
            self._settings.vision_model,
            torch_dtype=self._dtype,
            attn_implementation="eager",
            cache_dir=str(self._settings.hf_cache_dir),
            token=self._settings.hf_token,
            trust_remote_code=True,
        ).to(self._device)
        self._model.eval()
        self._model.generation_config.early_stopping = False

        self._processor = AutoProcessor.from_pretrained(
            self._settings.vision_model,
            cache_dir=str(self._settings.hf_cache_dir),
            token=self._settings.hf_token,
            trust_remote_code=True,
        )

    def caption_image(self, image: Image, max_new_tokens: int = 256) -> str:
        """Generate a detailed scene caption capturing objects, weather, and setting."""
        import torch

        if not self.is_loaded:
            self.load()

        rgb_image = image.convert("RGB")
        inputs = self._processor(
            text=self._task,
            images=rgb_image,
            return_tensors="pt",
        ).to(self._device, self._dtype)

        with torch.inference_mode():
            generated_ids = self._model.generate(
                input_ids=inputs["input_ids"],
                pixel_values=inputs["pixel_values"],
                max_new_tokens=max_new_tokens,
                num_beams=1,
                do_sample=False,
                early_stopping=False,
            )

        generated_text = self._processor.batch_decode(
            generated_ids,
            skip_special_tokens=False,
        )[0]
        parsed = self._processor.post_process_generation(
            generated_text,
            task=self._task,
            image_size=(rgb_image.width, rgb_image.height),
        )
        caption = parsed.get(self._task, generated_text)
        return re.sub(r"\s+", " ", caption).strip()

    def _unload_resources(self) -> None:
        if self._model is not None:
            try:
                self._model.to("cpu")
            except Exception:
                pass
            self._model = None
        self._processor = None
        self._device = None
        self._dtype = None
