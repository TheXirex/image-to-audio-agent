"""End-to-end multimodal pipeline orchestrating Vision, Prompt, and Audio services."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any

from core.audio_io import build_output_audio_path, save_wav
from core.config import GenerationConfig, Settings, load_settings
from services.audio import AudioService
from services.prompt import PromptService
from services.vision import VisionService

if TYPE_CHECKING:
    from PIL.Image import Image


class PipelineStage(str, Enum):
    """Execution stages of the image-to-audio pipeline."""

    VISION = "vision"
    PROMPT = "prompt"
    AUDIO = "audio"


class StageStatus(str, Enum):
    """Lifecycle status emitted for each pipeline stage."""

    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass(frozen=True)
class StageEvent:
    """Progress payload emitted to UI/CLI callbacks during pipeline execution."""

    stage: PipelineStage
    status: StageStatus
    output: str | None = None
    elapsed_s: float | None = None


StageCallback = Callable[[StageEvent], None]


@dataclass(frozen=True)
class PipelineResult:
    """Structured output returned after a full or audio-only synthesis run."""

    caption: str
    audio_prompt: str
    negative_prompt: str
    audio_path: Path
    sample_rate: int
    stage_timings: dict[str, float] = field(default_factory=dict)


class ImageToAudioPipeline:
    """Orchestrates lazy-loaded Vision, Prompt, and Audio services with optional VRAM unloading."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        vision_service: Any | None = None,
        prompt_service: Any | None = None,
        audio_service: Any | None = None,
    ) -> None:
        self._settings = settings or load_settings()
        self._vision = vision_service or VisionService(self._settings)
        self._prompt = prompt_service or PromptService(self._settings)
        self._audio = audio_service or AudioService(self._settings)

    @property
    def settings(self) -> Settings:
        """Return the active pipeline settings."""
        return self._settings

    @property
    def default_negative_prompt(self) -> str:
        """Return the audio service's default negative prompt."""
        return self._audio.default_negative_prompt

    @staticmethod
    def _emit(callback: StageCallback | None, event: StageEvent) -> None:
        if callback is not None:
            callback(event)

    def run(
        self,
        image: Image,
        *,
        output_dir: Path | None = None,
        config: GenerationConfig | None = None,
        override_negative_defaults: bool = False,
        on_stage_update: StageCallback | None = None,
    ) -> PipelineResult:
        """Execute all three pipeline stages sequentially from an input image."""
        gen_config = config or self._settings.defaults
        timings: dict[str, float] = {}

        # Stage 1: Vision scene captioning
        self._emit(on_stage_update, StageEvent(PipelineStage.VISION, StageStatus.RUNNING))
        start = time.perf_counter()
        try:
            with self._vision as vision:
                caption = vision.caption_image(image)
        except Exception:
            self._emit(on_stage_update, StageEvent(PipelineStage.VISION, StageStatus.FAILED))
            raise
        timings[PipelineStage.VISION.value] = time.perf_counter() - start
        self._emit(
            on_stage_update,
            StageEvent(
                PipelineStage.VISION,
                StageStatus.COMPLETED,
                output=caption,
                elapsed_s=timings[PipelineStage.VISION.value],
            ),
        )

        # Stage 2: Acoustic prompt synthesis
        self._emit(on_stage_update, StageEvent(PipelineStage.PROMPT, StageStatus.RUNNING))
        start = time.perf_counter()
        try:
            with self._prompt as prompt_service:
                audio_prompt = prompt_service.build_audio_prompt(caption)
        except Exception:
            self._emit(on_stage_update, StageEvent(PipelineStage.PROMPT, StageStatus.FAILED))
            raise
        timings[PipelineStage.PROMPT.value] = time.perf_counter() - start
        self._emit(
            on_stage_update,
            StageEvent(
                PipelineStage.PROMPT,
                StageStatus.COMPLETED,
                output=audio_prompt,
                elapsed_s=timings[PipelineStage.PROMPT.value],
            ),
        )

        # Stage 3: Audio diffusion synthesis
        audio_result = self.synthesize_from_prompt(
            audio_prompt=audio_prompt,
            caption=caption,
            output_dir=output_dir,
            config=gen_config,
            override_negative_defaults=override_negative_defaults,
            on_stage_update=on_stage_update,
        )
        timings.update(audio_result.stage_timings)
        return PipelineResult(
            caption=caption,
            audio_prompt=audio_prompt,
            negative_prompt=audio_result.negative_prompt,
            audio_path=audio_result.audio_path,
            sample_rate=audio_result.sample_rate,
            stage_timings=timings,
        )

    def synthesize_from_prompt(
        self,
        audio_prompt: str,
        *,
        caption: str = "",
        output_dir: Path | None = None,
        config: GenerationConfig | None = None,
        override_negative_defaults: bool = False,
        on_stage_update: StageCallback | None = None,
    ) -> PipelineResult:
        """Run only the audio diffusion stage from an existing or edited audio prompt."""
        gen_config = config or self._settings.defaults
        resolved_negative = self._audio.resolve_negative_prompt(
            gen_config.negative_prompt,
            override_defaults=override_negative_defaults,
        )
        target_dir = output_dir or self._settings.outputs_dir

        self._emit(on_stage_update, StageEvent(PipelineStage.AUDIO, StageStatus.RUNNING))
        start = time.perf_counter()
        try:
            with self._audio as audio:
                waveform = audio.generate_audio(
                    prompt=audio_prompt,
                    negative_prompt=gen_config.negative_prompt,
                    override_negative_defaults=override_negative_defaults,
                    duration_s=gen_config.duration_s,
                    num_inference_steps=gen_config.num_inference_steps,
                    num_waveforms_per_prompt=gen_config.num_waveforms,
                    guidance_scale=gen_config.guidance_scale,
                    seed=gen_config.seed,
                )
                sample_rate = audio.sampling_rate
                audio_path = build_output_audio_path(target_dir)
                save_wav(audio_path, waveform, sample_rate)
        except Exception:
            self._emit(on_stage_update, StageEvent(PipelineStage.AUDIO, StageStatus.FAILED))
            raise

        elapsed = time.perf_counter() - start
        self._emit(
            on_stage_update,
            StageEvent(
                PipelineStage.AUDIO,
                StageStatus.COMPLETED,
                output=str(audio_path),
                elapsed_s=elapsed,
            ),
        )
        return PipelineResult(
            caption=caption,
            audio_prompt=audio_prompt,
            negative_prompt=resolved_negative,
            audio_path=audio_path,
            sample_rate=sample_rate,
            stage_timings={PipelineStage.AUDIO.value: elapsed},
        )

    def unload_all(self) -> None:
        """Explicitly unload all underlying services from memory."""
        for service in (self._vision, self._prompt, self._audio):
            service.unload()
