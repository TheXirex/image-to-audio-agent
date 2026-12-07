"""Unit tests for pipeline orchestration, lazy loading, and sequential VRAM unloading."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from core.base_service import BaseModelService
from core.config import GenerationConfig, Settings
from pipeline import ImageToAudioPipeline, PipelineStage, StageEvent, StageStatus
from services.audio import AudioService


class _Tracker:
    def __init__(self) -> None:
        self.active: set[str] = set()
        self.max_concurrent: int = 0

    def mark_loaded(self, name: str) -> None:
        self.active.add(name)
        self.max_concurrent = max(self.max_concurrent, len(self.active))

    def mark_unloaded(self, name: str) -> None:
        self.active.discard(name)


class _FakeVisionService(BaseModelService):
    def __init__(self, settings: Settings, tracker: _Tracker) -> None:
        super().__init__(settings)
        self._tracker = tracker

    def _load_resources(self) -> None:
        self._tracker.mark_loaded("vision")

    def _unload_resources(self) -> None:
        self._tracker.mark_unloaded("vision")

    def caption_image(self, image) -> str:
        assert self.is_loaded
        return "A quiet pine forest during light afternoon rain."


class _FakePromptService(BaseModelService):
    def __init__(self, settings: Settings, tracker: _Tracker) -> None:
        super().__init__(settings)
        self._tracker = tracker

    def _load_resources(self) -> None:
        self._tracker.mark_loaded("prompt")

    def _unload_resources(self) -> None:
        self._tracker.mark_unloaded("prompt")

    def build_audio_prompt(self, caption: str) -> str:
        assert self.is_loaded
        assert "forest" in caption
        return "outdoor forest ambience, soft rain on pine needles, distant birds"


class _FakeAudioService(BaseModelService):
    def __init__(self, settings: Settings, tracker: _Tracker) -> None:
        super().__init__(settings)
        self._tracker = tracker
        self.sampling_rate = 16000
        self.default_negative_prompt = "music, static"

    def _load_resources(self) -> None:
        self._tracker.mark_loaded("audio")

    def _unload_resources(self) -> None:
        self._tracker.mark_unloaded("audio")

    def resolve_negative_prompt(
        self,
        custom_negative_prompt: str | None = None,
        *,
        override_defaults: bool = False,
    ) -> str:
        if not custom_negative_prompt:
            return self.default_negative_prompt
        if override_defaults:
            return custom_negative_prompt
        return f"{self.default_negative_prompt}, {custom_negative_prompt}"

    def generate_audio(self, prompt: str, **kwargs) -> np.ndarray:
        assert self.is_loaded
        return np.zeros((2, 1600), dtype=np.float32)


def _make_settings(tmp_path: Path) -> Settings:
    return Settings(
        project_root=tmp_path,
        outputs_dir=tmp_path / "outputs",
        hf_cache_dir=tmp_path / ".hf-cache",
        hf_hub_cache_dir=tmp_path / ".hf-cache" / "hub",
        hf_token=None,
        unload_models_between_stages=True,
    )


def test_pipeline_runs_lazily_sequentially_and_is_reusable(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    tracker = _Tracker()
    vision = _FakeVisionService(settings, tracker)
    prompt = _FakePromptService(settings, tracker)
    audio = _FakeAudioService(settings, tracker)

    pipeline = ImageToAudioPipeline(
        settings,
        vision_service=vision,
        prompt_service=prompt,
        audio_service=audio,
    )

    # No model should load during initialization.
    assert tracker.max_concurrent == 0
    assert not vision.is_loaded and not prompt.is_loaded and not audio.is_loaded

    events: list[StageEvent] = []
    result1 = pipeline.run(image=object(), on_stage_update=events.append)
    result2 = pipeline.run(image=object(), config=GenerationConfig(duration_s=6.0))

    assert tracker.max_concurrent == 1
    assert tracker.active == set()
    assert result1.audio_path.is_file()
    assert result2.audio_path.is_file()
    assert result1.audio_path != result2.audio_path
    assert [e.stage for e in events if e.status == StageStatus.COMPLETED] == [
        PipelineStage.VISION,
        PipelineStage.PROMPT,
        PipelineStage.AUDIO,
    ]


def test_synthesize_from_prompt_only_loads_audio_service(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    tracker = _Tracker()
    vision = _FakeVisionService(settings, tracker)
    prompt = _FakePromptService(settings, tracker)
    audio = _FakeAudioService(settings, tracker)

    pipeline = ImageToAudioPipeline(
        settings,
        vision_service=vision,
        prompt_service=prompt,
        audio_service=audio,
    )

    result = pipeline.synthesize_from_prompt("ocean waves, distant seagulls")

    assert result.audio_path.is_file()
    assert not vision.is_loaded
    assert not prompt.is_loaded
    assert not audio.is_loaded
    assert list(result.stage_timings.keys()) == [PipelineStage.AUDIO.value]


def test_audio_service_merges_and_overrides_negative_prompts(tmp_path: Path) -> None:
    service = AudioService(_make_settings(tmp_path))

    merged = service.resolve_negative_prompt("sirens, music")
    assert "sirens" in merged
    assert "white noise" in merged
    assert merged.lower().count("music") == 1

    overridden = service.resolve_negative_prompt("only sirens", override_defaults=True)
    assert overridden == "only sirens"
