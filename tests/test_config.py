"""Unit tests for environment-driven configuration loading."""

from __future__ import annotations

from pathlib import Path

from core.config import load_settings


def test_load_settings_reads_dotenv_and_defaults(tmp_path: Path, monkeypatch) -> None:
    for var in (
        "HF_TOKEN",
        "HUGGINGFACEHUB_API_TOKEN",
        "HF_HOME",
        "HUGGINGFACE_HUB_CACHE",
        "VISION_MODEL",
        "VISION_TASK",
        "TEXT_MODEL",
        "AUDIO_MODEL",
        "UNLOAD_MODELS_BETWEEN_STAGES",
        "OUTPUTS_DIR",
    ):
        monkeypatch.delenv(var, raising=False)

    (tmp_path / ".env").write_text(
        "\n".join(
            [
                "HF_TOKEN=hf_test_token",
                "HF_HOME=custom-cache",
                "VISION_TASK=<DETAILED_CAPTION>",
                "UNLOAD_MODELS_BETWEEN_STAGES=false",
            ]
        ),
        encoding="utf-8",
    )

    settings = load_settings(project_root=tmp_path)

    assert settings.project_root == tmp_path.resolve()
    assert settings.hf_token == "hf_test_token"
    assert settings.hf_cache_dir == (tmp_path / "custom-cache").resolve()
    assert settings.hf_hub_cache_dir == (tmp_path / "custom-cache" / "hub").resolve()
    assert settings.vision_task == "<DETAILED_CAPTION>"
    assert settings.unload_models_between_stages is False
    assert settings.defaults.duration_s == 10.0
    assert settings.defaults.num_inference_steps == 150
    assert settings.defaults.guidance_scale == 7.0
    assert settings.defaults.num_waveforms == 1
