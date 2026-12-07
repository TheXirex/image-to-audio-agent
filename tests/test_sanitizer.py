"""Unit tests for prompt template loading and acoustic prompt sanitization."""

from __future__ import annotations

from pathlib import Path

from core.prompt_loader import PromptLoader
from services.prompt.sanitizer import PromptSanitizer

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_service_prompt_templates_render_cleanly() -> None:
    vision_task = PromptLoader(REPO_ROOT / "services" / "vision" / "prompts").render("task.j2")
    assert vision_task == "<MORE_DETAILED_CAPTION>"

    prompt_loader = PromptLoader(REPO_ROOT / "services" / "prompt" / "prompts")
    system_prompt = prompt_loader.render("system.j2")
    user_prompt = prompt_loader.render("user.j2", scene_caption="A rainy cobblestone street.")
    assert "Stable Audio Open" in system_prompt
    assert "A rainy cobblestone street." in user_prompt

    negative = PromptLoader(REPO_ROOT / "services" / "audio" / "prompts").render("negative.j2")
    assert "music" in negative
    assert "white noise" in negative


def test_sanitizer_strips_prefixes_filters_noise_and_softens_wind() -> None:
    sanitizer = PromptSanitizer(max_items=8)
    raw = (
        'Audio prompt: "strong howling wind through pine trees, '
        "outdoor forest ambience, birds chirping, crackling static, "
        'background music, Birds Chirping, distant stream flowing, gusting wind."'
    )

    result = sanitizer.sanitize(raw)
    items = [part.strip() for part in result.split(",")]

    assert items == [
        "outdoor forest ambience",
        "birds chirping",
        "distant stream flowing",
        "gentle wind through pine trees",
    ]


def test_sanitizer_handles_bullet_list_and_fallback() -> None:
    sanitizer = PromptSanitizer()
    bullet_raw = "- quiet indoor room tone\n- soft rain on windowpane\n- distant thunder"
    assert (
        sanitizer.sanitize(bullet_raw)
        == "quiet indoor room tone, soft rain on windowpane, distant thunder"
    )

    assert sanitizer.sanitize("static, white noise, crackling, synthesizer") == (
        "natural field recording, soft ambient room tone"
    )
