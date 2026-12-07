"""Post-processing and normalization for LLM-generated audio prompts."""

from __future__ import annotations

import re

DEFAULT_FORBIDDEN_WORDS = frozenset(
    {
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
        "music",
        "soundtrack",
        "melody",
        "synthesizer",
        "synth",
        "drums",
        "percussion",
        "beat",
        "score",
    }
)

DEFAULT_FORBIDDEN_PHRASES = (
    "white noise",
    "background music",
    "cinematic score",
)

WIND_TERMS = frozenset({"wind", "breeze", "gust", "gusting", "gusty", "windy"})

HARSH_WIND_MODIFIERS = re.compile(
    r"\b(strong|heavy|howling|fierce|loud|harsh|gusting|gusty|roaring|violent)\b",
    re.IGNORECASE,
)

PREFIX_PATTERN = re.compile(
    r"^(?:output|audio\s*prompt|prompt|soundscape|sounds?)\s*:\s*",
    re.IGNORECASE,
)

BULLET_PATTERN = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s*")


class PromptSanitizer:
    """Cleans, deduplicates, and balances acoustic tags produced by an LLM."""

    def __init__(
        self,
        max_items: int = 8,
        fallback_prompt: str = "natural field recording, soft ambient room tone",
    ) -> None:
        self._max_items = max_items
        self._fallback_prompt = fallback_prompt

    def sanitize(self, raw_prompt: str) -> str:
        """Normalize raw LLM text into a clean comma-separated audio prompt."""
        cleaned_text = self._extract_prompt_line(raw_prompt)
        raw_items = [part.strip() for part in cleaned_text.split(",") if part.strip()]

        non_wind_items: list[str] = []
        wind_items: list[str] = []
        seen: set[str] = set()

        for raw_item in raw_items:
            item = self._clean_item(raw_item)
            if not item:
                continue

            normalized = self._normalize_key(item)
            if not normalized or normalized in seen:
                continue

            words = normalized.split()
            if self._is_forbidden(normalized, words):
                continue

            seen.add(normalized)
            if self._is_wind_item(words):
                softened = self._soften_wind_item(item)
                wind_key = self._normalize_key(softened)
                if wind_key not in seen:
                    seen.add(wind_key)
                wind_items.append(softened)
            else:
                non_wind_items.append(item)

        combined = non_wind_items[: self._max_items]
        if wind_items:
            if len(combined) >= self._max_items:
                combined = combined[: self._max_items - 1]
            # Keep wind as a single subtle background layer at the end of the mix.
            combined.append(wind_items[0])

        if not combined:
            return self._fallback_prompt

        return ", ".join(combined)

    @staticmethod
    def _extract_prompt_line(raw_prompt: str) -> str:
        lines = [line.strip() for line in raw_prompt.strip().splitlines() if line.strip()]
        if not lines:
            return ""

        cleaned_lines = [
            PREFIX_PATTERN.sub("", BULLET_PATTERN.sub("", line)).strip().strip('"\'`')
            for line in lines
        ]
        cleaned_lines = [line for line in cleaned_lines if line]
        if not cleaned_lines:
            return ""

        # If the model emitted bulleted items without commas, join them into one list.
        if len(cleaned_lines) > 1 and all("," not in line for line in cleaned_lines):
            return ", ".join(cleaned_lines)

        for line in cleaned_lines:
            if "," in line:
                return line
        return cleaned_lines[0]

    @staticmethod
    def _clean_item(item: str) -> str:
        cleaned = PREFIX_PATTERN.sub("", item)
        cleaned = BULLET_PATTERN.sub("", cleaned)
        cleaned = cleaned.strip().strip('"\'`').rstrip(".;:")
        cleaned = re.sub(r"\s+", " ", cleaned)
        return cleaned

    @staticmethod
    def _normalize_key(item: str) -> str:
        text = re.sub(r"[^a-zA-Z\s-]", "", item).lower()
        return re.sub(r"\s+", " ", text).strip()

    @staticmethod
    def _is_forbidden(normalized: str, words: list[str]) -> bool:
        if any(phrase in normalized for phrase in DEFAULT_FORBIDDEN_PHRASES):
            return True
        return any(word in DEFAULT_FORBIDDEN_WORDS for word in words)

    @staticmethod
    def _is_wind_item(words: list[str]) -> bool:
        return any(word in WIND_TERMS for word in words)

    @staticmethod
    def _soften_wind_item(item: str) -> str:
        softened = HARSH_WIND_MODIFIERS.sub("gentle", item)
        # Collapse repeated "gentle gentle" if multiple harsh modifiers were adjacent.
        softened = re.sub(r"\b(gentle)(\s+gentle)+\b", "gentle", softened, flags=re.IGNORECASE)
        softened = re.sub(r"\s+", " ", softened).strip()

        lowered = softened.lower()
        if not any(
            qualifier in lowered
            for qualifier in ("gentle", "soft", "light", "subtle", "faint", "distant")
        ):
            softened = f"gentle {softened}"
        return softened
