"""Jinja2-backed prompt template loader scoped to a service directory."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

_VAR_PATTERN = re.compile(r"\{\{\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*\}\}")


class PromptLoader:
    """Loads and renders `.j2` prompt templates from a directory."""

    def __init__(self, templates_dir: Path) -> None:
        self._templates_dir = Path(templates_dir)
        self._env = self._build_jinja_env(self._templates_dir)

    @staticmethod
    def _build_jinja_env(templates_dir: Path) -> Any | None:
        try:
            from jinja2 import Environment, FileSystemLoader, StrictUndefined

            return Environment(
                loader=FileSystemLoader(str(templates_dir)),
                undefined=StrictUndefined,
                autoescape=False,
                trim_blocks=True,
                lstrip_blocks=True,
            )
        except ImportError:
            return None

    def render(self, template_name: str, **kwargs: Any) -> str:
        """Render a named template with strict variable resolution."""
        if self._env is not None:
            template = self._env.get_template(template_name)
            return template.render(**kwargs).strip()

        template_path = self._templates_dir / template_name
        if not template_path.is_file():
            raise FileNotFoundError(f"Prompt template not found: {template_path}")

        raw_text = template_path.read_text(encoding="utf-8")

        def _replace(match: re.Match[str]) -> str:
            key = match.group(1)
            if key not in kwargs:
                raise KeyError(f"Missing template variable '{key}' for '{template_name}'")
            return str(kwargs[key])

        return _VAR_PATTERN.sub(_replace, raw_text).strip()
