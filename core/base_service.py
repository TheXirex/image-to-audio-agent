"""Base lifecycle management for GPU-backed model services."""

from __future__ import annotations

import gc
import logging
import time
from abc import ABC, abstractmethod
from types import TracebackType
from typing import Self

from .config import Settings

logger = logging.getLogger(__name__)


class BaseModelService(ABC):
    """Abstract base class providing lazy loading, context management, and VRAM cleanup."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._loaded = False

    @property
    def is_loaded(self) -> bool:
        """Return whether model weights are currently resident in memory."""
        return self._loaded

    def load(self) -> None:
        """Load underlying model weights into memory if not already loaded."""
        if self._loaded:
            return
        start = time.perf_counter()
        logger.info("Loading %s...", self.__class__.__name__)
        self._load_resources()
        self._loaded = True
        elapsed = time.perf_counter() - start
        logger.info("Loaded %s in %.2fs", self.__class__.__name__, elapsed)

    def unload(self) -> None:
        """Release model weights and reclaim CPU/GPU memory."""
        if not self._loaded:
            return
        logger.info("Unloading %s...", self.__class__.__name__)
        try:
            self._unload_resources()
        finally:
            self._loaded = False
            self._release_gpu_memory()

    def __enter__(self) -> Self:
        self.load()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        if self._settings.unload_models_between_stages:
            self.unload()

    @staticmethod
    def _release_gpu_memory() -> None:
        """Force garbage collection and clear CUDA cache when PyTorch CUDA is available."""
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                if hasattr(torch.cuda, "ipc_collect"):
                    torch.cuda.ipc_collect()
        except ImportError:
            pass

    @abstractmethod
    def _load_resources(self) -> None:
        """Instantiate and move model artifacts onto the target device."""

    @abstractmethod
    def _unload_resources(self) -> None:
        """Drop references to loaded model artifacts."""
