"""Audio post-processing and WAV file export utilities."""

from __future__ import annotations

import wave
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np


def build_output_audio_path(outputs_dir: Path, prefix: str = "ambient") -> Path:
    """Create the output directory if needed and return a unique timestamped WAV path."""
    outputs_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    candidate = outputs_dir / f"{prefix}_{timestamp}.wav"
    counter = 1
    while candidate.exists():
        candidate = outputs_dir / f"{prefix}_{timestamp}_{counter:02d}.wav"
        counter += 1
    return candidate


def _to_float_numpy(audio_data: Any) -> np.ndarray:
    """Convert a PyTorch tensor or array-like object into a float32 NumPy array."""
    if hasattr(audio_data, "detach"):
        audio_data = audio_data.detach()
    if hasattr(audio_data, "float"):
        audio_data = audio_data.float()
    if hasattr(audio_data, "cpu"):
        audio_data = audio_data.cpu()
    if hasattr(audio_data, "numpy"):
        audio_data = audio_data.numpy()
    return np.asarray(audio_data, dtype=np.float32)


def _to_samples_first(waveform: np.ndarray) -> np.ndarray:
    """Ensure audio array has shape `(samples, channels)`."""
    if waveform.ndim == 1:
        return waveform[:, np.newaxis]
    if waveform.ndim == 2:
        # Stable Audio returns [channels, samples]; transpose when channels lead.
        if waveform.shape[0] <= 8 and waveform.shape[0] < waveform.shape[1]:
            return waveform.T
        return waveform
    raise ValueError(f"Expected 1D or 2D audio array, got shape {waveform.shape}")


def normalize_and_fade(
    audio_data: Any,
    sample_rate: int,
    peak_target: float = 0.95,
    fade_ms: float = 20.0,
) -> np.ndarray:
    """Sanitize NaNs, peak-normalize to prevent clipping, and apply smooth edge fades."""
    waveform = _to_samples_first(_to_float_numpy(audio_data))
    waveform = np.nan_to_num(waveform, nan=0.0, posinf=0.0, neginf=0.0)

    peak = float(np.max(np.abs(waveform))) if waveform.size > 0 else 0.0
    if peak > 1e-6:
        waveform = waveform * (peak_target / peak)
    waveform = np.clip(waveform, -1.0, 1.0)

    num_samples = waveform.shape[0]
    fade_samples = min(int(sample_rate * fade_ms / 1000.0), num_samples // 2)
    if fade_samples > 1:
        fade_in = np.linspace(0.0, 1.0, fade_samples, dtype=np.float32)[:, np.newaxis]
        fade_out = np.linspace(1.0, 0.0, fade_samples, dtype=np.float32)[:, np.newaxis]
        waveform[:fade_samples] *= fade_in
        waveform[-fade_samples:] *= fade_out

    return waveform


def save_wav(
    path: Path,
    audio_data: Any,
    sample_rate: int,
    peak_target: float = 0.95,
    fade_ms: float = 20.0,
) -> Path:
    """Normalize audio and write a 16-bit PCM WAV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    normalized = normalize_and_fade(
        audio_data=audio_data,
        sample_rate=sample_rate,
        peak_target=peak_target,
        fade_ms=fade_ms,
    )

    try:
        import soundfile as sf

        sf.write(str(path), normalized, sample_rate, subtype="PCM_16")
        return path
    except ImportError:
        pass

    pcm16 = np.clip(np.round(normalized * 32767.0), -32768, 32767).astype(np.int16)
    channels = pcm16.shape[1]
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(channels)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm16.tobytes())
    return path
