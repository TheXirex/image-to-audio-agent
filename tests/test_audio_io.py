"""Unit tests for audio normalization, edge fading, and WAV export."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

from core.audio_io import build_output_audio_path, normalize_and_fade, save_wav


def test_normalize_and_fade_transposes_and_prevents_clipping() -> None:
    sample_rate = 16000
    # Simulate hot [channels, samples] tensor output exceeding [-1, 1] with a NaN.
    stereo = np.ones((2, sample_rate), dtype=np.float32) * 2.5
    stereo[0, 100] = np.nan

    processed = normalize_and_fade(stereo, sample_rate=sample_rate, peak_target=0.95, fade_ms=20.0)

    assert processed.shape == (sample_rate, 2)
    assert not np.isnan(processed).any()
    assert float(np.max(np.abs(processed))) <= 0.951
    assert float(np.max(np.abs(processed[0]))) == 0.0
    assert float(np.max(np.abs(processed[-1]))) == 0.0


def test_save_wav_writes_valid_stereo_pcm16_file(tmp_path: Path) -> None:
    sample_rate = 44100
    num_samples = 4410
    waveform = np.sin(np.linspace(0, 20 * np.pi, num_samples, dtype=np.float32))
    stereo = np.stack([waveform, waveform * 0.5], axis=0)

    out_path = save_wav(tmp_path / "sample.wav", stereo, sample_rate)

    assert out_path.is_file()
    with wave.open(str(out_path), "rb") as wav_file:
        assert wav_file.getnchannels() == 2
        assert wav_file.getsampwidth() == 2
        assert wav_file.getframerate() == sample_rate
        assert wav_file.getnframes() == num_samples


def test_build_output_audio_path_avoids_collisions(tmp_path: Path) -> None:
    first = build_output_audio_path(tmp_path)
    first.write_bytes(b"RIFF")
    second = build_output_audio_path(tmp_path)

    assert first != second
    assert second.suffix == ".wav"
