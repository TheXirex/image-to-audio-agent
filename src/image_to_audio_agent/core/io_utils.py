from datetime import datetime
from pathlib import Path

import soundfile as sf


def build_output_audio_path(outputs_dir: Path) -> Path:
    outputs_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return outputs_dir / f"generated_{timestamp}.wav"


def save_wav(path: Path, audio_tensor, sample_rate: int) -> Path:
    # Stable Audio returns tensor in shape [channels, samples].
    output = audio_tensor.T.float().cpu().numpy()
    sf.write(str(path), output, sample_rate)
    return path
