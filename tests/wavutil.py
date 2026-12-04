"""Write tiny PCM wav files for tests. No dataset download."""

import wave
from pathlib import Path

import numpy as np


def write_sine(
    path: Path,
    frequency: float,
    seconds: float = 0.4,
    sample_rate: int = 22050,
    amplitude: float = 0.2,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = int(sample_rate * seconds)
    time = np.arange(count, dtype=np.float64) / sample_rate
    tone = amplitude * np.sin(2 * np.pi * frequency * time)
    # A second quiet tone keeps spectral summaries finite on a pure sine.
    tone = tone + 0.01 * np.sin(2 * np.pi * (frequency / 3) * time)
    samples = np.clip(tone * 32767, -32767, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(samples.tobytes())
