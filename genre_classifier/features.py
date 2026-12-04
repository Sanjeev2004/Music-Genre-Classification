"""Mel spectrograms and the tabular vector used by XGBoost.

The vector layout is the full-clip extractor from the notebook:

* 40 MFCCs, each summarized by mean, standard deviation, and max (120)
* 12 chroma coefficients, mean and standard deviation (24)
* 7 spectral-contrast bands, mean only (7)
* zero-crossing rate, RMS energy, and spectral rolloff, mean and standard deviation (6)

That is 157 numbers. An earlier notebook cell also cut each clip into three
10-second segments. Those arrays were overwritten before training, and a
segment-level split can place the same recording in both train and test, so
this module keeps one vector per file.
"""

from pathlib import Path

import librosa
import numpy as np
from skimage.transform import resize

from genre_classifier.config import Config

N_CHROMA = 12
N_CONTRAST_BANDS = 6
N_CONTRAST = N_CONTRAST_BANDS + 1


def feature_names(config: Config | None = None) -> list[str]:
    """Column names for the tabular vector, in extractor order."""
    config = config or Config()
    names: list[str] = []
    for stat in ("mean", "std", "max"):
        names.extend(f"mfcc_{stat}_{index}" for index in range(config.n_mfcc))
    for stat in ("mean", "std"):
        names.extend(f"chroma_{stat}_{index}" for index in range(N_CHROMA))
    names.extend(f"contrast_mean_{index}" for index in range(N_CONTRAST))
    names.extend(
        ["zcr_mean", "zcr_std", "rms_mean", "rms_std", "rolloff_mean", "rolloff_std"]
    )
    return names


def feature_dim(config: Config | None = None) -> int:
    return len(feature_names(config))


def load_audio(path: Path, config: Config) -> np.ndarray:
    """Load the first ``config.duration`` seconds as mono audio at ``sample_rate``."""
    audio, _sample_rate = librosa.load(
        path,
        sr=config.sample_rate,
        duration=config.duration,
        mono=True,
    )
    if audio.size == 0:
        raise ValueError(f"No samples decoded from {path}")
    return np.asarray(audio, dtype=np.float32)


def mel_spectrogram_image(audio: np.ndarray, sample_rate: int, config: Config) -> np.ndarray:
    """Return a single-channel mel image normalized to about [0, 1], shape (H, W, 1)."""
    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=sample_rate,
        n_mels=config.n_mels,
        n_fft=config.n_fft,
        hop_length=config.hop_length,
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)
    mel_norm = (mel_db - mel_db.min()) / (mel_db.max() - mel_db.min() + 1e-6)
    image = resize(
        mel_norm,
        (config.img_height, config.img_width),
        anti_aliasing=True,
    )
    image = image[..., np.newaxis].astype(np.float32)
    if image.shape != (config.img_height, config.img_width, 1):
        raise RuntimeError(f"Unexpected mel image shape {image.shape}")
    return image


def tabular_features(audio: np.ndarray, sample_rate: int, config: Config) -> np.ndarray:
    """Summarize one clip into the fixed XGBoost vector."""
    hop = config.hop_length
    mfcc = librosa.feature.mfcc(
        y=audio, sr=sample_rate, n_mfcc=config.n_mfcc, hop_length=hop
    )
    chroma = librosa.feature.chroma_stft(
        y=audio, sr=sample_rate, hop_length=hop, n_chroma=N_CHROMA
    )
    contrast = librosa.feature.spectral_contrast(
        y=audio,
        sr=sample_rate,
        hop_length=hop,
        n_bands=N_CONTRAST_BANDS,
    )
    zcr = librosa.feature.zero_crossing_rate(audio, hop_length=hop)
    rms = librosa.feature.rms(y=audio, hop_length=hop)
    rolloff = librosa.feature.spectral_rolloff(y=audio, sr=sample_rate, hop_length=hop)

    vector = np.concatenate(
        [
            np.mean(mfcc, axis=1),
            np.std(mfcc, axis=1),
            np.max(mfcc, axis=1),
            np.mean(chroma, axis=1),
            np.std(chroma, axis=1),
            np.mean(contrast, axis=1),
            [np.mean(zcr), np.std(zcr)],
            [np.mean(rms), np.std(rms)],
            [np.mean(rolloff), np.std(rolloff)],
        ]
    ).astype(np.float32)
    expected = feature_dim(config)
    if vector.shape != (expected,):
        raise RuntimeError(
            f"Tabular feature length is {vector.shape[0]}, expected {expected}."
        )
    return vector


def extract_features(path: Path, config: Config | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Extract the CNN image and the XGBoost vector for one audio file.

    Returns
    -------
    mel_image :
        float32 array of shape ``(img_height, img_width, 1)``.
    features :
        float32 vector whose names are ``feature_names(config)``.
    """
    config = config or Config()
    audio = load_audio(Path(path), config)
    mel_image = mel_spectrogram_image(audio, config.sample_rate, config)
    features = tabular_features(audio, config.sample_rate, config)
    if not np.isfinite(mel_image).all() or not np.isfinite(features).all():
        raise ValueError(f"Non-finite features for {path}")
    return mel_image, features
