"""Read a GTZAN-style folder and cache the extracted arrays."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from tqdm import tqdm

from genre_classifier.config import FEATURE_CONFIG_KEYS, Config
from genre_classifier.constants import AUDIO_SUFFIXES
from genre_classifier.features import extract_features


@dataclass
class GenreDataset:
    mel_images: np.ndarray
    features: np.ndarray
    labels: np.ndarray
    paths: np.ndarray
    skipped: list[dict[str, str]]


def iter_clips(data_dir: Path) -> list[tuple[str, Path]]:
    """Return ``(genre, path)`` pairs sorted by genre and filename.

    ``os.listdir`` order depends on the filesystem. Sorting makes the row order
    of a later split stable on another machine.
    """
    data_dir = Path(data_dir)
    if not data_dir.is_dir():
        raise FileNotFoundError(
            f"Dataset directory not found: {data_dir}. "
            "Download GTZAN and pass the folder that contains one subdirectory per genre."
        )

    clips: list[tuple[str, Path]] = []
    genre_dirs = sorted(
        path
        for path in data_dir.iterdir()
        if path.is_dir() and not path.name.startswith(".") and path.name != "__MACOSX"
    )
    for genre_dir in genre_dirs:
        for audio_path in sorted(genre_dir.iterdir()):
            if not audio_path.is_file():
                continue
            if audio_path.suffix.lower() not in AUDIO_SUFFIXES:
                continue
            clips.append((genre_dir.name, audio_path))

    if not clips:
        raise FileNotFoundError(
            f"No .wav or .au files under {data_dir}. "
            "Expected one subdirectory per genre, with audio clips inside."
        )
    return clips


def extract_dataset(
    data_dir: Path,
    config: Config | None = None,
    progress: bool = True,
) -> GenreDataset:
    """Extract features for every readable clip. Unreadable files are skipped."""
    config = config or Config()
    clips = iter_clips(data_dir)
    data_dir = Path(data_dir)
    mel_images: list[np.ndarray] = []
    features: list[np.ndarray] = []
    labels: list[str] = []
    paths: list[str] = []
    skipped: list[dict[str, str]] = []

    iterator = tqdm(clips, desc="Extracting features", disable=not progress)
    for genre, audio_path in iterator:
        relative = audio_path.relative_to(data_dir).as_posix()
        try:
            mel_image, vector = extract_features(audio_path, config)
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception as exc:
            skipped.append({"path": relative, "error": f"{type(exc).__name__}: {exc}"})
            continue
        mel_images.append(mel_image)
        features.append(vector)
        labels.append(genre)
        paths.append(relative)

    if not mel_images:
        first = skipped[0]["error"] if skipped else "no files"
        raise RuntimeError(
            f"Every audio file under {data_dir} failed to load. First error: {first}"
        )

    return GenreDataset(
        mel_images=np.stack(mel_images).astype(np.float32),
        features=np.stack(features).astype(np.float32),
        labels=np.asarray(labels),
        paths=np.asarray(paths),
        skipped=skipped,
    )


def save_features(path: Path, dataset: GenreDataset, config: Config) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(config.to_dict())
    if len(payload) > 4000:
        raise RuntimeError("Config JSON does not fit in the feature cache.")
    np.savez_compressed(
        path,
        mel_images=dataset.mel_images,
        features=dataset.features,
        labels=np.asarray(dataset.labels, dtype="U64"),
        paths=np.asarray(dataset.paths, dtype="U512"),
        config_json=np.array([payload], dtype="U4096"),
    )


def load_features(path: Path) -> tuple[GenreDataset, dict]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Feature cache not found: {path}. It is written by the train command."
        )
    with np.load(path, allow_pickle=False) as data:
        config = json.loads(np.asarray(data["config_json"]).reshape(-1)[0].item())
        dataset = GenreDataset(
            mel_images=np.asarray(data["mel_images"], dtype=np.float32),
            features=np.asarray(data["features"], dtype=np.float32),
            labels=np.asarray(data["labels"]).astype(str),
            paths=np.asarray(data["paths"]).astype(str),
            skipped=[],
        )
    return dataset, config


def save_split(path: Path, train: np.ndarray, val: np.ndarray, test: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        train=np.asarray(train, dtype=np.int64),
        val=np.asarray(val, dtype=np.int64),
        test=np.asarray(test, dtype=np.int64),
    )


def load_split(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Split file not found: {path}. It is written by the train command."
        )
    with np.load(path, allow_pickle=False) as data:
        return (
            np.asarray(data["train"], dtype=np.int64),
            np.asarray(data["val"], dtype=np.int64),
            np.asarray(data["test"], dtype=np.int64),
        )


def feature_config_mismatch(saved: dict, current: dict) -> list[str]:
    mismatched = []
    for key in FEATURE_CONFIG_KEYS:
        if saved.get(key) != current.get(key):
            mismatched.append(key)
    return mismatched
