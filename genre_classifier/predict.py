"""Predict a genre for audio files with a saved stacking model."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from genre_classifier.artifacts import as_class_index, class_names, load_bundle, load_cnn
from genre_classifier.config import Config
from genre_classifier.constants import AUDIO_SUFFIXES, BUNDLE_FILENAME, CNN_FILENAME
from genre_classifier.ensemble import base_probabilities
from genre_classifier.features import extract_features


@dataclass(frozen=True)
class Prediction:
    path: str
    genre: str
    probability: float
    top: tuple[tuple[str, float], ...]
    cnn_genre: str
    xgboost_genre: str


def collect_audio(paths: list[Path]) -> list[Path]:
    """Expand files and directories into a list of audio paths."""
    files: list[Path] = []
    missing: list[Path] = []
    for path in paths:
        path = Path(path)
        if path.is_dir():
            found = sorted(
                candidate
                for candidate in path.rglob("*")
                if candidate.is_file()
                and candidate.suffix.lower() in AUDIO_SUFFIXES
                and not candidate.name.startswith(".")
            )
            if not found:
                missing.append(path)
            files.extend(found)
        elif path.is_file():
            files.append(path)
        else:
            missing.append(path)
    if missing:
        joined = ", ".join(str(item) for item in missing)
        raise FileNotFoundError(f"Audio path not found or empty: {joined}")
    if not files:
        raise FileNotFoundError("No audio files were provided.")
    return files


def predict_file(path: Path, cnn, bundle: dict) -> Prediction:
    """Classify one clip with the same features used in training."""
    config = Config.from_dict(bundle["config"])
    mel_image, features = extract_features(path, config)
    expected = len(bundle["feature_names"])
    if features.shape[0] != expected:
        raise RuntimeError(
            f"This clip produced {features.shape[0]} features; the saved model expects {expected}."
        )
    names = class_names(bundle)
    encoder = bundle["label_encoder"]
    scaled = bundle["scaler"].transform(features.reshape(1, -1))
    mel_batch = mel_image[np.newaxis, ...].astype(np.float32)
    cnn_prob, xgb_prob = base_probabilities(cnn, bundle["xgb_model"], mel_batch, scaled)
    meta_input = np.hstack([cnn_prob, xgb_prob])
    meta = bundle["meta_learner"]
    _require_complete_classes(meta.classes_, len(names), "stacking model")
    _require_complete_classes(bundle["xgb_model"].classes_, len(names), "XGBoost model")

    stacked_id = as_class_index(meta.predict(meta_input))
    probabilities = np.asarray(meta.predict_proba(meta_input)[0], dtype=np.float64)
    order = np.argsort(probabilities)[::-1]
    top_k = min(3, len(order))
    top = tuple((names[int(index)], float(probabilities[int(index)])) for index in order[:top_k])
    cnn_id = int(np.argmax(cnn_prob, axis=1)[0])
    xgb_id = as_class_index(bundle["xgb_model"].predict(scaled))
    return Prediction(
        path=str(path),
        genre=names[stacked_id],
        probability=float(probabilities[stacked_id]),
        top=top,
        cnn_genre=names[cnn_id],
        xgboost_genre=str(encoder.inverse_transform([xgb_id])[0]),
    )


def predict_paths(paths: list[Path], model_dir: Path) -> list[Prediction]:
    model_dir = Path(model_dir)
    bundle = load_bundle(model_dir / BUNDLE_FILENAME)
    cnn = load_cnn(model_dir / CNN_FILENAME)
    return [predict_file(path, cnn, bundle) for path in collect_audio(paths)]


def format_prediction(prediction: Prediction) -> str:
    lines = [
        f"File: {prediction.path}",
        f"CNN genre: {prediction.cnn_genre}",
        f"XGBoost genre: {prediction.xgboost_genre}",
        f"Stacking genre: {prediction.genre}",
        f"Stacking probability: {prediction.probability * 100:.1f}%",
        "Top predictions:",
    ]
    for rank, (genre, probability) in enumerate(prediction.top, start=1):
        lines.append(f"  {rank}. {genre:<12} {probability * 100:.1f}%")
    return "\n".join(lines)


def _require_complete_classes(classes, n_classes: int, model_name: str) -> None:
    observed = np.asarray(classes)
    if not np.array_equal(observed, np.arange(n_classes)):
        raise RuntimeError(
            f"The {model_name} does not have one column for every genre. Train again with enough clips per genre."
        )
