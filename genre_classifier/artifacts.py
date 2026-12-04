"""Save and load the CNN plus the scikit-learn / XGBoost bundle."""

from pathlib import Path

import joblib
import numpy as np

from genre_classifier.constants import BUNDLE_FILENAME, BUNDLE_VERSION, CNN_FILENAME


def save_bundle(path: Path, bundle: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)


def load_bundle(path: Path) -> dict:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Model bundle not found: {path}. Train first, then pass that output directory."
        )
    bundle = joblib.load(path)
    if bundle.get("format_version") != BUNDLE_VERSION:
        raise RuntimeError(
            f"Unrecognized model bundle in {path}. Train again with this version of the code."
        )
    required = {
        "xgb_model",
        "meta_learner",
        "scaler",
        "label_encoder",
        "config",
        "feature_names",
    }
    missing = required - set(bundle)
    if missing:
        raise RuntimeError(f"Model bundle is missing keys: {sorted(missing)}")
    return bundle


def save_cnn(model, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save(path)


def load_cnn(path: Path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"CNN file not found: {path}. Expected {CNN_FILENAME} from the train command."
        )
    import tensorflow as tf

    return tf.keras.models.load_model(path)


def model_files(model_dir: Path) -> tuple[Path, Path]:
    model_dir = Path(model_dir)
    return model_dir / CNN_FILENAME, model_dir / BUNDLE_FILENAME


def class_names(bundle: dict) -> list[str]:
    return [str(label) for label in bundle["label_encoder"].classes_]


def as_class_index(value) -> int:
    return int(np.asarray(value).reshape(-1)[0])
