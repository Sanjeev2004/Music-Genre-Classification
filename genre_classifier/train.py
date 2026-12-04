"""Train the CNN, XGBoost, and the validation-set stacking model."""

import json
import os
import platform
import random
from pathlib import Path

import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler

from genre_classifier.artifacts import save_bundle, save_cnn
from genre_classifier.config import Config
from genre_classifier.constants import (
    BUNDLE_FILENAME,
    BUNDLE_VERSION,
    CNN_FILENAME,
    FEATURES_FILENAME,
    SPLIT_FILENAME,
    SUMMARY_FILENAME,
)
from genre_classifier.data import extract_dataset, save_features, save_split
from genre_classifier.ensemble import base_probabilities, stacked_features
from genre_classifier.evaluate import format_metrics, run_evaluate
from genre_classifier.features import feature_names
from genre_classifier.models import build_cnn, build_xgb, compile_cnn, training_callbacks
from genre_classifier.split import assert_classes_present, split_indices


def set_seeds(seed: int) -> None:
    """Seed Python, NumPy, and TensorFlow.

    The split and the estimators also take ``random_state`` directly. Bit-exact
    repeats still depend on the CPU, on TensorFlow's oneDNN kernels, and on
    XGBoost's thread count.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    import tensorflow as tf

    tf.keras.utils.set_random_seed(seed)
    tf.random.set_seed(seed)


def library_versions() -> dict[str, str]:
    import librosa
    import sklearn
    import tensorflow as tf
    import xgboost
    from skimage import __version__ as skimage_version

    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "tensorflow": tf.__version__,
        "scikit_learn": sklearn.__version__,
        "xgboost": xgboost.__version__,
        "librosa": librosa.__version__,
        "scikit_image": skimage_version,
    }


def _history(history, *keys: str) -> list[float]:
    for key in keys:
        if key in history.history:
            return [float(value) for value in history.history[key]]
    found = ", ".join(history.history)
    raise KeyError(f"None of {keys} are in the training history. Found: {found}")


def _fit_meta_learner(cnn, xgb_model, mel_val, x_val, y_val, random_state: int):
    from sklearn.linear_model import LogisticRegression

    cnn_prob, xgb_prob = base_probabilities(cnn, xgb_model, mel_val, x_val)
    meta_x = stacked_features(cnn_prob, xgb_prob)
    meta = LogisticRegression(
        max_iter=1000,
        C=1.0,
        solver="lbfgs",
        random_state=random_state,
    )
    meta.fit(meta_x, y_val)
    n_classes = cnn_prob.shape[1]
    if not np.array_equal(np.asarray(xgb_model.classes_), np.arange(n_classes)):
        raise RuntimeError("XGBoost classes are not 0..n-1. Encode labels before training.")
    if not np.array_equal(np.asarray(meta.classes_), np.arange(n_classes)):
        raise RuntimeError(
            "The validation split did not contain every genre, so the stacking model is incomplete."
        )
    return meta


def run_train(
    data_dir: Path,
    output_dir: Path,
    config: Config | None = None,
    verbose: int = 2,
    progress: bool = True,
) -> dict:
    """Extract features, fit all three models, and write test metrics.

    The meta-learner is trained on the base models' validation probabilities,
    which is the notebook's stacking procedure. Test clips are unused until
    evaluation.
    """
    config = config or Config()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    set_seeds(config.random_state)

    dataset = extract_dataset(data_dir, config, progress=progress)
    if dataset.skipped:
        print(
            f"Skipped {len(dataset.skipped)} unreadable file(s). "
            f"Details are in {SUMMARY_FILENAME}."
        )
    save_features(output_dir / FEATURES_FILENAME, dataset, config)

    encoder = LabelEncoder()
    y = encoder.fit_transform(dataset.labels)
    n_classes = len(encoder.classes_)
    names = [str(label) for label in encoder.classes_]
    train_idx, val_idx, test_idx = split_indices(
        y, config.test_size, config.val_size, config.random_state
    )
    for split_name, index in ("train", train_idx), ("validation", val_idx), ("test", test_idx):
        if len(index) == 0:
            raise RuntimeError(f"The {split_name} split is empty.")
        assert_classes_present(y, index, split_name, n_classes)
    save_split(output_dir / SPLIT_FILENAME, train_idx, val_idx, test_idx)

    scaler = StandardScaler()
    x_train = scaler.fit_transform(dataset.features[train_idx])
    x_val = scaler.transform(dataset.features[val_idx])

    import tensorflow as tf

    y_train_cat = tf.keras.utils.to_categorical(y[train_idx], num_classes=n_classes)
    y_val_cat = tf.keras.utils.to_categorical(y[val_idx], num_classes=n_classes)
    cnn = compile_cnn(
        build_cnn((config.img_height, config.img_width, 1), n_classes),
        config.learning_rate,
    )
    history = cnn.fit(
        dataset.mel_images[train_idx],
        y_train_cat,
        validation_data=(dataset.mel_images[val_idx], y_val_cat),
        epochs=config.epochs,
        batch_size=config.batch_size,
        callbacks=training_callbacks(verbose),
        shuffle=True,
        verbose=verbose,
    )
    val_accuracy = _history(history, "val_accuracy", "val_acc")
    best_epoch = int(np.argmax(val_accuracy)) + 1

    xgb_model = build_xgb(config)
    xgb_model.fit(
        x_train,
        y[train_idx],
        eval_set=[(x_val, y[val_idx])],
        verbose=False,
    )
    xgb_val_accuracy = float(np.mean(xgb_model.predict(x_val) == y[val_idx]))
    meta = _fit_meta_learner(
        cnn,
        xgb_model,
        dataset.mel_images[val_idx],
        x_val,
        y[val_idx],
        config.random_state,
    )

    save_cnn(cnn, output_dir / CNN_FILENAME)
    save_bundle(
        output_dir / BUNDLE_FILENAME,
        {
            "format_version": BUNDLE_VERSION,
            "xgb_model": xgb_model,
            "meta_learner": meta,
            "scaler": scaler,
            "label_encoder": encoder,
            "config": config.to_dict(),
            "feature_names": feature_names(config),
        },
    )

    counts = {
        str(genre): int(count)
        for genre, count in zip(*np.unique(dataset.labels, return_counts=True))
    }
    summary = {
        "clips_used": int(len(dataset.labels)),
        "clips_skipped": dataset.skipped,
        "clips_per_genre": counts,
        "classes": names,
        "split_sizes": {
            "train": int(len(train_idx)),
            "validation": int(len(val_idx)),
            "test": int(len(test_idx)),
        },
        "tabular_feature_count": int(dataset.features.shape[1]),
        "validation": {
            "cnn_best_val_accuracy": float(val_accuracy[best_epoch - 1]),
            "cnn_best_epoch": best_epoch,
            "xgboost_val_accuracy": xgb_val_accuracy,
            "note": "Validation scores select the CNN checkpoint and fit the stacking model. Report the test scores in metrics.json.",
        },
        "config": config.to_dict(),
        "library_versions": library_versions(),
        "artifacts": {
            "cnn": CNN_FILENAME,
            "bundle": BUNDLE_FILENAME,
            "features": FEATURES_FILENAME,
            "split": SPLIT_FILENAME,
        },
    }
    (output_dir / SUMMARY_FILENAME).write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    metrics = run_evaluate(output_dir)
    print(format_metrics(metrics))
    print(f"Wrote metrics to {output_dir / 'metrics.json'}")
    return {"metrics": metrics, "summary": summary, "output_dir": str(output_dir)}
