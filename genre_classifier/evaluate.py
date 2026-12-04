"""Test-split metrics for the CNN, XGBoost, and the stacking model."""

import json
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from genre_classifier.artifacts import class_names, load_bundle, load_cnn
from genre_classifier.config import Config
from genre_classifier.constants import (
    BUNDLE_FILENAME,
    CNN_FILENAME,
    CONFUSION_FILENAME,
    FEATURES_FILENAME,
    METRICS_FILENAME,
    SPLIT_FILENAME,
)
from genre_classifier.data import feature_config_mismatch, load_features, load_split
from genre_classifier.ensemble import base_probabilities

NOTES = [
    "Accuracies, the classification report, and the confusion matrices are computed on the held-out test split saved with this training run.",
    "The logistic regression is fit on validation-set probabilities. That validation split also drives CNN early stopping, so a validation score for the stack is not an unbiased test and is not written here.",
]


def _builtin(value):
    if isinstance(value, dict):
        return {str(key): _builtin(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_builtin(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.integer):
        return int(value)
    return value


def _report(y_true: np.ndarray, y_pred: np.ndarray, names: list[str]) -> dict:
    labels = list(range(len(names)))
    return classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=names,
        output_dict=True,
        zero_division=0,
    )


def _matrix(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    return confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))


def score_split(
    cnn,
    xgb_model,
    meta_learner,
    mel_images: np.ndarray,
    features: np.ndarray,
    y_true: np.ndarray,
    names: list[str],
) -> dict:
    """Score one split. ``features`` must already be scaled with the train scaler."""
    cnn_prob, xgb_prob = base_probabilities(cnn, xgb_model, mel_images, features)
    y_cnn = np.argmax(cnn_prob, axis=1)
    y_xgb = np.asarray(xgb_model.predict(features)).astype(int)
    y_stack = np.asarray(meta_learner.predict(np.hstack([cnn_prob, xgb_prob]))).astype(int)
    n_classes = len(names)
    return {
        "test_size": int(len(y_true)),
        "classes": names,
        "test_accuracy": {
            "cnn": float(accuracy_score(y_true, y_cnn)),
            "xgboost": float(accuracy_score(y_true, y_xgb)),
            "stacking": float(accuracy_score(y_true, y_stack)),
        },
        "classification_report": {
            "cnn": _report(y_true, y_cnn, names),
            "xgboost": _report(y_true, y_xgb, names),
            "stacking": _report(y_true, y_stack, names),
        },
        "confusion_matrix": {
            "cnn": _matrix(y_true, y_cnn, n_classes).tolist(),
            "xgboost": _matrix(y_true, y_xgb, n_classes).tolist(),
            "stacking": _matrix(y_true, y_stack, n_classes).tolist(),
        },
        "notes": list(NOTES),
    }


def save_confusion_figure(path: Path, metrics: dict) -> None:
    import matplotlib.pyplot as plt
    import seaborn as sns

    names = metrics["classes"]
    accuracies = metrics["test_accuracy"]
    titles = (
        ("cnn", "CNN"),
        ("xgboost", "XGBoost"),
        ("stacking", "Stacking"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for axis, (key, title) in zip(axes, titles):
        matrix = np.asarray(metrics["confusion_matrix"][key])
        sns.heatmap(
            matrix,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=names,
            yticklabels=names,
            ax=axis,
            cbar=False,
        )
        percent = accuracies[key] * 100
        axis.set_title(f"{title} ({percent:.1f}%)")
        axis.set_xlabel("Predicted")
        axis.set_ylabel("True")
        axis.tick_params(axis="x", rotation=45)
    fig.suptitle("Test-split confusion matrices")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def write_metrics(model_dir: Path, metrics: dict) -> Path:
    payload = _builtin(metrics)
    path = Path(model_dir) / METRICS_FILENAME
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    save_confusion_figure(Path(model_dir) / CONFUSION_FILENAME, payload)
    return path


def format_metrics(metrics: dict) -> str:
    accuracy = metrics["test_accuracy"]
    lines = [
        f"CNN test accuracy:      {accuracy['cnn']:.4f}",
        f"XGBoost test accuracy:  {accuracy['xgboost']:.4f}",
        f"Stacking test accuracy: {accuracy['stacking']:.4f}",
        "",
        "Stacking classification report (test split):",
        _text_report(metrics),
    ]
    return "\n".join(lines)


def _text_report(metrics: dict) -> str:
    names = metrics["classes"]
    report = metrics["classification_report"]["stacking"]
    header = f"{'genre':<16}{'precision':>10}{'recall':>10}{'f1':>10}{'support':>10}"
    rows = [header]
    for name in names:
        row = report[name]
        rows.append(
            f"{name:<16}{row['precision']:>10.4f}{row['recall']:>10.4f}"
            f"{row['f1-score']:>10.4f}{int(row['support']):>10d}"
        )
    overall = report["weighted avg"]
    rows.append(
        f"{'weighted avg':<16}{overall['precision']:>10.4f}{overall['recall']:>10.4f}"
        f"{overall['f1-score']:>10.4f}{int(overall['support']):>10d}"
    )
    return "\n".join(rows)


def run_evaluate(model_dir: Path) -> dict:
    """Reload a training run and recompute test metrics from the saved split."""
    model_dir = Path(model_dir)
    dataset, saved_config = load_features(model_dir / FEATURES_FILENAME)
    bundle = load_bundle(model_dir / BUNDLE_FILENAME)
    mismatched = feature_config_mismatch(saved_config, bundle["config"])
    if mismatched:
        raise RuntimeError(
            "Feature cache does not match the saved model config "
            f"for: {', '.join(mismatched)}."
        )
    _train_idx, _val_idx, test_idx = load_split(model_dir / SPLIT_FILENAME)
    scaler = bundle["scaler"]
    names = class_names(bundle)
    config = Config.from_dict(bundle["config"])
    if dataset.features.shape[1] != len(bundle["feature_names"]):
        raise RuntimeError(
            "Saved feature width "
            f"{dataset.features.shape[1]} does not match the model "
            f"({len(bundle['feature_names'])})."
        )
    if dataset.mel_images.shape[1:3] != (config.img_height, config.img_width):
        raise RuntimeError("Saved mel images do not match the model input size.")

    x_test = scaler.transform(dataset.features[test_idx])
    cnn = load_cnn(model_dir / CNN_FILENAME)
    metrics = score_split(
        cnn,
        bundle["xgb_model"],
        bundle["meta_learner"],
        dataset.mel_images[test_idx],
        x_test,
        _labels_as_index(dataset.labels[test_idx], bundle["label_encoder"]),
        names,
    )
    write_metrics(model_dir, metrics)
    return metrics


def _labels_as_index(labels: np.ndarray, encoder) -> np.ndarray:
    return encoder.transform(labels).astype(int)
