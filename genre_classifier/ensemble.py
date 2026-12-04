"""Stack CNN and XGBoost probabilities for the logistic-regression meta-learner."""

import numpy as np


def base_probabilities(cnn, xgb_model, mel_images: np.ndarray, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Class probabilities from both base models, columns aligned to class id."""
    cnn_prob = np.asarray(cnn.predict(mel_images, verbose=0), dtype=np.float64)
    xgb_prob = np.asarray(xgb_model.predict_proba(features), dtype=np.float64)
    if cnn_prob.shape != xgb_prob.shape:
        raise RuntimeError(
            "CNN probabilities have shape "
            f"{cnn_prob.shape} and XGBoost probabilities have shape {xgb_prob.shape}."
        )
    if cnn_prob.ndim != 2:
        raise RuntimeError(f"Expected a 2-D probability matrix, got shape {cnn_prob.shape}.")
    return cnn_prob, xgb_prob


def stacked_features(cnn_prob: np.ndarray, xgb_prob: np.ndarray) -> np.ndarray:
    """Concatenate the two probability vectors. Width is ``2 * n_classes``."""
    return np.hstack([cnn_prob, xgb_prob])
