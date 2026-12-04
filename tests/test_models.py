import numpy as np

from genre_classifier.config import Config
from genre_classifier.ensemble import base_probabilities, stacked_features
from genre_classifier.models import build_cnn, build_xgb, compile_cnn


def test_cnn_architecture_matches_the_notebook():
    model = build_cnn()
    conv = [layer for layer in model.layers if layer.__class__.__name__ == "Conv2D"]
    assert [layer.filters for layer in conv] == [32, 32, 64, 64, 128, 128]
    assert [layer.kernel_size for layer in conv] == [(3, 3)] * 6
    pools = [layer for layer in model.layers if layer.__class__.__name__ == "MaxPooling2D"]
    assert len(pools) == 2
    gap = [layer for layer in model.layers if layer.__class__.__name__ == "GlobalAveragePooling2D"]
    assert len(gap) == 1
    dropouts = [layer.rate for layer in model.layers if layer.__class__.__name__ == "Dropout"]
    assert dropouts == [0.25, 0.25, 0.4, 0.5]
    dense = [layer.units for layer in model.layers if layer.__class__.__name__ == "Dense"]
    assert dense == [256, 10]
    assert model.output_shape == (None, 10)


def test_cnn_softmax_is_a_distribution():
    model = compile_cnn(build_cnn((32, 32, 1), num_classes=4), learning_rate=3e-4)
    batch = np.zeros((2, 32, 32, 1), dtype=np.float32)
    probabilities = model.predict(batch, verbose=0)
    assert probabilities.shape == (2, 4)
    assert np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5)


def test_xgboost_uses_the_notebook_hyperparameters():
    params = build_xgb(Config()).get_params()
    assert params["n_estimators"] == 500
    assert params["max_depth"] == 6
    assert params["learning_rate"] == 0.05
    assert params["subsample"] == 0.8
    assert params["colsample_bytree"] == 0.8
    assert params["eval_metric"] == "mlogloss"
    assert params["random_state"] == 42
    assert "use_label_encoder" not in params


class _ConstantModel:
    def __init__(self, probabilities: np.ndarray):
        self._probabilities = probabilities

    def predict(self, features, verbose=0):
        return np.resize(self._probabilities, (len(features), self._probabilities.shape[-1]))

    def predict_proba(self, features):
        return np.resize(self._probabilities, (len(features), self._probabilities.shape[-1]))


def test_stack_width_is_twice_the_class_count():
    cnn = _ConstantModel(np.array([[0.2, 0.3, 0.5]]))
    xgb = _ConstantModel(np.array([[0.1, 0.2, 0.7]]))
    cnn_prob, xgb_prob = base_probabilities(cnn, xgb, np.zeros((4, 8, 8, 1)), np.zeros((4, 3)))
    stacked = stacked_features(cnn_prob, xgb_prob)
    assert stacked.shape == (4, 6)
    assert np.allclose(stacked[0, :3], [0.2, 0.3, 0.5])
    assert np.allclose(stacked[0, 3:], [0.1, 0.2, 0.7])
