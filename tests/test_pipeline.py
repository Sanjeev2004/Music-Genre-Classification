import json
from pathlib import Path

import joblib
import numpy as np

from genre_classifier.cli import main
from genre_classifier.config import Config
from genre_classifier.constants import BUNDLE_FILENAME, CNN_FILENAME, METRICS_FILENAME
from genre_classifier.train import run_train
from tests.wavutil import write_sine


def _write_genre_tree(root: Path) -> Path:
    frequencies = {"blues": 220.0, "jazz": 440.0, "metal": 880.0}
    for genre, frequency in frequencies.items():
        for index in range(8):
            write_sine(root / genre / f"{genre}.{index:05d}.wav", frequency + index)
    return root


def test_train_evaluate_and_predict_on_synthetic_audio(tmp_path: Path, capsys):
    data_dir = _write_genre_tree(tmp_path / "genres")
    output_dir = tmp_path / "artifacts"
    config = Config(
        img_height=32,
        img_width=32,
        n_mels=32,
        epochs=1,
        batch_size=4,
        xgb_n_estimators=5,
        test_size=0.25,
        val_size=0.25,
    )
    result = run_train(data_dir, output_dir, config, verbose=0, progress=False)

    metrics = result["metrics"]
    for name, accuracy in metrics["test_accuracy"].items():
        assert 0.0 <= accuracy <= 1.0, name
    assert metrics["test_size"] > 0
    assert metrics["classes"] == ["blues", "jazz", "metal"]
    for key in ("cnn", "xgboost", "stacking"):
        matrix = np.asarray(metrics["confusion_matrix"][key])
        assert matrix.shape == (3, 3)
        assert int(matrix.sum()) == metrics["test_size"]
        assert set(metrics["classification_report"][key]) >= {"blues", "jazz", "metal"}

    saved = json.loads((output_dir / METRICS_FILENAME).read_text(encoding="utf-8"))
    assert saved["test_accuracy"]["stacking"] == metrics["test_accuracy"]["stacking"]
    assert (output_dir / "confusion_matrices.png").is_file()
    assert (output_dir / CNN_FILENAME).is_file()

    summary = result["summary"]
    assert summary["clips_used"] == 24
    assert summary["clips_skipped"] == []
    assert summary["tabular_feature_count"] == 3 * 40 + 12 * 2 + 7 + 6
    assert summary["validation"]["cnn_best_epoch"] == 1
    assert "metrics.json" in summary["validation"]["note"]

    bundle = joblib.load(output_dir / BUNDLE_FILENAME)
    features = np.load(output_dir / "features.npz")["features"]
    train_idx = np.load(output_dir / "split_indices.npz")["train"]
    np.testing.assert_allclose(
        bundle["scaler"].mean_,
        features[train_idx].mean(axis=0),
        atol=1e-4,
    )
    split = np.load(output_dir / "split_indices.npz")
    combined = np.concatenate([split["train"], split["val"], split["test"]])
    assert sorted(combined.tolist()) == list(range(24))

    capsys.readouterr()
    sample = next((data_dir / "jazz").glob("*.wav"))
    assert main(["predict", "--model-dir", str(output_dir), "--audio", str(sample), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload[0]["genre"] in {"blues", "jazz", "metal"}
    assert 0.0 <= payload[0]["probability"] <= 1.0
    top = [item["probability"] for item in payload[0]["top"]]
    assert top == sorted(top, reverse=True)
    assert payload[0]["cnn_genre"] in {"blues", "jazz", "metal"}
    assert payload[0]["xgboost_genre"] in {"blues", "jazz", "metal"}

    assert main(["evaluate", "--model-dir", str(output_dir)]) == 0
