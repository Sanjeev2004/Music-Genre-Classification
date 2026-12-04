import subprocess
import sys
from pathlib import Path

import pytest

from genre_classifier.cli import build_parser, config_from_train_args, main

ROOT = Path(__file__).resolve().parents[1]


def test_module_help_lists_commands():
    result = subprocess.run(
        [sys.executable, "-m", "genre_classifier", "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert "train" in result.stdout
    assert "evaluate" in result.stdout
    assert "predict" in result.stdout


def test_default_cli_keeps_the_notebook_recipe():
    parser = build_parser()
    args = parser.parse_args(["train", "--data-dir", "data", "--output-dir", "artifacts"])
    config = config_from_train_args(args)
    assert config.epochs == 50
    assert config.batch_size == 32
    assert config.xgb_n_estimators == 500
    assert config.img_height == 128
    assert config.img_width == 128
    assert config.random_state == 42
    assert config.learning_rate == 3e-4

    overridden = config_from_train_args(
        parser.parse_args(
            [
                "train",
                "--data-dir",
                "data",
                "--output-dir",
                "artifacts",
                "--epochs",
                "1",
                "--xgb-estimators",
                "10",
                "--seed",
                "7",
            ]
        )
    )
    assert overridden.epochs == 1
    assert overridden.xgb_n_estimators == 10
    assert overridden.random_state == 7
    assert overridden.img_height == 128


def test_train_rejects_a_missing_directory(tmp_path: Path, capsys):
    code = main(
        [
            "train",
            "--data-dir",
            str(tmp_path / "missing"),
            "--output-dir",
            str(tmp_path / "out"),
        ]
    )
    assert code == 2
    assert "not found" in capsys.readouterr().err.lower()


def test_non_positive_epochs_are_rejected(tmp_path: Path):
    code = main(
        [
            "train",
            "--data-dir",
            str(tmp_path),
            "--output-dir",
            str(tmp_path / "out"),
            "--epochs",
            "0",
        ]
    )
    assert code == 2


def test_evaluate_and_predict_require_saved_files(tmp_path: Path):
    assert main(["evaluate", "--model-dir", str(tmp_path)]) == 2
    wav = tmp_path / "clip.wav"
    wav.write_bytes(b"")
    assert main(["predict", "--model-dir", str(tmp_path), "--audio", str(wav)]) == 2


def test_readme_and_notebook_do_not_publish_a_score_or_a_secret():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    notebook = (ROOT / "music_genre_classification.ipynb").read_text(encoding="utf-8")
    lowered = readme.lower()
    for phrase in (
        "problem",
        "dataset",
        "gtzan",
        "approach",
        "tech stack",
        "setup",
        "train",
        "evaluate",
        "predict",
        "limitation",
        "future",
    ):
        assert phrase in lowered
    assert "%" not in readme
    for banned in ("kaggle.json", "files.upload", "/root/.kaggle", "use_label_encoder"):
        assert banned not in notebook
    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    for entry in ("kaggle.json", "*.wav", "artifacts/", ".venv/"):
        assert entry in gitignore
