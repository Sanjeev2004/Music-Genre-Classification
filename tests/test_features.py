from pathlib import Path

import numpy as np
import pytest

from genre_classifier.config import Config
from genre_classifier.data import extract_dataset, iter_clips
from genre_classifier.features import extract_features, feature_dim, feature_names
from tests.wavutil import write_sine


def test_default_feature_layout_matches_the_notebook_vector():
    config = Config()
    names = feature_names(config)
    assert feature_dim(config) == 157
    assert len(names) == 3 * 40 + 12 * 2 + 7 + 6
    assert names[0] == "mfcc_mean_0"
    assert names[-1] == "rolloff_std"
    assert names.count("contrast_mean_0") == 1


def test_extract_features_shapes_on_a_synthetic_clip(tmp_path: Path):
    path = tmp_path / "tone.wav"
    write_sine(path, frequency=440, seconds=1.0)
    mel, vector = extract_features(path, Config())
    assert mel.shape == (128, 128, 1)
    assert mel.dtype == np.float32
    assert vector.shape == (157,)
    assert vector.dtype == np.float32
    assert np.isfinite(mel).all()
    assert np.isfinite(vector).all()
    assert float(mel.min()) >= -1e-3
    assert float(mel.max()) <= 1 + 1e-3


def test_clip_listing_is_sorted_and_ignores_other_files(tmp_path: Path):
    write_sine(tmp_path / "jazz" / "jazz.00002.wav", 440)
    write_sine(tmp_path / "jazz" / "jazz.00000.wav", 220)
    write_sine(tmp_path / "blues" / "blues.00000.wav", 110)
    (tmp_path / "jazz" / "notes.txt").write_text("ignore", encoding="utf-8")
    (tmp_path / "__MACOSX").mkdir()
    (tmp_path / "__MACOSX" / "junk.wav").write_bytes(b"nope")

    clips = iter_clips(tmp_path)
    assert [path.name for _genre, path in clips] == [
        "blues.00000.wav",
        "jazz.00000.wav",
        "jazz.00002.wav",
    ]
    assert [genre for genre, _path in clips] == ["blues", "jazz", "jazz"]


def test_unreadable_clip_is_skipped(tmp_path: Path):
    write_sine(tmp_path / "rock" / "rock.00000.wav", 330)
    (tmp_path / "rock" / "rock.00001.wav").write_bytes(b"this is not audio")
    dataset = extract_dataset(tmp_path, Config(img_height=32, img_width=32, n_mels=32), progress=False)
    assert dataset.labels.tolist() == ["rock"]
    assert len(dataset.skipped) == 1
    assert dataset.skipped[0]["path"] == "rock/rock.00001.wav"


def test_missing_dataset_directory_explains_the_layout(tmp_path: Path):
    missing = tmp_path / "no-such-genres"
    with pytest.raises(FileNotFoundError, match="one subdirectory per genre"):
        iter_clips(missing)
