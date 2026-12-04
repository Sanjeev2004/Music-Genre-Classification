"""Training and feature settings from the original notebook."""

from dataclasses import asdict, dataclass, fields, replace


# Keys that change the stored arrays. A feature cache is usable only when these match.
FEATURE_CONFIG_KEYS = (
    "sample_rate",
    "duration",
    "n_mels",
    "n_mfcc",
    "hop_length",
    "n_fft",
    "img_height",
    "img_width",
)


@dataclass(frozen=True)
class Config:
    """Hyperparameters used by feature extraction, the split, and both models.

    Defaults follow the notebook that trains on full 30-second clips: a 128x128
    mel spectrogram for the CNN and a fixed tabular vector for XGBoost.
    """

    sample_rate: int = 22050
    duration: int = 30
    n_mels: int = 128
    n_mfcc: int = 40
    hop_length: int = 512
    n_fft: int = 2048
    img_height: int = 128
    img_width: int = 128
    batch_size: int = 32
    epochs: int = 50
    learning_rate: float = 3e-4
    test_size: float = 0.15
    val_size: float = 0.15
    random_state: int = 42
    xgb_n_estimators: int = 500
    xgb_max_depth: int = 6
    xgb_learning_rate: float = 0.05
    xgb_subsample: float = 0.8
    xgb_colsample_bytree: float = 0.8

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Config":
        valid = {item.name for item in fields(cls)}
        kwargs = {key: data[key] for key in valid if key in data}
        return cls(**kwargs)

    def replace(self, **updates: object) -> "Config":
        return replace(self, **updates)
