"""Command line for training, evaluation, and prediction."""

import argparse
import json
import sys
from pathlib import Path

from genre_classifier.config import Config
from genre_classifier.constants import (
    BUNDLE_FILENAME,
    CNN_FILENAME,
    FEATURES_FILENAME,
    SPLIT_FILENAME,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="genre_classifier",
        description=(
            "Train and run the GTZAN genre model: a mel-spectrogram CNN, "
            "an XGBoost model on spectral features, and a logistic-regression stack."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    train = subparsers.add_parser(
        "train",
        help="Extract features, train all three models, and score the test split.",
    )
    train.add_argument("--data-dir", type=Path, required=True)
    train.add_argument("--output-dir", type=Path, required=True)
    train.add_argument("--epochs", type=int, default=None)
    train.add_argument("--batch-size", type=int, default=None)
    train.add_argument("--xgb-estimators", type=int, default=None)
    train.add_argument("--seed", type=int, default=None)

    evaluate = subparsers.add_parser(
        "evaluate",
        help="Recompute test metrics from a directory written by train.",
    )
    evaluate.add_argument("--model-dir", type=Path, required=True)

    predict = subparsers.add_parser(
        "predict",
        help="Predict genres for wav/au files or a folder of them.",
    )
    predict.add_argument("--model-dir", type=Path, required=True)
    predict.add_argument("--audio", type=Path, nargs="+", required=True)
    predict.add_argument(
        "--json",
        action="store_true",
        help="Print a JSON list instead of text.",
    )
    return parser


def config_from_train_args(args: argparse.Namespace) -> Config:
    updates = {}
    if args.epochs is not None:
        updates["epochs"] = args.epochs
    if args.batch_size is not None:
        updates["batch_size"] = args.batch_size
    if args.xgb_estimators is not None:
        updates["xgb_n_estimators"] = args.xgb_estimators
    if args.seed is not None:
        updates["random_state"] = args.seed
    config = Config()
    if not updates:
        return config
    return config.replace(**updates)


def _positive(name: str, value: int | None) -> str | None:
    if value is None or value >= 1:
        return None
    return f"{name} must be a positive integer."


def _missing(model_dir: Path, names: tuple[str, ...]) -> str | None:
    missing = [name for name in names if not (model_dir / name).is_file()]
    if not missing:
        return None
    return (
        f"Model directory {model_dir} is missing {', '.join(missing)}. "
        "These files are written together by the train command."
    )


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "train":
            return _train(args)
        if args.command == "evaluate":
            return _evaluate(args)
        if args.command == "predict":
            return _predict(args)
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(f"Unknown command: {args.command}", file=sys.stderr)
    return 2


def _train(args: argparse.Namespace) -> int:
    for name, value in (
        ("--epochs", args.epochs),
        ("--batch-size", args.batch_size),
        ("--xgb-estimators", args.xgb_estimators),
    ):
        message = _positive(name, value)
        if message:
            print(message, file=sys.stderr)
            return 2
    if args.seed is not None and args.seed < 0:
        print("--seed must be zero or a positive integer.", file=sys.stderr)
        return 2
    if not args.data_dir.is_dir():
        print(
            f"Dataset directory not found: {args.data_dir}. "
            "Download GTZAN and pass the folder that contains one subdirectory per genre.",
            file=sys.stderr,
        )
        return 2
    from genre_classifier.train import run_train

    run_train(args.data_dir, args.output_dir, config_from_train_args(args))
    return 0


def _evaluate(args: argparse.Namespace) -> int:
    message = _missing(
        args.model_dir,
        (CNN_FILENAME, BUNDLE_FILENAME, FEATURES_FILENAME, SPLIT_FILENAME),
    )
    if message:
        print(message, file=sys.stderr)
        return 2
    from genre_classifier.evaluate import format_metrics, run_evaluate

    metrics = run_evaluate(args.model_dir)
    print(format_metrics(metrics))
    return 0


def _predict(args: argparse.Namespace) -> int:
    message = _missing(args.model_dir, (CNN_FILENAME, BUNDLE_FILENAME))
    if message:
        print(message, file=sys.stderr)
        return 2
    from genre_classifier.predict import format_prediction, predict_paths

    predictions = predict_paths(list(args.audio), args.model_dir)
    if args.json:
        payload = [
            {
                "path": item.path,
                "genre": item.genre,
                "probability": item.probability,
                "top": [{"genre": genre, "probability": probability} for genre, probability in item.top],
                "cnn_genre": item.cnn_genre,
                "xgboost_genre": item.xgboost_genre,
            }
            for item in predictions
        ]
        print(json.dumps(payload, indent=2))
        return 0
    print("\n\n".join(format_prediction(item) for item in predictions))
    return 0
