"""CNN and XGBoost models from the notebook."""

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import tensorflow as tf
from xgboost import XGBClassifier

from genre_classifier.config import Config


def build_cnn(input_shape: tuple[int, int, int] = (128, 128, 1), num_classes: int = 10) -> tf.keras.Model:
    """Three convolutional blocks, global average pooling, and a softmax head.

    This is the ``GenreCNN`` cell: 32, 64, and 128 filters, dropout 0.25 / 0.25 / 0.4,
    then a 256-unit dense layer with dropout 0.5. The training cell that actually
    runs does not augment spectrograms, so this builder does not add augmentation.
    """
    inputs = tf.keras.layers.Input(shape=input_shape)
    x = inputs
    filters = (32, 64, 128)
    dropouts = (0.25, 0.25, 0.4)
    for index, (width, dropout) in enumerate(zip(filters, dropouts)):
        x = tf.keras.layers.Conv2D(width, (3, 3), activation="relu", padding="same")(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Conv2D(width, (3, 3), activation="relu", padding="same")(x)
        if index < 2:
            x = tf.keras.layers.MaxPooling2D((2, 2))(x)
        else:
            x = tf.keras.layers.GlobalAveragePooling2D()(x)
        x = tf.keras.layers.Dropout(dropout)(x)

    x = tf.keras.layers.Dense(256, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.5)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
    return tf.keras.Model(inputs=inputs, outputs=outputs, name="GenreCNN")


def compile_cnn(model: tf.keras.Model, learning_rate: float) -> tf.keras.Model:
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_xgb(config: Config | None = None) -> XGBClassifier:
    """XGBoost classifier with the notebook's tree settings.

    ``use_label_encoder`` is not passed: current XGBoost removed it. Labels are
    encoded with scikit-learn before ``fit``, which is what that flag requested.
    """
    config = config or Config()
    return XGBClassifier(
        n_estimators=config.xgb_n_estimators,
        max_depth=config.xgb_max_depth,
        learning_rate=config.xgb_learning_rate,
        subsample=config.xgb_subsample,
        colsample_bytree=config.xgb_colsample_bytree,
        eval_metric="mlogloss",
        random_state=config.random_state,
        n_jobs=-1,
    )


def training_callbacks(verbose: int) -> list[tf.keras.callbacks.Callback]:
    callback_verbose = 1 if verbose else 0
    return [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=10,
            restore_best_weights=True,
            verbose=callback_verbose,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=callback_verbose,
        ),
    ]
