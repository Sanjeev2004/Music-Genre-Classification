# Music Genre Classification

Sanjeev Kumar, CS class of 2026. This project classifies a short music clip into one of the ten GTZAN genres with three models trained together:

1. A convolutional network on a mel spectrogram.
2. XGBoost on a fixed vector of spectral summaries.
3. Logistic regression on the two models' class probabilities.

The original notebook shipped with empty outputs. This repository does not publish an accuracy number. After you train, the only scores to quote are the ones written to `artifacts/metrics.json`.

## Problem

Given one audio clip, predict its genre label. The labels are the folder names in GTZAN. The standard collection has ten genres: blues, classical, country, disco, hiphop, jazz, metal, pop, reggae, and rock.

A clip is read as mono audio at 22050 Hz, and only the first 30 seconds are used. That matches `librosa.load(..., sr=22050, duration=30, mono=True)` in the training code.

## Dataset

GTZAN was collected by Tzanetakis and Cook for their 2002 genre-classification paper: 10 genres, 100 clips each, 30 seconds each. The audio is not stored in this repository.

Download the Kaggle mirror used by the notebook:

[GTZAN Dataset - Music Genre Classification](https://www.kaggle.com/datasets/andradaolteanu/gtzan-dataset-music-genre-classification)

```bash
pip install kaggle
mkdir -p ~/.kaggle
# Save the Kaggle API token at ~/.kaggle/kaggle.json and run: chmod 600 ~/.kaggle/kaggle.json
# Leave that file outside the repo. It is listed in .gitignore.
kaggle datasets download -d andradaolteanu/gtzan-dataset-music-genre-classification -p data
unzip -q data/gtzan-dataset-music-genre-classification.zip -d data
```

Pass the directory that contains one subdirectory per genre. In this mirror that path is usually `data/Data/genres_original`. The loader accepts `.wav` and `.au` files and sorts them by name so the split does not depend on filesystem order.

`jazz.00054.wav` in that mirror is a known broken file ([GTZAN_Fixed](https://www.kaggle.com/datasets/murataktan/gtzan-fixed) exists to replace it). Any clip that cannot be decoded is skipped, and the path plus the error are stored in `artifacts/run_summary.json`. Training continues with the clips that load. A skipped jazz file leaves that genre with 99 clips instead of 100.

Bob Sturm's index documents duplicates, repeated artists, and disputed labels in GTZAN ([The GTZAN dataset](https://github.com/boblsturm/GTZAN), arXiv:1306.1461). A random clip split can put the same artist, and sometimes the same recording, on both sides of the split. Treat a score on this dataset as a course-project measurement, not as a general music-tagging result.

## Approach

Each file becomes two views:

- A mel spectrogram (128 mel bands, FFT size 2048, hop 512), converted to decibels, min-max scaled, and resized to 128 by 128 with one channel. Resizing a 30-second spectrogram down to 128 frames drops most of the time axis. That is the notebook's CNN input, kept here on purpose.
- A 157-number vector: 40 MFCCs as mean, standard deviation, and max (120); 12 chroma coefficients as mean and standard deviation (24); 7 spectral-contrast bands as a mean (7); zero-crossing rate, RMS, and spectral rolloff as mean and standard deviation (6).

The CNN is three conv blocks (32, 64, and 128 filters, 3 by 3 kernels, batch norm, dropout 0.25, 0.25, and 0.4), global average pooling, a 256-unit dense layer with dropout 0.5, and a softmax. It trains with Adam at learning rate 0.0003, categorical cross-entropy, early stopping on validation accuracy (patience 10, best weights restored), and a learning-rate drop when validation loss stalls. Spectrograms are not augmented. An earlier notebook cell tried `ImageDataGenerator`, but it referenced `callbacks` before that name existed, so it could not finish, and the later training cell fit the network again without augmentation.

XGBoost uses 500 trees, depth 6, learning rate 0.05, subsample 0.8, and column subsample 0.8. Labels are integers from a scikit-learn `LabelEncoder`. The removed `use_label_encoder` flag is not passed.

The tabular features are standardized with a `StandardScaler` fit on the training split only.

The stack concatenates the 10 CNN probabilities and the 10 XGBoost probabilities and fits logistic regression (`lbfgs`, `C=1`, `max_iter=1000`) on the validation split. Test clips are unused until evaluation.

The split is stratified by genre, with seed 42. About 0.70 of the clips are train, 0.15 validation, and 0.15 test. The validation fraction of the train+val pool is `0.15 / 0.85`. The notebook used the rounded value 0.176.

```mermaid
flowchart TD
    clip["WAV or AU clip, first 30 seconds"]
    mel["Mel spectrogram, 128 by 128 by 1"]
    vec["157 spectral features"]
    cnn["CNN softmax"]
    scale["StandardScaler fit on train"]
    xgb["XGBoost"]
    cat["20 probabilities concatenated"]
    meta["Logistic regression"]
    genre["Predicted genre"]
    clip --> mel --> cnn --> cat
    clip --> vec --> scale --> xgb --> cat
    cat --> meta --> genre
```

## Tech stack

- Python 3.12 in continuous integration. The package declares Python 3.10 or newer.
- TensorFlow and Keras for the CNN
- XGBoost and scikit-learn for the tree model, the scaler, the split, and logistic regression
- librosa and scikit-image for audio features and the spectrogram resize
- matplotlib and seaborn for the confusion-matrix figure
- pytest and GitHub Actions for the unit tests

Pinned versions are in `requirements.txt`. Development extras, including pytest, are in `requirements-dev.txt`.

## Setup

From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
pip install -e . --no-deps
```

`pip install -e . --no-deps` registers the `genre-classifier` command without installing a second copy of the libraries. `python -m genre_classifier` works from this directory either way.

## Train

The full recipe is the default: 50 epochs, batch size 32, 500 trees, image size 128, seed 42.

```bash
python -m genre_classifier train \
  --data-dir data/Data/genres_original \
  --output-dir artifacts
```

Shorter runs are a wiring check. They still build the same network, and their scores are not the result to report:

```bash
python -m genre_classifier train \
  --data-dir data/Data/genres_original \
  --output-dir artifacts \
  --epochs 1 \
  --xgb-estimators 10
```

Training writes:

| File | Contents |
| --- | --- |
| `artifacts/genre_cnn.keras` | CNN checkpoint, best validation accuracy restored |
| `artifacts/genre_stack.joblib` | XGBoost, logistic regression, scaler, label encoder, config |
| `artifacts/features.npz` | Mel images, tabular features, labels, paths |
| `artifacts/split_indices.npz` | Train, validation, and test row indices |
| `artifacts/run_summary.json` | Clip counts, skipped files, validation scores, library versions |
| `artifacts/metrics.json` | Test accuracy, classification reports, confusion matrices |
| `artifacts/confusion_matrices.png` | Test confusion matrices for all three models |

Validation accuracy in `run_summary.json` is the CNN checkpoint rule and the XGBoost score on the split that also fits the stack. The test numbers live in `metrics.json`.

Feature extraction touches every file once. The CNN then trains for up to 50 epochs and can stop early. A GPU is optional. Load `genre_stack.joblib` only from a run you produced. Joblib restores executable objects, so treat that file like code.

## Evaluate

Evaluation reloads the saved arrays and the saved split. It does not reshuffle and it does not read the wav files again.

```bash
python -m genre_classifier evaluate --model-dir artifacts
```

The command prints test accuracy for the CNN, XGBoost, and the stack, plus the stacking classification report (precision, recall, F1, and support). The same run rewrites `metrics.json`, which also stores the base-model reports and all three confusion matrices, because those use the same predictions. There is no separate validation score for the stack: that split was already used to fit it.

## Predict

```bash
python -m genre_classifier predict \
  --model-dir artifacts \
  --audio path/to/clip.wav
```

A directory of `.wav` or `.au` files works too. `--json` prints a list of objects. For each file the command shows the CNN genre, the XGBoost genre, the stacking genre, and the top three stacking probabilities. The probability is the logistic regression's predicted class probability for that clip, using the same 30-second window as training. It is not a calibrated confidence interval.

`music_genre_classification.ipynb` imports this package, prints the 157 feature names, and shows the CNN summary. If a GTZAN clip is present it draws a waveform, mel spectrogram, and MFCC plot. It does not upload credentials and it does not invent a score. If `artifacts/metrics.json` exists, the last cell prints that file.

## Tests

The tests build synthetic tones. They do not download GTZAN and they do not claim a genre accuracy.

```bash
pytest
```

GitHub Actions runs that command on Python 3.12 for pull requests and for pushes to `main`. A green run means the feature shapes, the CNN layout, the split, and a tiny train/predict loop succeeded. It does not mean the GTZAN model was trained.

## Limitations

- Quote test accuracy from your own `artifacts/metrics.json`. This repository has no trained weights and the notebook has no saved outputs, so there is no score to copy from the git history.
- GTZAN contains duplicates, artist repetition, and disputed labels. The split is stratified by genre label only. It is not an artist split.
- The logistic regression sees validation probabilities from models that were themselves watched on that validation split. The test split is the unseen one.
- One broken file, when it fails to decode, changes the class counts before the split. The summary lists every skipped path.
- The mel image throws away most of the time resolution. A three-segment draft in the notebook was not kept: the training cells overwrote it, and cutting a song into segments can leak the same recording into train and test.
- Prediction always reads from the start of the file, up to 30 seconds.
- Seeds are fixed for the split, XGBoost, logistic regression, and TensorFlow. oneDNN and multithreaded trees can still move a run by a small amount. `run_summary.json` records the library versions from the machine that trained.
- Model files are large and are gitignored. Do not commit `kaggle.json`, the audio, or `artifacts/`.

## Future work

- Fit the logistic regression on out-of-fold training predictions so the validation split is only used to choose the CNN checkpoint.
- Split by artist with Sturm's GTZAN index.
- Keep more of the time axis, or pool segments by file id so clips from one song stay in one split.
- Revisit spectrogram augmentation only with the same test protocol as this pipeline.
- Check probability calibration before treating the stacking probability as a confidence.

## Project layout

```text
genre_classifier/          train, evaluate, and predict package
music_genre_classification.ipynb
tests/                     synthetic-audio tests, no GTZAN download
requirements.txt
requirements-dev.txt
.github/workflows/tests.yml
models/Scripts/CycleGAN.py separate CycleGAN experiment
CycleGAN_Colab.ipynb       Colab notes for that experiment
```

`models/Scripts/CycleGAN.py` and `CycleGAN_Colab.ipynb` train a CycleGAN that maps landscape photos toward a Van Gogh style. They are a different project, left as they were. That notebook expects image folders on Google Drive and is not part of the genre pipeline or the tests.

## References

- Tzanetakis, G., and Cook, P. (2002). Musical genre classification of audio signals. IEEE Transactions on Speech and Audio Processing, 10(5), 293–302.
- Sturm, B. L. The GTZAN dataset: Its contents, its faults, their effects on evaluation, and its future use. arXiv:1306.1461. Notes and index: [boblsturm/GTZAN](https://github.com/boblsturm/GTZAN).
- Kaggle mirror: [andradaolteanu/gtzan-dataset-music-genre-classification](https://www.kaggle.com/datasets/andradaolteanu/gtzan-dataset-music-genre-classification).
