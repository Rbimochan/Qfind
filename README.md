---
title: QFind v3 — Nepali Speech Question Detection
emoji: 🎙️
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: "5.29.0"
python_version: "3.10"
app_file: app.py
suggested_hardware: cpu-basic
tags:
  - audio
  - classification
  - nepali
  - speech
  - question-detection
  - acoustic-features
  - sklearn
short_description: Detect questions in Nepali audio using classical ML acoustic features
---

# QFind v3 — Nepali Speech Question Detection

QFind v3 is a demo system for Nepali audio question detection. It predicts whether
a Nepali speech clip contains a question using classical ML acoustic features and
the exported `model/qfind_v3_model.pkl` artifact.

This is a demo, not a production-ready classifier.

Current deployed artifact: `model/qfind_v3_model.pkl`

Current metrics source: `results/v3_eval_summary.json`

The cleaned v3 dashboard and summary files intentionally present weak performance
honestly: acoustic-only features under weak supervision recover some ranking
signal after the ROC-AUC rescue, but they remain limited without lexical context.

## Constraints

- Classical machine learning only
- No speech-to-text or ASR in the prediction path
- No deep learning models
- Transcript text is used only to derive weak labels, never as an inference feature
- Inference goes through `qfind_inference.predict_one()`

## Dataset

QFind v3 uses OpenSLR SLR54 Nepali speech audio. Transcripts are used during data
preparation to derive weak question/non-question labels from Nepali interrogative
markers. The deployed demo predicts from audio features only.

## Pipeline Overview

1. Organize OpenSLR-style audio metadata into train/test splits.
2. Extract classical acoustic and prosodic features.
3. Train classical ML models with group-aware validation.
4. Evaluate the selected model on the holdout split.
5. Export the deployment artifact to `model/qfind_v3_model.pkl`.
6. Serve the Gradio dashboard through `app.py`.

## Quick Verification

Run a one-file inference smoke test:

```bash
python scripts/smoke_test_v3_inference.py
```

Run the pytest suite:

```bash
pytest -q
```

Launch the dashboard:

```bash
python app.py
```

These commands are the paper-writing entry points for the current demo state.

## Full No-Limit Pipeline

Use these commands only when the dataset is already present locally. These commands
do not belong in the normal demo verification path.

```bash
python scripts/01_organize_data.py --config configs/experiment_config.yaml
python scripts/02_extract_features.py --config configs/experiment_config.yaml
python scripts/04_train_models.py --config configs/experiment_config.yaml
python scripts/05_evaluate.py --config configs/experiment_config.yaml
python scripts/06_export_model.py --config configs/experiment_config.yaml
```

## Expected Outputs

- `data/raw/train_metadata.csv`
- `data/raw/test_metadata.csv`
- `data/features/features.joblib`
- `results/sweep_results.csv`
- `results/v3_eval_summary.json`
- `plots/v3_eval/confusion_matrix.png`
- `plots/v3_eval/roc_curve.png`
- `models/qfind_v3_model.pkl`
- `model/qfind_v3_model.pkl`

## Demo Entry Points

- Inference interface: `qfind_inference.predict_one()`
- Smoke test: `scripts/smoke_test_v3_inference.py`
- Dashboard: `app.py`
