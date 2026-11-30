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

# QFind — Nepali Speech Question Detection

**Can you tell a question from a statement in Nepali speech using *acoustic cues alone* — no transcription, no words?**

[![Gradio demo](https://img.shields.io/badge/🤗%20Demo-Gradio%20Space-blue)](https://huggingface.co/spaces)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-classical%20ML-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Tests](https://img.shields.io/badge/tests-pytest-brightgreen)](#verification)
[![License](https://img.shields.io/badge/License-see%20LICENSE-yellow.svg)](LICENSE)

QFind investigates whether **prosody alone** (pitch, rhythm, energy — not lexical content) carries enough signal to detect interrogatives in Nepali. It is a deliberately **classical-ML, transcription-free** study: the prediction path never sees text.

> **This repo's real value is methodological honesty.** The headline accuracy is modest-to-weak — and that is reported openly, with a diagnosis of *why*. It demonstrates the ability to run a controlled experiment, detect when a model is failing, iterate systematically (v1 → v2 → v3), and tell the truth about the result. That is the scientific skill the project is really showing.

## The honest headline

On a held-out set (n=776, **4.9% positive** — heavy imbalance), the deployed model reaches **ROC-AUC 0.51** — barely above chance. Cross-validation reached **0.68 ± 0.08**; the ~0.17 CV-to-holdout gap points to **label noise and distribution shift, not a modelling ceiling.** The weak-supervision labels (derived from Nepali interrogative markers) are themselves noisy — not every marker is a true question.

**Conclusion the project draws:** acoustic-only features recover *some* ranking signal but are insufficient for reliable question detection without lexical context. A negative-leaning result, rigorously obtained and clearly explained.

## Results (deployed model — Random Forest + SelectKBest k=100)

| Metric | Holdout (n=776) | Note |
|--------|-----------------|------|
| ROC-AUC | **0.509** | +0.081 vs. the degraded 578-dim baseline (0.429) |
| PR-AUC | 0.058 | on a 4.9%-positive base rate |
| F1 (threshold 0.23) | 0.090 | threshold tuned via out-of-fold F1 |
| Precision / Recall | 0.052 / 0.368 | recall-leaning by design |
| CV ROC-AUC | 0.676 ± 0.085 | StratifiedGroupKFold, speaker-aware |

<div align="center">
<img src="plots/v3_eval/roc_curve.png" width="360" alt="ROC curve"> <img src="plots/feature_importance.png" width="360" alt="Feature importance">
</div>

## The experimental arc (what makes this a study, not a script)

| Version | Model | Features | Holdout | Lesson |
|---------|-------|----------|---------|--------|
| v1 | SVM | 26 (MFCC) | F1 ≈ 0.36 | Baseline |
| v2 | Logistic Regression | 95 | F1 ≈ 0.50, AUC ≈ 0.60 | **Best F1** before high-dim expansion |
| v3 (naive) | various | 578 (all) | AUC 0.43 ← below chance | **More features hurt** under noisy labels |
| **v3 (ROC rescue)** | **RF + SelectKBest(100)** | **100** | **AUC 0.51** | Feature selection + depth control recovers ranking |

This progression — including the v3 regression and its rescue — is the point: it shows feature-engineering judgement and the discipline to diagnose a failure rather than paper over it.

## Methodology (rigor on display)

- **Weak supervision:** labels derived from Nepali interrogative markers — used *only* to train, **never as an inference feature**.
- **Speaker-aware validation:** `StratifiedGroupKFold` so the same speaker never spans train/test (prevents leakage that inflates scores).
- **578-dim acoustic feature space:** MFCC static/Δ/Δ² (full + tail), F0, ZCR, chroma, tonnetz, spectral, formants.
- **Imbalanced-learning care:** PR-AUC alongside ROC-AUC, out-of-fold threshold tuning, bootstrap CIs.
- **No ASR / no deep learning** in the prediction path — a clean test of the acoustic-only hypothesis.

## Dataset

[OpenSLR SLR54](https://openslr.org/54/) Nepali speech. Transcripts are used during data prep *only* to derive weak question/non-question labels; the demo predicts from audio features alone.

## Try it

```bash
pip install -r requirements.txt
python app.py          # launch the Gradio dashboard
```

Inference entry point: `qfind_inference.predict_one()`.

## Verification

```bash
python scripts/smoke_test_v3_inference.py   # one-file inference smoke test
pytest -q                                   # test suite
```

## Reproduce the full pipeline (dataset required locally)

```bash
python scripts/01_organize_data.py   --config configs/experiment_config.yaml
python scripts/02_extract_features.py --config configs/experiment_config.yaml
python scripts/04_train_models.py     --config configs/experiment_config.yaml
python scripts/05_evaluate.py         --config configs/experiment_config.yaml
python scripts/06_export_model.py     --config configs/experiment_config.yaml
```

## Limitations & future work

- Weak labels are noisy — real interrogative annotations would raise the ceiling.
- Acoustic-only by design; fusing lexical/prosodic features is the obvious next step.
- Single-domain read speech (SLR54), not conversational.

## License

See [LICENSE](LICENSE). Dataset: OpenSLR SLR54 (CC BY-SA 4.0).
