# 🎙️ QFind v3 — Codex Instructions
## Nepali Audio Question Detection with Classical ML (10GB Dataset)

> **Goal:** Train a significantly improved classical ML model for Nepali question detection
> using your full 10GB audio dataset, replacing the current v2 model (F1=0.50, AUC=0.60).
>
> **Approach:** Pure classical ML — no deep learning, no neural networks.
>
> **Audio data location:** `10gbdata/` — this is where the 10GB Nepali audio dataset lives.

---

## 📁 Project Structure

```
qfind-nepali/
├── CODEX_INSTRUCTIONS.md          ← YOU ARE HERE
├── app.py                         ← Gradio dashboard (update after training)
├── model/
│   └── qfind_v2_model.pkl         ← current v2 model (will be replaced by v3)
├── plots/                         ← experiment visualizations
├── samples/                       ← sample audio files for demo
├── requirements.txt
├── README.md
│
├── 10gbdata/                      ← 🔴 YOUR 10GB AUDIO DATASET GOES HERE
│   ├── questions/                 ← question audio files (optional subdirectory)
│   ├── nonquestions/              ← non-question audio files (optional subdirectory)
│   └── ...                        ← or flat structure with transcripts for labeling
│
├── data/
│   ├── raw/                       ← symlink or secondary audio (optional)
│   ├── transcripts/               ← transcript files for weak labeling (.tsv, .txt, .json)
│   └── features/                  ← extracted feature matrices (auto-generated)
│
├── scripts/                       ← v3 training pipeline
│   ├── __init__.py
│   ├── utils/
│   │   ├── __init__.py
│   │   ├── audio_features.py      ← feature extraction (580+ features)
│   │   └── augmentation.py        ← waveform augmentation
│   ├── 01_organize_data.py        ← scan 10gbdata/, label, deduplicate
│   ├── 02_extract_features.py     ← parallel feature extraction + augmentation
│   ├── 03_explore_features.py     ← EDA & feature analysis
│   ├── 04_train_models.py         ← model sweep (6 classifiers × 6 feature levels × 6 imbalance strategies)
│   ├── 05_evaluate.py             ← bootstrap CI, ROC, PR curves, calibration
│   └── 06_export_model.py         ← export for Gradio deployment
│
├── configs/
│   └── experiment_config.yaml     ← hyperparameter grid
│
├── results/                       ← sweep results CSV, evaluation summaries
└── models/                        ← saved model artifacts
```

---

## 🔧 Step 0: Environment Setup

```bash
# Navigate to cloned repo
cd qfind-nepali

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

# Install ALL required packages
pip install \
    librosa==0.10.2 \
    praat-parselmouth==0.4.5 \
    scikit-learn==1.5.2 \
    imbalanced-learn==0.12.4 \
    xgboost==2.1.3 \
    lightgbm==4.5.0 \
    scipy==1.14.1 \
    numpy==1.26.4 \
    pandas==2.2.3 \
    joblib==1.4.2 \
    matplotlib==3.9.3 \
    seaborn==0.13.2 \
    tqdm==4.67.1 \
    pyyaml==6.0.2 \
    soundfile==0.12.1 \
    gradio>=5.0.0 \
    Pillow

# Verify critical imports
python -c "import librosa; import parselmouth; import xgboost; import lightgbm; print('All OK')"
```

---

## 📋 Step 1: Place Your Audio Data

Put your 10GB Nepali audio dataset into `10gbdata/`. Two layout options:

**Option A — Directory-based labels (easiest):**
```
10gbdata/
├── questions/          ← all question audio files here
│   ├── q001.wav
│   ├── q002.flac
│   └── ...
└── nonquestions/       ← all non-question audio files here
    ├── nq001.wav
    ├── nq002.flac
    └── ...
```

**Option B — Flat structure + transcripts (SLR54-style):**
```
10gbdata/
├── audio001.wav
├── audio002.flac
└── ...

data/transcripts/
├── transcripts.tsv     ← tab-separated: file_id<TAB>nepali_text
└── ...
```

The script auto-detects Nepali question markers (के, किन, कहाँ, कति, कसरी, etc.) in transcripts.

Then run:
```bash
python scripts/01_organize_data.py
```

---

## 🎛️ Step 2: Extract Features

```bash
# Extract ~580 features per audio file in parallel
# Adjust --workers to your CPU count
python scripts/02_extract_features.py --workers 8
```

This takes **2-6 hours** for 10GB. Features are cached to `data/features/` for fast re-runs.

**Feature families extracted (7 total, ~580 dimensions):**
1. MFCC (40) + delta + delta-delta → 480 features (mean+std)
2. Chroma (12) → 24 features
3. Spectral (centroid, bandwidth, rolloff, flatness, contrast, ZCR, RMS) → 26 features
4. Tonnetz (6) → 12 features
5. Pitch/F0 via Praat (18 features) — **critical for question detection**
6. Voice quality (jitter, shimmer, HNR, formants F1-F3) → 6 features
7. Temporal/prosodic features → 12 features

---

## 📊 Step 3: Explore Features (Optional but Recommended)

```bash
python scripts/03_explore_features.py
```

Generates:
- T-test significance ranking of all features
- Mutual information scores
- PCA 2D projection
- Top feature distribution plots
- Feature correlation heatmap

Output: `plots/v3_eda/`

---

## 🏋️ Step 4: Train Models (Automated Sweep)

```bash
python scripts/04_train_models.py
```

Runs a **full grid search** across:
- **6 classifiers:** XGBoost, LightGBM, SVM-RBF, Random Forest, Logistic Regression, Gradient Boosting
- **6 feature selection levels:** k=50, 100, 150, 200, 300, all
- **6 imbalance strategies:** none, threshold calibration, SMOTE, BorderlineSMOTE, class weights, waveform augmentation

All evaluated with **Stratified 5-fold CV**. Results logged to `results/sweep_results.csv`.

The best model is automatically:
1. Retrained with OOF threshold calibration
2. Saved to `models/qfind_v3_model.pkl`

---

## 📈 Step 5: Evaluate

```bash
python scripts/05_evaluate.py
```

Generates:
- Classification report
- Bootstrap 95% confidence intervals (1000 iterations)
- Confusion matrix
- ROC curve
- Precision-Recall curve
- Threshold vs F1 curve
- Calibration plot

Output: `plots/v3_evaluation/`

---

## 🚀 Step 6: Export & Deploy

```bash
python scripts/06_export_model.py
```

Then update your Space:
```bash
git add -A
git commit -m "QFind v3: classical ML with 580+ features, trained on 10GB data"
git push
```

---

## 🧠 Key Differences: v2 → v3

| Aspect | v2 (Current) | v3 (New) |
|--------|-------------|----------|
| **Data** | 1,368 samples | Full 10GB dataset from `10gbdata/` |
| **Features** | 26 (MFCC mean+std) | ~580+ (7 feature families) |
| **Pitch/F0** | Basic (unreliable) | Full Praat-based (18 features incl. terminal slope) |
| **Voice quality** | None | Jitter, shimmer, HNR, formants F1-F3 |
| **Models** | LogReg only | 6-classifier sweep |
| **Imbalance** | SMOTE only | Threshold calibration + SMOTE + waveform augmentation |
| **Feature selection** | Manual | Automated (t-test + mutual information) |
| **Augmentation** | None | Waveform-level (noise, pitch shift, time stretch, VTLP) |
| **Evaluation** | 5-fold CV | Nested CV + bootstrap CI + calibration |
| **Expected F1** | 0.50 | 0.60–0.75 (depending on label quality) |

---

## ⚠️ Important Notes

1. **Audio data goes in `10gbdata/`** — all scripts scan this directory first.

2. **Label quality is the ceiling.** Weak labels from interrogative markers are noisy. If you have manual annotations, use them — even 500 hand-labeled samples >> 10K weak labels.

3. **F0 terminal slope is the #1 feature for question detection** in verb-final languages like Nepali. The pitch features added via parselmouth should be the biggest single improvement.

4. **Don't include mel spectrogram stats (256 features) unless you have >10K labeled samples** — they add noise with small data. Use `include_mel=False` (default).

5. **Augmentation goes BEFORE feature extraction**, not after. This creates genuine acoustic variation that SMOTE (feature-space interpolation) cannot produce.

6. **XGBoost/LightGBM typically beat LogReg and SVM** on this type of tabular classification with >500 features. But SVM-RBF can surprise with proper tuning.

7. **Decision threshold calibration is more reliable than SMOTE** for F1 optimization. The pipeline uses both: SMOTE during training + threshold calibration during inference.

8. **Classical ML only** — no neural networks, no transformers, no deep learning anywhere in this pipeline.
