#!/usr/bin/env python3
"""QFind v3 — Nepali speech question detection dashboard.

The dashboard performs inference through qfind_inference.predict_one using the
exported v3 classical ML artifact at model/qfind_v3_model.pkl.
"""

import gradio as gr
import numpy as np
import pandas as pd
import librosa
import joblib
import io
import json
import os
import tempfile
import requests
from pathlib import Path
from PIL import Image

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

import librosa.display

import warnings
warnings.filterwarnings('ignore')

# Track last URL-downloaded temp file to avoid leaks.
_LAST_URL_AUDIO_PATH: str | None = None

# ============================================================
# Model Creation / Paths (v3)
# Note: Model creation & training is done offline in a separate script.
# This dashboard only loads the pre-trained artifact below.
# ============================================================
MODEL_DIR = Path("model")
PLOTS_DIR = Path("plots")
RESULTS_DIR = Path("results")

V3_MODEL_PATH = MODEL_DIR / "qfind_v3_model.pkl"
V3_CONFIG_PATH = Path("configs") / "experiment_config.yaml"
V3_EVAL_SUMMARY_PATH = RESULTS_DIR / "v3_eval_summary.json"

try:
    import qfind_inference
except Exception as e:
    raise RuntimeError(
        "Failed to import qfind_inference.py. Run the app from the repo root."
    ) from e


def startup_health_check() -> None:
    """Print a ✓/✗ startup report and raise on critical failures."""
    checks: list[tuple[str, bool, bool, str]] = []

    def add(name: str, ok: bool, critical: bool, detail: str = "") -> None:
        checks.append((name, ok, critical, detail))

    # Cleanup leftover URL temp files from prior runs.
    try:
        tmp_dir = tempfile.gettempdir()
        removed = 0
        for filename in os.listdir(tmp_dir):
            if not filename.startswith("qfind_url_"):
                continue
            path = os.path.join(tmp_dir, filename)
            try:
                if os.path.isfile(path):
                    os.remove(path)
                    removed += 1
            except Exception:
                # Best-effort cleanup.
                pass
        add("Temp cleanup (qfind_url_*)", True, False, f"removed={removed}")
    except Exception as e:
        add("Temp cleanup (qfind_url_*)", False, False, str(e))

    add("qfind_inference.predict_one", hasattr(qfind_inference, "predict_one"), True)
    add(f"Model exists: {V3_MODEL_PATH}", V3_MODEL_PATH.exists(), True)
    add(f"Config exists: {V3_CONFIG_PATH}", V3_CONFIG_PATH.exists(), True)

    artifact = None
    if V3_MODEL_PATH.exists():
        try:
            artifact = joblib.load(V3_MODEL_PATH)
            add("Artifact load", True, True)
        except Exception as e:
            add("Artifact load", False, True, str(e))
    else:
        add("Artifact load", False, True, "model file missing")

    required_keys = ("pipeline", "feature_names", "optimal_threshold")
    if isinstance(artifact, dict):
        missing = [k for k in required_keys if k not in artifact]
        add("Artifact keys", len(missing) == 0, True, f"missing={missing}" if missing else "")
        pipeline = artifact.get("pipeline")
        add("Pipeline predict_proba", hasattr(pipeline, "predict_proba"), True)
    else:
        add("Artifact keys", False, True, "artifact not a dict")
        add("Pipeline predict_proba", False, True, "no pipeline")

    # Optional plots: report but do not block startup.
    add(f"Plots dir exists: {PLOTS_DIR}", PLOTS_DIR.exists(), False)
    for plot_name in ("feature_importance.png", "feature_distributions.png"):
        add(f"Optional plot: {plot_name}", (PLOTS_DIR / plot_name).exists(), False)

    print("\n=== QFind startup health check ===")
    critical_failed = False
    for name, ok, critical, detail in checks:
        mark = "✓" if ok else "✗"
        suffix = f" — {detail}" if detail else ""
        print(f"{mark} {name}{suffix}")
        if critical and not ok:
            critical_failed = True
    print("=== End health check ===\n")

    if critical_failed:
        raise RuntimeError("Startup health check failed (critical). See report above.")

SR = 16000
N_MFCC = 13

# ============================================================
# Feature Extraction
# Extracts audio features (MFCCs, Pitch, RMS, etc.) exactly 
# matching the logic used during model training.
# ============================================================
def extract_mfcc_features(audio_path, sr=SR, n_mfcc=N_MFCC):
    """Extract MFCC mean/std features — matches training pipeline exactly."""
    y, _ = librosa.load(audio_path, sr=sr, mono=True)
    
    if len(y) < sr * 0.1:
        return None, "Audio too short (< 100ms)", y, sr
    
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    
    features = []
    names = []
    for i in range(n_mfcc):
        features.append(mfcc[i].mean())
        names.append(f'mfcc_{i}_mean')
        features.append(mfcc[i].std())
        names.append(f'mfcc_{i}_std')
    
    return np.array(features), names, y, sr


def extract_detailed_features(
    y: np.ndarray,
    sr: int,
) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract additional features for the visualization panel."""
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)
    rms = librosa.feature.rms(y=y)[0]
    zcr = librosa.feature.zero_crossing_rate(y)[0]
    
    try:
        f0, voiced_flag, _ = librosa.pyin(y, fmin=65, fmax=500, sr=sr,
                                           frame_length=2048, hop_length=512)
        voiced_f0 = f0[~np.isnan(f0)] if f0 is not None else np.array([])
    except Exception:
        f0 = np.array([])
        voiced_f0 = np.array([])
    
    # Tail analysis (final 200ms)
    tail_samples = int(sr * 0.2)
    y_tail = y[-tail_samples:] if len(y) > tail_samples else y
    try:
        f0_tail, _, _ = librosa.pyin(y_tail, fmin=65, fmax=500, sr=sr,
                                      frame_length=2048, hop_length=512)
        voiced_tail = f0_tail[~np.isnan(f0_tail)] if f0_tail is not None else np.array([])
    except Exception:
        voiced_tail = np.array([])
    
    details = {
        'duration_s': len(y) / sr,
        'rms_mean': rms.mean(),
        'rms_max': rms.max(),
        'zcr_mean': zcr.mean(),
        'pitch_mean': voiced_f0.mean() if len(voiced_f0) > 0 else 0,
        'pitch_std': voiced_f0.std() if len(voiced_f0) > 0 else 0,
        'pitch_range': (voiced_f0.max() - voiced_f0.min()) if len(voiced_f0) > 1 else 0,
        'tail_pitch_slope': np.polyfit(np.arange(len(voiced_tail)), voiced_tail, 1)[0] if len(voiced_tail) >= 3 else 0,
        'voiced_frames': len(voiced_f0),
        'total_frames': len(f0) if f0 is not None else 0,
    }
    
    return details, mfcc, rms, zcr, f0


# ============================================================
# Prediction function
# ============================================================
def predict_audio(audio_filepath):
    """Main prediction function for the dashboard."""
    if audio_filepath is None:
        return (
            {"Upload audio first": 1.0},
            "⚠️ No audio provided. Upload a file, record, or paste a URL.",
            None, None
        )
    if not V3_MODEL_PATH.exists():
        return (
            {"⚠️ Unavailable": 1.0},
            f"❌ Model artifact not found: {V3_MODEL_PATH}",
            None, None,
        )
    if not V3_CONFIG_PATH.exists():
        return (
            {"⚠️ Unavailable": 1.0},
            f"❌ Config file not found: {V3_CONFIG_PATH}",
            None, None,
        )
    
    try:
        inf, aligned_vec, aligned_names = qfind_inference.predict_one(
            audio_filepath,
            model_path=V3_MODEL_PATH,
            config_path=V3_CONFIG_PATH,
            return_aligned_vector=True,
        )

        if not inf.ok:
            msg = inf.error or "Unknown inference error"
            if inf.extraction_error:
                msg = f"{msg}: {inf.extraction_error}"
            return (
                {"⚠️ Unavailable": 1.0},
                f"❌ {msg}",
                None, None,
            )

        p_question = float(inf.probabilities["question"]) if inf.probabilities else 0.0
        p_nonquestion = float(inf.probabilities["non_question"]) if inf.probabilities else 0.0
        threshold = float(inf.threshold) if inf.threshold is not None else 0.5
        is_question = inf.label == "question"
        
        label_dict = {
            "🟢 Question (के प्रश्न हो?)": float(p_question),
            "🔵 Non-Question (प्रश्न होइन)": float(p_nonquestion),
        }
        
        # Detailed analysis
        y, sr = librosa.load(audio_filepath, sr=SR, mono=True)
        sr_i = int(sr)
        details, mfcc, rms, zcr, f0 = extract_detailed_features(y, sr_i)
        
        # Build analysis text
        verdict = "**🟢 QUESTION DETECTED**" if is_question else "**🔵 NON-QUESTION**"
        confidence = p_question if is_question else p_nonquestion

        fs = inf.feature_summary or {}
        nan_frac = fs.get("nan_fraction", None)
        nan_count = fs.get("nan_count", None)
        feat_n = fs.get("expected_feature_count", None)
        feature_label = format_feature_count(feat_n)
        feat_line = ""
        if nan_frac is not None and nan_count is not None and feat_n is not None:
            feat_line = f"\n**Feature Summary:** {nan_count}/{feat_n} NaNs ({float(nan_frac)*100:.1f}%)\n"
        
        analysis = f"""
### {verdict}

    **Confidence:** {confidence:.1%} (threshold: {threshold})
    {feat_line}

---

**Audio Properties:**
| Property | Value |
|----------|-------|
| Duration | {details['duration_s']:.2f}s |
| RMS Energy (mean) | {details['rms_mean']:.4f} |
| RMS Energy (max) | {details['rms_max']:.4f} |
| ZCR (mean) | {details['zcr_mean']:.4f} |
| Pitch (mean) | {details['pitch_mean']:.1f} Hz |
| Pitch (std) | {details['pitch_std']:.1f} Hz |
| Pitch Range | {details['pitch_range']:.1f} Hz |
| Tail Pitch Slope | {details['tail_pitch_slope']:.2f} Hz/frame |
| Voiced Frames | {details['voiced_frames']}/{details['total_frames']} |

---

*Model: QFind v3 (classical ML, {feature_label}), threshold={threshold}*
"""
        
        # Generate visualization
        fig = make_audio_visualization(y, sr_i, mfcc, rms, f0, p_question, is_question)
        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=120, bbox_inches='tight')
        buf.seek(0)
        viz_img = Image.open(buf)
        plt.close(fig)
        
        # Feature bar chart
        fig2 = make_feature_bars(aligned_vec, aligned_names)
        buf2 = io.BytesIO()
        fig2.savefig(buf2, format='png', dpi=120, bbox_inches='tight')
        buf2.seek(0)
        feat_img = Image.open(buf2)
        plt.close(fig2)
        
        return label_dict, analysis, viz_img, feat_img
        
    except Exception as e:
        return (
            {"⚠️ Unavailable": 1.0},
            f"❌ Error processing audio: {str(e)}",
            None, None
        )


def load_url_audio(url):
    """Download audio from URL and return filepath."""
    global _LAST_URL_AUDIO_PATH
    if not url or not url.strip():
        return None
    tmp_path: str | None = None
    try:
        url = url.strip()
        resp = requests.get(url, timeout=30, stream=True)
        resp.raise_for_status()
        
        # Determine extension
        ext = '.wav'
        if '.mp3' in url.lower():
            ext = '.mp3'
        elif '.flac' in url.lower():
            ext = '.flac'
        elif '.ogg' in url.lower():
            ext = '.ogg'
        
        tmp = tempfile.NamedTemporaryFile(prefix="qfind_url_", suffix=ext, delete=False)
        tmp_path = tmp.name
        for chunk in resp.iter_content(8192):
            if chunk:
                tmp.write(chunk)
        tmp.close()

        # Best-effort cleanup: keep only the most recent URL-downloaded file.
        prev = _LAST_URL_AUDIO_PATH
        _LAST_URL_AUDIO_PATH = tmp_path
        if prev and prev != tmp_path:
            try:
                if os.path.exists(prev):
                    os.remove(prev)
            except Exception:
                pass
        return tmp_path
    except Exception as e:
        if tmp_path:
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except Exception:
                pass
        raise gr.Error(f"Failed to load audio from URL: {e}")


# ============================================================
# Visualization helpers
# ============================================================
def make_audio_visualization(y, sr, mfcc, rms, f0, p_question, is_question):
    """Create 4-panel audio analysis plot."""
    fig, axes = plt.subplots(4, 1, figsize=(10, 8), gridspec_kw={'height_ratios': [1, 1.5, 1, 1]})
    
    color = '#2ecc71' if is_question else '#3498db'
    
    # 1. Waveform
    times = np.arange(len(y)) / sr
    axes[0].plot(times, y, color=color, alpha=0.7, linewidth=0.5)
    axes[0].set_ylabel('Amplitude')
    axes[0].set_title(f'Waveform — P(Question)={p_question:.3f}', fontsize=11, fontweight='bold')
    axes[0].set_xlim(0, times[-1])
    
    # 2. MFCC spectrogram
    img = librosa.display.specshow(mfcc, sr=sr, x_axis='time', ax=axes[1], cmap='coolwarm')
    axes[1].set_ylabel('MFCC')
    axes[1].set_title('Mel-Frequency Cepstral Coefficients', fontsize=10)
    
    # 3. RMS Energy
    rms_times = librosa.times_like(rms, sr=sr)
    axes[2].plot(rms_times, rms, color='#e74c3c', linewidth=1.5)
    axes[2].fill_between(rms_times, rms, alpha=0.3, color='#e74c3c')
    axes[2].set_ylabel('RMS Energy')
    axes[2].set_xlim(0, times[-1])
    
    # 4. Pitch (F0)
    if f0 is not None and len(f0) > 0:
        f0_times = librosa.times_like(f0, sr=sr)
        voiced_mask = ~np.isnan(f0)
        axes[3].scatter(f0_times[voiced_mask], f0[voiced_mask], s=5, color='#9b59b6', alpha=0.7)
        axes[3].set_ylabel('F0 (Hz)')
        
        # Mark tail region
        tail_start = max(0, times[-1] - 0.2)
        axes[3].axvspan(tail_start, times[-1], alpha=0.15, color='orange', label='Tail (200ms)')
        axes[3].legend(fontsize=8)
    else:
        axes[3].text(0.5, 0.5, 'No pitch data', ha='center', va='center', transform=axes[3].transAxes)
    
    axes[3].set_xlabel('Time (s)')
    axes[3].set_xlim(0, times[-1])
    
    plt.tight_layout()
    return fig


def make_feature_bars(features, names):
    """Show top-N feature magnitudes (model-agnostic).

    v3 pipelines may include feature selection, different models, or no scaler;
    this visualization avoids making assumptions about pipeline internals.
    """
    fig, ax = plt.subplots(figsize=(10, 5))

    features = np.asarray(features, dtype=np.float32).ravel()
    if features.size == 0:
        ax.text(0.5, 0.5, 'No features', ha='center', va='center', transform=ax.transAxes)
        plt.tight_layout()
        return fig

    safe = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    sort_idx = np.argsort(np.abs(safe))[::-1][:15]

    sorted_names = [names[i] for i in sort_idx] if names else [str(i) for i in sort_idx]
    sorted_vals = safe[sort_idx]

    colors = ['#2ecc71' if v > 0 else '#3498db' for v in sorted_vals]

    ax.barh(range(len(sorted_names)), sorted_vals, color=colors, alpha=0.8)
    ax.set_yticks(range(len(sorted_names)))
    ax.set_yticklabels(sorted_names, fontsize=8)
    ax.set_xlabel('Feature Value (NaNs shown as 0)')
    ax.set_title('Top 15 Feature Magnitudes for This Audio', fontsize=11)
    ax.axvline(x=0, color='black', linewidth=0.5)
    ax.invert_yaxis()
    
    plt.tight_layout()
    return fig


# ============================================================
# Model Evaluation Results & Artifact Helpers
# Loads evaluation metrics (F1, ROC-AUC, etc.) computed during
# model training/evaluation for display in the dashboard.
# ============================================================
def load_v3_artifact() -> dict:
    """Load the deployed v3 artifact for dashboard metadata."""
    if not V3_MODEL_PATH.exists():
        raise FileNotFoundError(f"Model artifact not found: {V3_MODEL_PATH}")
    artifact = joblib.load(V3_MODEL_PATH)
    if not isinstance(artifact, dict):
        raise TypeError("Model artifact is not a dictionary")
    return artifact


def get_v3_feature_names() -> list[str]:
    """Return the deployed v3 feature schema in artifact order."""
    artifact = load_v3_artifact()
    names = artifact.get("feature_names") or artifact.get("feature_columns")
    if not isinstance(names, list) or not names:
        return []
    return [str(name) for name in names]


def get_v3_feature_count() -> int | None:
    """Return the deployed v3 feature count, if available."""
    try:
        names = get_v3_feature_names()
        return len(names) if names else None
    except Exception:
        return None


def format_feature_count(count: int | None = None) -> str:
    """Format an artifact-backed feature count for public UI text."""
    if count is None:
        count = get_v3_feature_count()
    if count:
        return f"{int(count)} acoustic features"
    return "acoustic features"


def _format_metric(value) -> str:
    try:
        v = float(value)
        if np.isfinite(v):
            return f"{v:.4f}"
    except Exception:
        pass
    return "n/a"


def load_v3_eval_summary() -> dict | None:
    """Load holdout evaluation metrics, returning None when unavailable."""
    try:
        with V3_EVAL_SUMMARY_PATH.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return None
        required = ("f1", "roc_auc", "pr_auc", "threshold")
        if any(k not in data for k in required):
            return None
        return data
    except Exception:
        return None


def get_v3_metrics_message() -> str:
    """Human-readable status for the v3 experiment result tab."""
    summary = load_v3_eval_summary()
    if summary is None:
        return "v3 metrics pending full no-limit run"
    meta = get_v3_summary_metadata(summary)
    return (
        f"Loaded v3 holdout metrics from `{V3_EVAL_SUMMARY_PATH}`. "
        f"Deployed artifact `{meta['artifact_name']}` uses `{meta['model_type']}` "
        f"with {meta['feature_count_text']}."
    )


def get_v3_metrics_table() -> pd.DataFrame:
    """Build a metrics table from results/v3_eval_summary.json."""
    summary = load_v3_eval_summary()
    if summary is None:
        return pd.DataFrame(
            [["Status", "v3 metrics pending full no-limit run"]],
            columns=["Metric", "Value"],
        )

    meta = get_v3_summary_metadata(summary)
    rows = [
        ["Deployed artifact", meta["artifact_name"]],
        ["Model type", meta["model_type"]],
        ["F1", _format_metric(summary.get("f1"))],
        ["ROC-AUC", _format_metric(summary.get("roc_auc"))],
        ["PR-AUC", _format_metric(summary.get("pr_auc"))],
        ["Decision threshold", _format_metric(summary.get("threshold"))],
        ["Feature count", meta["feature_count_text"]],
        ["Artifact path", meta["artifact_path"]],
        ["Metrics source", str(V3_EVAL_SUMMARY_PATH)],
    ]
    schema_hash = summary.get("schema_hash")
    if schema_hash:
        rows.append(["Schema hash", str(schema_hash)])
    return pd.DataFrame(rows, columns=["Metric", "Value"])


def get_v3_confusion_matrix_table() -> pd.DataFrame:
    """Return confusion-matrix counts from the v3 evaluation summary."""
    summary = load_v3_eval_summary()
    cm = summary.get("confusion_matrix") if isinstance(summary, dict) else None
    if not (
        isinstance(cm, list)
        and len(cm) == 2
        and all(isinstance(row, list) and len(row) == 2 for row in cm)
    ):
        return pd.DataFrame(
            [["Status", "v3 metrics pending full no-limit run", ""]],
            columns=["True class", "Predicted non_question", "Predicted question"],
        )
    return pd.DataFrame(
        [
            ["non_question", int(cm[0][0]), int(cm[0][1])],
            ["question", int(cm[1][0]), int(cm[1][1])],
        ],
        columns=["True class", "Predicted non_question", "Predicted question"],
    )


def get_feature_importance_message() -> str:
    """Return the paper-facing feature importance status message."""
    return "Feature importance unavailable from current artifact"


def get_v3_summary_metadata(summary: dict | None = None) -> dict[str, str]:
    """Extract summary fields for paper-facing dashboard copy."""
    if summary is None:
        summary = load_v3_eval_summary() or {}

    best_run = summary.get("best_run") if isinstance(summary, dict) and isinstance(summary.get("best_run"), dict) else {}
    artifact_name = str(summary.get("deployed_artifact_name") or Path(str(summary.get("model_path", V3_MODEL_PATH))).name)
    artifact_path = str(summary.get("deployed_artifact_path") or summary.get("model_path") or V3_MODEL_PATH)
    model_type = str(
        summary.get("model_type")
        or best_run.get("model_type")
        or best_run.get("family")
        or best_run.get("model")
        or "classical ML"
    )
    feature_count = summary.get("feature_count")
    if feature_count is None:
        feature_count_text = format_feature_count()
    else:
        feature_count_text = f"{int(feature_count)} acoustic features"

    return {
        "artifact_name": artifact_name,
        "artifact_path": artifact_path,
        "model_type": model_type,
        "feature_count_text": feature_count_text,
    }


def load_sample_audio(sample_name: str) -> str | None:
    """Load one of the predefined sample audios into the app."""
    if not sample_name:
        return None
    url = SAMPLE_AUDIOS.get(sample_name)
    if not url:
        return None
    return load_url_audio(url)


def load_plot(name):
    """Load a pre-generated plot."""
    path = PLOTS_DIR / name
    if path.exists():
        return Image.open(path)
    return None


# ============================================================
# Nepali audio sample links
# ============================================================
SAMPLE_AUDIOS = {
    "🗣️ Sample 1 (SLR54 clip)": "https://huggingface.co/spaces/AIbimochan/qfind-nepali/resolve/main/samples/sample_question_1.flac",
    "🗣️ Sample 2 (SLR54 clip)": "https://huggingface.co/spaces/AIbimochan/qfind-nepali/resolve/main/samples/sample_nonquestion_1.flac",
}


# ============================================================
# Build the dashboard
# ============================================================
with gr.Blocks(title="QFind v3 — Nepali Speech Question Detection") as demo:
    
    gr.Markdown(f"""
# QFind v3 — Nepali Speech Question Detection
    
**Detect whether Nepali speech contains a question using classical ML acoustic features.**

Inference uses the exported QFind v3 model artifact, the v3 feature extractor,
and {format_feature_count()} in artifact order.
    """)
    
    with gr.Tabs():
        # ========================================================
        # TAB 1: TEST AUDIO
        # ========================================================
        with gr.Tab("Test Audio"):
            gr.Markdown("### Upload, record, or paste a URL to Nepali audio")
            
            with gr.Row():
                with gr.Column(scale=1):
                    audio_input = gr.Audio(
                        sources=["upload", "microphone"],
                        type="filepath",
                        label="Audio Input (upload or record)"
                    )
                    
                    with gr.Accordion("📎 Or load from URL", open=False):
                        sample_choice = gr.Dropdown(
                            choices=list(SAMPLE_AUDIOS.keys()),
                            value=None,
                            label="Sample audio",
                        )
                        url_input = gr.Textbox(
                            label="Audio URL",
                            placeholder="https://example.com/nepali_audio.wav",
                            lines=1
                        )
                        load_url_btn = gr.Button("📥 Load from URL", size="sm")
                    
                    predict_btn = gr.Button("🔍 Detect Question", variant="primary", size="lg")
                    
                    gr.Markdown("""
**Tips:**
- Works best with clean Nepali speech (16kHz mono)
- Minimum duration: ~250ms
- Model uses classical ML acoustic features only
- Threshold: loaded from the model artifact (tuned during training)
                    """)
                
                with gr.Column(scale=1):
                    label_output = gr.Label(
                        label="Prediction",
                        num_top_classes=2
                    )
                    analysis_output = gr.Markdown(label="Analysis")
            
            with gr.Row():
                viz_output = gr.Image(label="Audio Visualization", type="pil")
                feat_output = gr.Image(label="Feature Values", type="pil")
            
            # Wire events
            load_url_btn.click(
                fn=load_url_audio,
                inputs=url_input,
                outputs=audio_input
            )
            sample_choice.change(
                fn=load_sample_audio,
                inputs=sample_choice,
                outputs=audio_input,
            )
            predict_btn.click(
                fn=predict_audio,
                inputs=audio_input,
                outputs=[label_output, analysis_output, viz_output, feat_output]
            )
            # Also predict on audio change
            audio_input.change(
                fn=predict_audio,
                inputs=audio_input,
                outputs=[label_output, analysis_output, viz_output, feat_output]
            )
        
        # ========================================================
        # TAB 2: V3 EXPERIMENT RESULTS
        # ========================================================
        with gr.Tab("v3 Experiment Results"):
            gr.Markdown("### QFind v3 Holdout Metrics")
            gr.Markdown(get_v3_metrics_message())
            
            gr.DataFrame(
                value=get_v3_metrics_table(),
                label="v3 Evaluation Summary",
                interactive=False,
            )
            gr.DataFrame(
                value=get_v3_confusion_matrix_table(),
                label="v3 Confusion Matrix",
                interactive=False,
            )
            
            with gr.Row():
                gr.Image(
                    value=load_plot("v3_eval/confusion_matrix.png"),
                    label="v3 Confusion Matrix Plot",
                    type="pil",
                    interactive=False,
                )
                gr.Image(
                    value=load_plot("v3_eval/roc_curve.png"),
                    label="v3 ROC Curve",
                    type="pil",
                    interactive=False,
                )
            
            gr.Markdown("""
### Notes

These values are loaded from `results/v3_eval_summary.json` at dashboard startup.
If that file is missing or incomplete, the dashboard reports:
`v3 metrics pending full no-limit run`.

Historical baseline result tables are intentionally omitted from the active demo
so this dashboard stays focused on the deployed QFind v3 artifact.
            """)
        
        # ========================================================
        # TAB 3: FEATURE ANALYSIS
        # ========================================================
        with gr.Tab("Feature Analysis"):
            gr.Markdown("### What the Model Learns")
            gr.Markdown(
                f"""
QFind v3 uses **{format_feature_count()}** extracted from each audio file.
The feature vector is aligned by feature name before prediction so the model
receives values in the exact order stored in the artifact.
                """
            )
            gr.Markdown(get_feature_importance_message())
            
            gr.Markdown("### Historical baseline diagnostic plots")
            gr.Markdown(
                "These plots are retained for reference only. They are not current v3 evidence."
            )
            
            with gr.Row():
                gr.Image(
                    value=load_plot("feature_importance.png"),
                    label="Historical baseline: QFind v2: Top 25 Feature Importances",
                    type="pil",
                    interactive=False
                )
                gr.Image(
                    value=load_plot("feature_distributions.png"),
                    label="Historical baseline: QFind v2: Feature Distributions",
                    type="pil",
                    interactive=False
                )
            
            gr.Markdown("""
### Interpretation

QFind v3 uses classical signal-processing features such as MFCC summaries,
spectral descriptors, energy measures, pitch/prosody features, and temporal
summary statistics. The deployed artifact is a demo research system, and the
prediction path always uses `qfind_inference.predict_one()` and the artifact
feature schema. Historical plots remain only as baseline diagnostics.
            """)
        
        # ========================================================
        # TAB 4: ABOUT
        # ========================================================
        with gr.Tab("About QFind"):
            gr.Markdown("""
## QFind v3: Nepali Speech Question Detection

### What is this?

QFind v3 is a demo research system, not a production-ready classifier. It predicts
whether a Nepali speech clip contains a question using classical ML acoustic
features only. It does not transcribe audio and does not use deep learning.

### Dataset

**OpenSLR SLR54** provides the Nepali speech audio and transcripts used to derive
weak labels for this classical ML experiment.

### Weak Labeling

Labels are derived from **Nepali interrogative markers** in transcripts:
- के (ke), किन (kin), कहाँ (kahaan), कति (kati), कसरी (kasari)
- कसले (kasle), कुन (kun), कस्तो (kasto), कहिले (kahile), कसको (kasko)

Important: transcript text is used only for label creation, never as a model feature.

### Methodology

- Organize OpenSLR-style Nepali audio and metadata
- Extract classical acoustic/prosodic features
- Train classical ML models with group-aware validation
- Export `model/qfind_v3_model.pkl`
- Run dashboard inference through `qfind_inference.predict_one()`

### Limitations

- Demo-quality classifier, not production-ready
- Weak labels can be noisy
- Acoustic-only prediction has no lexical context
- Performance depends on recording quality and dataset match

### Historical baseline

Earlier research materials may include historical baseline wording and tables.
Those are not the active scope of this v3 dashboard.

### Links

- **Dataset:** [OpenSLR SLR54](https://www.openslr.org/54/)
- **Code:** [GitHub Repository](https://github.com/AIbimochan)
            """)

# ============================================================
# Launch
# ============================================================
if __name__ == "__main__":
    startup_health_check()
    demo.launch()
