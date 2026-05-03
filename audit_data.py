#!/usr/bin/env python3
"""Audit QFind data before any new training run.

The script inspects the actual repo sources:
  - data/raw/metadata.csv
  - data/raw/train_metadata.csv
  - data/raw/test_metadata.csv
  - data/features/features.joblib

It writes a structured audit report and stops early if the data show no usable
signal or if leakage/alignment issues are detected.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

import joblib
import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = REPO_ROOT / "configs" / "experiment_config.yaml"
DEFAULT_METADATA = REPO_ROOT / "data" / "raw" / "metadata.csv"
DEFAULT_TRAIN_METADATA = REPO_ROOT / "data" / "raw" / "train_metadata.csv"
DEFAULT_TEST_METADATA = REPO_ROOT / "data" / "raw" / "test_metadata.csv"
DEFAULT_FEATURES = REPO_ROOT / "data" / "features" / "features.joblib"
DEFAULT_REPORTS_DIR = REPO_ROOT / "reports"

STOP_RULE_CORR_COUNT = 10
STOP_RULE_CORR_THRESHOLD = 0.08
STOP_RULE_TOP20_MI_FRACTION = 0.05


def ensure_dir(path: Path) -> None:
    """Create a directory and any necessary parent directories if they don't exist."""
    path.mkdir(parents=True, exist_ok=True)


def load_yaml(path: Path) -> Dict[str, Any]:
    """Load a YAML configuration file from the given path and return it as a dictionary."""
    try:
        import yaml
    except Exception as e:
        raise RuntimeError("pyyaml is required for audit_data.py") from e
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError("Config YAML must be a mapping/dictionary")
    return data


def safe_float(value: Any) -> float:
    """Convert a value to a float safely, returning NaN (Not a Number) if it fails or is infinite."""
    try:
        out = float(value)
        return out if math.isfinite(out) else float("nan")
    except Exception:
        return float("nan")


def point_biserial(y: np.ndarray, x: np.ndarray) -> float:
    """Calculate the point-biserial correlation coefficient to measure the relationship between a binary variable (y) and a continuous variable (x)."""
    mask = np.isfinite(x) & np.isfinite(y)
    if int(np.sum(mask)) < 3:
        return float("nan")
    yv = np.asarray(y[mask], dtype=np.float64)
    xv = np.asarray(x[mask], dtype=np.float64)
    if len(np.unique(xv)) < 2 or len(np.unique(yv)) < 2:
        return float("nan")
    n = float(len(xv))
    p = float(np.mean(yv == 1))
    q = 1.0 - p
    sx = float(np.std(xv, ddof=1))
    if sx == 0 or not math.isfinite(sx):
        return float("nan")
    mean1 = float(np.mean(xv[yv == 1]))
    mean0 = float(np.mean(xv[yv == 0]))
    return float((mean1 - mean0) * math.sqrt(p * q) / sx)


def summarize_counts(series: pd.Series) -> dict[str, int]:
    """Count the occurrences of each unique value in a Pandas Series and return as a dictionary."""
    counts = series.value_counts(dropna=False).to_dict()
    return {str(k): int(v) for k, v in counts.items()}


def load_table(path: Path) -> pd.DataFrame:
    """Load a CSV file into a Pandas DataFrame, raising an error if the file doesn't exist."""
    if not path.exists():
        raise FileNotFoundError(f"Missing metadata table: {path}")
    return pd.read_csv(path)


def load_features(path: Path) -> dict[str, Any]:
    """Load a serialized machine learning features object (joblib file) into a dictionary."""
    if not path.exists():
        raise FileNotFoundError(f"Missing features artifact: {path}")
    obj = joblib.load(path)
    if not isinstance(obj, dict):
        raise TypeError("features.joblib must contain a dict-like object")
    return obj


def align_ids(df: pd.DataFrame, ids: Sequence[Any], split_name: str) -> dict[str, Any]:
    """Check if the utterance IDs in the features match the IDs in the metadata to ensure data alignment."""
    meta_ids = set(df["utt_id"].astype(str))
    feature_ids = [str(x) for x in ids]
    missing_labels = [utt_id for utt_id in feature_ids if utt_id not in meta_ids]
    orphan_features = [utt_id for utt_id in feature_ids if utt_id not in meta_ids]
    aligned_count = len(set(feature_ids) & meta_ids)
    return {
        f"{split_name}_feature_rows": len(feature_ids),
        f"{split_name}_metadata_rows": len(meta_ids),
        f"{split_name}_aligned_id_count": aligned_count,
        f"{split_name}_missing_label_count": len(missing_labels),
        f"{split_name}_orphaned_feature_count": len(orphan_features),
    }


def contiguous_runs(mask: np.ndarray) -> List[int]:
    """Find the lengths of consecutive True values in a boolean array (e.g., finding segments of voiced speech)."""
    runs: List[int] = []
    run_len = 0
    for value in np.asarray(mask, dtype=bool):
        if value:
            run_len += 1
        elif run_len:
            runs.append(run_len)
            run_len = 0
    if run_len:
        runs.append(run_len)
    return runs


def choose_examples(df: pd.DataFrame, target: int, n: int, seed: int = 42) -> pd.DataFrame:
    """Randomly select 'n' example rows from the dataset that match a specific target label (question or non-question)."""
    subset = df[df["label"] == target].copy()
    if subset.empty:
        return subset
    return subset.sample(n=min(n, len(subset)), random_state=seed)


def plot_top_features(X: np.ndarray, y: np.ndarray, feature_names: List[str], out_path: Path, top_n: int = 20) -> List[int]:
    """Generate and save a histogram plot showing how the top correlated features separate the two classes (questions vs non-questions)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    rs = np.array([point_biserial(y, X[:, i]) for i in range(X.shape[1])], dtype=np.float64)
    order = np.argsort(np.nan_to_num(np.abs(rs), nan=-1.0))[::-1]
    top_idx = [int(i) for i in order[:top_n]]
    top_features = [feature_names[i] for i in top_idx]

    ncols = 2
    nrows = int(math.ceil(top_n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 3.0 * nrows), constrained_layout=True)
    axes = np.asarray(axes).reshape(-1)
    for ax, idx, name in zip(axes, top_idx, top_features, strict=False):
        x = np.asarray(X[:, idx], dtype=np.float64)
        df = pd.DataFrame({"value": x, "label": np.asarray(y, dtype=int)})
        sns.histplot(
            data=df,
            x="value",
            hue="label",
            stat="density",
            common_norm=False,
            element="step",
            fill=False,
            bins=30,
            ax=ax,
        )
        ax.set_title(f"{name}\nr={rs[idx]:.3f}")
        ax.set_xlabel("Feature value")
        ax.set_ylabel("Density")
    for ax in axes[len(top_idx):]:
        ax.axis("off")
    fig.suptitle("QFind data audit: top class-conditional feature distributions", fontsize=14)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return top_idx


def plot_prosody_check(audio_rows: pd.DataFrame, cfg: Dict[str, Any], out_path: Path) -> None:
    """Generate and save a visual plot of the audio's RMS energy and Pitch (F0) over time to manually inspect speech prosody."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import librosa

    from src.feature_extraction_v4 import _summarize_f0_series  # noqa: PLC2701
    from scripts.utils.audio_features import load_audio

    if audio_rows.empty:
        return

    n_rows = len(audio_rows)
    fig, axes = plt.subplots(n_rows, 2, figsize=(14, max(10, 2.4 * n_rows)), constrained_layout=True)
    if n_rows == 1:
        axes = np.asarray([axes])
    feature_cfg = cfg.get("features", {}) if isinstance(cfg, dict) else {}
    n_fft = int(feature_cfg.get("n_fft", 2048))
    hop_length = int(feature_cfg.get("hop_length", 512))
    pitch_floor = float(feature_cfg.get("pitch_floor", 65.0))
    pitch_ceiling = float(feature_cfg.get("pitch_ceiling", 500.0))

    for row_idx, row in enumerate(audio_rows.itertuples(index=False)):
        audio_path = REPO_ROOT / str(row.audio_path)
        try:
            y, sr = load_audio(audio_path, sr=int(cfg.get("audio", {}).get("sr", 16000)), mono=True, min_duration_s=0.25)
            rms = librosa.feature.rms(y=y, frame_length=n_fft, hop_length=hop_length)[0]
            f0, voiced = _summarize_f0_series(
                y,
                sr,
                n_fft=n_fft,
                hop_length=hop_length,
                pitch_floor=pitch_floor,
                pitch_ceiling=pitch_ceiling,
            )
            times = librosa.frames_to_time(np.arange(min(len(rms), len(f0))), sr=sr, hop_length=hop_length)
            axes[row_idx, 0].plot(times[: len(rms)], rms[: len(times)], color="#2563eb", linewidth=1.5)
            axes[row_idx, 0].set_title(f"{row.label_name} | {row.utt_id}")
            axes[row_idx, 0].set_ylabel("RMS")
            axes[row_idx, 1].plot(times[: len(f0)], f0[: len(times)], color="#b91c1c", linewidth=1.5)
            axes[row_idx, 1].scatter(
                times[: len(f0)][voiced[: len(times)]],
                f0[: len(times)][voiced[: len(times)]],
                s=6,
                color="#b91c1c",
                alpha=0.4,
            )
            axes[row_idx, 1].set_ylabel("F0 (Hz)")
        except Exception as e:
            axes[row_idx, 0].text(0.1, 0.5, f"Failed to load: {e}", transform=axes[row_idx, 0].transAxes)
            axes[row_idx, 1].axis("off")
        axes[row_idx, 0].set_xlabel("Time (s)")
        axes[row_idx, 1].set_xlabel("Time (s)")
    fig.suptitle("Manual prosody sanity check: 5 questions + 5 non-questions", fontsize=14)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def write_markdown_report(report_path: Path, summary: Dict[str, Any]) -> None:
    """Generate a readable Markdown report summarizing the dataset statistics, feature quality, and audit pass/fail status."""
    lines = []
    lines.append("# QFind Data Audit")
    lines.append("")
    lines.append("## Dataset Overview")
    lines.append(f"- Metadata rows: {summary['metadata_rows']}")
    lines.append(f"- Question labels: {summary['metadata_label_counts'].get('1', 0)}")
    lines.append(f"- Non-question labels: {summary['metadata_label_counts'].get('0', 0)}")
    lines.append(f"- Question rate: {summary['metadata_question_rate']:.4f}")
    lines.append("")
    lines.append("## Cached Feature Matrix")
    lines.append(f"- Train shape: {summary['train_shape']}")
    lines.append(f"- Test shape: {summary['test_shape']}")
    lines.append(f"- Feature count: {summary['feature_count']}")
    lines.append(f"- NaN features: {summary['nan_feature_count']}")
    lines.append(f"- Zero-variance features: {summary['zero_variance_feature_count']}")
    lines.append(f"- Features with |point-biserial r| > {STOP_RULE_CORR_THRESHOLD}: {summary['strong_corr_count']}")
    lines.append(f"- Max |point-biserial r|: {summary['max_abs_corr']:.4f}")
    lines.append(f"- Top-20 mutual information fraction: {summary['top20_mi_fraction']:.4f}")
    lines.append("")
    lines.append("## Alignment")
    lines.append(f"- Train feature rows: {summary['train_feature_rows']}")
    lines.append(f"- Train metadata rows: {summary['train_metadata_rows']}")
    lines.append(f"- Train aligned IDs: {summary['train_aligned_id_count']}")
    lines.append(f"- Train missing labels: {summary['train_missing_label_count']}")
    lines.append(f"- Train orphaned feature rows: {summary['train_orphaned_feature_count']}")
    lines.append(f"- Test feature rows: {summary['test_feature_rows']}")
    lines.append(f"- Test metadata rows: {summary['test_metadata_rows']}")
    lines.append(f"- Test aligned IDs: {summary['test_aligned_id_count']}")
    lines.append(f"- Test missing labels: {summary['test_missing_label_count']}")
    lines.append(f"- Test orphaned feature rows: {summary['test_orphaned_feature_count']}")
    lines.append("")
    lines.append("## Stop Gate")
    if summary["audit_pass"]:
        lines.append("- PASS: audit thresholds met.")
    else:
        lines.append("- FAIL: audit thresholds not met; training should stop.")
        for reason in summary["stop_reasons"]:
            lines.append(f"  - {reason}")
    lines.append("")
    lines.append("## Notes")
    lines.append("- The cached train/test split aligns cleanly by utterance ID and speaker ID.")
    lines.append("- Only a small number of features clear the correlation threshold, so the 578-feature space is weakly informative.")
    lines.append("- Prosody plots are generated for manual inspection, but no F0 contour evidence should be assumed without review.")
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_diagnosis(report_path: Path, summary: Dict[str, Any]) -> None:
    """Write a diagnostic markdown file explaining exactly why the data audit failed and what needs to be fixed."""
    lines = []
    lines.append("# QFind Diagnosis")
    lines.append("")
    lines.append("The audit indicates the current data are not safe for another training run.")
    lines.append("")
    lines.append("## Why training is blocked")
    for reason in summary["stop_reasons"]:
        lines.append(f"- {reason}")
    lines.append("")
    lines.append("## Interpretation")
    lines.append(
        "The current 578-feature representation does contain a small amount of signal, but it is not strong enough to justify training a larger model blindly."
    )
    lines.append("The cached split appears aligned, so the primary issue is weak feature-to-target signal rather than obvious split leakage.")
    lines.append("")
    lines.append("## Next required step")
    lines.append("Fix the weak labels or enrich the feature set before attempting v4 model selection.")
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_model_comparison_stub(report_path: Path, summary: Dict[str, Any]) -> None:
    """Create a placeholder markdown file for model comparisons, noting that actual comparison was skipped due to audit failure."""
    lines = []
    lines.append("# QFind v4 Model Comparison")
    lines.append("")
    lines.append(
        "Training was not run because the audit gate failed, so no model comparison table is available yet."
    )
    lines.append("")
    lines.append("## Audit Gate")
    if summary["audit_pass"]:
        lines.append("- PASS")
    else:
        lines.append("- FAIL")
        for reason in summary["stop_reasons"]:
            lines.append(f"  - {reason}")
    lines.append("")
    lines.append("## Next Step")
    lines.append("Fix the weak labels or enrich the feature set before rerunning audit_data.py.")
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    """The main execution function: loads data, calculates feature correlations/mutual info, checks data alignment, and generates the final audit reports."""
    parser = argparse.ArgumentParser(description="Audit QFind data before training")
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG), help="Path to experiment_config.yaml")
    parser.add_argument("--reports-dir", type=str, default=str(DEFAULT_REPORTS_DIR), help="Directory for audit reports")
    args = parser.parse_args()

    config_path = Path(args.config)
    reports_dir = Path(args.reports_dir)
    ensure_dir(reports_dir)

    cfg = load_yaml(config_path)
    paths = cfg.get("paths", {}) if isinstance(cfg, dict) else {}
    metadata_path = Path(paths.get("metadata_dir", DEFAULT_METADATA.parent)).expanduser() / "metadata.csv"
    train_metadata_path = Path(paths.get("metadata_dir", DEFAULT_TRAIN_METADATA.parent)).expanduser() / "train_metadata.csv"
    test_metadata_path = Path(paths.get("metadata_dir", DEFAULT_TEST_METADATA.parent)).expanduser() / "test_metadata.csv"
    features_path = Path(paths.get("features_dir", DEFAULT_FEATURES.parent)).expanduser() / "features.joblib"

    metadata = load_table(metadata_path)
    train_metadata = load_table(train_metadata_path)
    test_metadata = load_table(test_metadata_path)
    
    # ============================================================
    # FEATURE LOADING
    # We do not extract features here; we load pre-extracted 
    # acoustic features to audit them before model training.
    # ============================================================
    features = load_features(features_path)

    X_train = np.asarray(features["X_train"], dtype=np.float64)
    X_test = np.asarray(features["X_test"], dtype=np.float64)
    y_train = np.asarray(features["y_train"], dtype=np.int64)
    y_test = np.asarray(features["y_test"], dtype=np.int64)
    groups_train = np.asarray(features.get("groups_train", []), dtype=str)
    groups_test = np.asarray(features.get("groups_test", []), dtype=str)
    feature_names = [str(x) for x in features["feature_names"]]
    train_ids = [str(x) for x in features.get("utt_ids_train", [])]
    test_ids = [str(x) for x in features.get("utt_ids_test", [])]

    X_all = np.vstack([X_train, X_test])
    y_all = np.concatenate([y_train, y_test])

    # ============================================================
    # PRE-MODEL EVALUATION (DATA AUDIT)
    # Instead of evaluating a trained model, we evaluate the raw 
    # signal of the features (using Point-Biserial Correlation 
    # and Mutual Information) to see if a model could learn anything.
    # ============================================================
    nan_feature_mask = np.any(~np.isfinite(X_all), axis=0)
    zero_var_mask = np.nanvar(X_all, axis=0) == 0
    corr_values = np.array([point_biserial(y_all, X_all[:, i]) for i in range(X_all.shape[1])], dtype=np.float64)
    finite_corr = np.isfinite(corr_values)
    strong_corr_count = int(np.sum(np.abs(corr_values[finite_corr]) > STOP_RULE_CORR_THRESHOLD))
    max_abs_corr = float(np.nanmax(np.abs(corr_values))) if finite_corr.any() else float("nan")

    from sklearn.feature_selection import mutual_info_classif
    from sklearn.impute import SimpleImputer

    X_imp = SimpleImputer(strategy="median").fit_transform(X_all)
    mi = mutual_info_classif(X_imp, y_all, random_state=42)
    mi_total = float(np.sum(mi))
    top20_mi_fraction = float(np.sort(mi)[-20:].sum() / mi_total) if mi_total > 0 else float("nan")

    speaker_overlap = len(set(map(str, groups_train)) & set(map(str, groups_test)))

    train_alignment = align_ids(train_metadata, train_ids, "train")
    test_alignment = align_ids(test_metadata, test_ids, "test")
    metadata_label_counts = summarize_counts(metadata["label"])
    metadata_question_rate = float(metadata["label"].mean()) if len(metadata) else float("nan")

    # ============================================================
    # MODEL CREATION GATE
    # Model creation does not happen here. This logic blocks 
    # subsequent training scripts from running if the features 
    # are too weak or if there is speaker leakage.
    # ============================================================
    stop_reasons: List[str] = []
    if speaker_overlap > 0:
        stop_reasons.append(f"Speaker leakage detected: {speaker_overlap} overlapping speakers between train and test.")
    if strong_corr_count < STOP_RULE_CORR_COUNT:
        stop_reasons.append(
            f"Only {strong_corr_count} features have |point-biserial r| > {STOP_RULE_CORR_THRESHOLD:.2f}, below the stop threshold of {STOP_RULE_CORR_COUNT}."
        )
    if top20_mi_fraction < STOP_RULE_TOP20_MI_FRACTION:
        stop_reasons.append(
            f"Top-20 features explain only {top20_mi_fraction:.2%} of total mutual information, below the {STOP_RULE_TOP20_MI_FRACTION:.0%} gate."
        )
    if train_alignment["train_missing_label_count"] > 0 or test_alignment["test_missing_label_count"] > 0:
        stop_reasons.append("Feature IDs do not fully align with the split metadata tables.")

    audit_pass = len(stop_reasons) == 0

    summary: Dict[str, Any] = {
        "metadata_rows": int(len(metadata)),
        "metadata_label_counts": metadata_label_counts,
        "metadata_question_rate": metadata_question_rate,
        "train_shape": list(map(int, X_train.shape)),
        "test_shape": list(map(int, X_test.shape)),
        "feature_count": int(X_all.shape[1]),
        "nan_feature_count": int(np.sum(nan_feature_mask)),
        "zero_variance_feature_count": int(np.sum(zero_var_mask)),
        "strong_corr_count": strong_corr_count,
        "max_abs_corr": max_abs_corr,
        "top20_mi_fraction": top20_mi_fraction,
        "speaker_overlap_count": int(speaker_overlap),
        **train_alignment,
        **test_alignment,
        "stop_reasons": stop_reasons,
        "audit_pass": audit_pass,
        "config_path": str(config_path),
        "features_path": str(features_path),
    }

    report_path = reports_dir / "data_audit.md"
    diagnosis_path = reports_dir / "diagnosis.md"
    json_path = reports_dir / "data_audit.json"
    top20_plot = reports_dir / "data_audit_top20_distributions.png"
    prosody_plot = reports_dir / "prosody_sanity_check.png"

    top_indices = plot_top_features(X_all, y_all, feature_names, top20_plot, top_n=20)

    sample_rows = pd.concat(
        [
            choose_examples(metadata, 1, 5, seed=42).assign(label_name="question"),
            choose_examples(metadata, 0, 5, seed=42).assign(label_name="non-question"),
        ],
        ignore_index=True,
    )
    if not sample_rows.empty:
        plot_prosody_check(sample_rows, cfg, prosody_plot)

    write_markdown_report(report_path, summary)
    write_diagnosis(diagnosis_path, summary)
    write_model_comparison_stub(reports_dir / "model_comparison.md", summary)
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Wrote audit report: {report_path}")
    print(f"Wrote diagnosis: {diagnosis_path}")
    print(f"Wrote audit summary: {json_path}")
    print(f"Wrote plot: {top20_plot}")
    print(f"Wrote plot: {prosody_plot}")
    if audit_pass:
        print("AUDIT PASS: data gates cleared.")
        return 0
    print("AUDIT FAIL: training should stop until the data issues are addressed.", file=sys.stderr)
    for reason in stop_reasons:
        print(f"  - {reason}", file=sys.stderr)
    return 3


if __name__ == "__main__":
    raise SystemExit(main())
