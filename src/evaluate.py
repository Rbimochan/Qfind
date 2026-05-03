#!/usr/bin/env python3
"""Evaluate a QFind artifact on the cached holdout split."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.feature_extraction_v4 import APPENDED_FEATURE_NAMES, extract_features_from_path


def load_yaml(path: Path) -> Dict[str, Any]:
    try:
        import yaml
    except Exception as e:
        raise RuntimeError("pyyaml is required for src/evaluate.py") from e
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError("Config YAML must be a mapping/dictionary")
    return data


def safe_float(value: Any, default: float = float("nan")) -> float:
    try:
        out = float(value)
        return out if np.isfinite(out) else default
    except Exception:
        return default


def load_augmented_holdout(features_path: Path, cfg: Dict[str, Any], use_v4: bool = True) -> Tuple[np.ndarray, np.ndarray, List[str], Any]:
    cached = joblib.load(features_path)
    if not isinstance(cached, dict):
        raise TypeError("features.joblib must contain a dict-like object")
    X_test = np.asarray(cached["X_test"], dtype=np.float32)
    y_test = np.asarray(cached["y_test"], dtype=np.int64)
    feature_names = [str(x) for x in cached["feature_names"]]
    if not use_v4:
        return X_test, y_test, feature_names, cached

    audio_paths = [str(x) for x in cached.get("audio_paths_test", [])]
    if not audio_paths:
        return X_test, y_test, feature_names, cached

    from joblib import Parallel, delayed

    results = Parallel(n_jobs=-1, prefer="processes")(
        delayed(extract_features_from_path)(REPO_ROOT / p if not Path(p).is_absolute() else Path(p), cfg)
        for p in audio_paths
    )
    full_names = [str(x) for x in results[0].names]
    extra_names = full_names[len(feature_names) :]
    extra_vectors = np.vstack([np.asarray(r.vector, dtype=np.float32)[len(feature_names) :] for r in results])
    X_test = np.hstack([X_test, extra_vectors])
    feature_names = feature_names + extra_names
    return X_test, y_test, feature_names, cached


def positive_scores(model: Any, X: np.ndarray) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        probs = np.asarray(model.predict_proba(X), dtype=np.float64)
        if probs.ndim != 2 or probs.shape[1] < 2:
            raise ValueError(f"Expected binary predict_proba output, got {probs.shape}")
        classes = getattr(model, "classes_", None)
        if classes is not None:
            classes = list(classes)
            if 1 in classes:
                return probs[:, classes.index(1)]
        return probs[:, 1]
    if hasattr(model, "decision_function"):
        raw = np.asarray(model.decision_function(X), dtype=np.float64).ravel()
        lo = float(np.nanmin(raw))
        hi = float(np.nanmax(raw))
        return (raw - lo) / (hi - lo) if hi > lo else np.full(raw.shape, 0.5, dtype=np.float64)
    raise ValueError("Model lacks predict_proba and decision_function")


def metrics_at_threshold(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> Dict[str, Any]:
    from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

    pred = (np.asarray(scores) >= float(threshold)).astype(int)
    return {
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, pred, labels=[0, 1]).tolist(),
    }


def ranking_metrics(y_true: np.ndarray, scores: np.ndarray) -> Dict[str, float]:
    from sklearn.metrics import average_precision_score, roc_auc_score

    out = {"roc_auc": float("nan"), "pr_auc": float("nan")}
    if len(np.unique(y_true)) < 2:
        return out
    try:
        out["roc_auc"] = float(roc_auc_score(y_true, scores))
    except Exception:
        pass
    try:
        out["pr_auc"] = float(average_precision_score(y_true, scores))
    except Exception:
        pass
    return out


def extract_feature_importance(model: Any, feature_names: List[str]) -> Tuple[List[str], List[float]]:
    if hasattr(model, "estimator"):
        return extract_feature_importance(model.estimator, feature_names)
    if hasattr(model, "base_estimator"):
        return extract_feature_importance(model.base_estimator, feature_names)
    if hasattr(model, "named_steps"):
        steps = model.named_steps
        classifier = steps.get("classifier")
        selector = steps.get("selector")
        if hasattr(classifier, "feature_importances_"):
            imps = np.asarray(classifier.feature_importances_, dtype=np.float64)
            if selector is not None and hasattr(selector, "get_support"):
                mask = selector.get_support()
                selected = [name for name, keep in zip(feature_names, mask, strict=False) if keep]
                if len(selected) == len(imps):
                    order = np.argsort(imps)[::-1]
                    return [selected[i] for i in order], [float(imps[i]) for i in order]
            order = np.argsort(imps)[::-1]
            return [feature_names[i] for i in order[: len(imps)]], [float(imps[i]) for i in order]
        if hasattr(classifier, "coef_"):
            coef = np.asarray(classifier.coef_)
            if coef.ndim == 2:
                coef = coef[0]
            if selector is not None and hasattr(selector, "get_support"):
                mask = selector.get_support()
                selected = [name for name, keep in zip(feature_names, mask, strict=False) if keep]
                if len(selected) == len(coef):
                    order = np.argsort(np.abs(coef))[::-1]
                    return [selected[i] for i in order], [float(coef[i]) for i in order]
            order = np.argsort(np.abs(coef))[::-1]
            return [feature_names[i] for i in order[: len(coef)]], [float(coef[i]) for i in order]
    return [], []


def save_plot(path: Path, fig) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    import matplotlib.pyplot as plt

    plt.close(fig)


def plot_confusion_matrix(cm: List[List[int]], out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(np.asarray(cm), annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion matrix")
    save_plot(out_path, fig)


def plot_roc(y_true: np.ndarray, scores: np.ndarray, out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve, auc

    fpr, tpr, _ = roc_curve(y_true, scores)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, label=f"ROC AUC = {auc(fpr, tpr):.4f}")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.legend(loc="lower right")
    ax.set_title("ROC curve")
    save_plot(out_path, fig)


def plot_pr(y_true: np.ndarray, scores: np.ndarray, out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve, average_precision_score

    precision, recall, _ = precision_recall_curve(y_true, scores)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(recall, precision, label=f"PR AUC = {average_precision_score(y_true, scores):.4f}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend(loc="lower left")
    ax.set_title("Precision-recall curve")
    save_plot(out_path, fig)


def plot_calibration(y_true: np.ndarray, scores: np.ndarray, out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.calibration import calibration_curve

    frac_pos, mean_pred = calibration_curve(y_true, scores, n_bins=10, strategy="quantile")
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(mean_pred, frac_pos, marker="o")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Fraction positive")
    ax.set_title("Calibration curve")
    save_plot(out_path, fig)


def plot_feature_importance(names: List[str], importances: List[float], out_path: Path) -> None:
    if not names or not importances:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    top_n = min(25, len(names))
    names = names[:top_n][::-1]
    values = importances[:top_n][::-1]
    fig, ax = plt.subplots(figsize=(10, max(5, 0.35 * top_n)))
    ax.barh(names, values, color="#2563eb")
    ax.set_title("Top feature importances")
    ax.set_xlabel("Importance / coefficient")
    save_plot(out_path, fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate a QFind artifact")
    parser.add_argument("--config", type=str, default=str(REPO_ROOT / "configs" / "experiment_config.yaml"))
    parser.add_argument("--artifact", type=str, default=str(REPO_ROOT / "model" / "qfind_v4_model.pkl"))
    parser.add_argument("--output", type=str, default=str(REPO_ROOT / "results" / "v4_eval_summary.json"))
    parser.add_argument("--use-v4-features", action="store_true", default=True)
    parser.add_argument("--no-v4-features", action="store_false", dest="use_v4_features")
    args = parser.parse_args()

    cfg = load_yaml(Path(args.config))
    paths = cfg.get("paths", {}) if isinstance(cfg, dict) else {}
    features_path = Path(paths.get("features_dir", "data/features")).expanduser() / "features.joblib"
    reports_dir = REPO_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    artifact = joblib.load(Path(args.artifact))
    model = artifact["pipeline"]
    threshold = safe_float(artifact.get("optimal_threshold"), 0.5)
    X_test, y_test, feature_names, cached = load_augmented_holdout(features_path, cfg, use_v4=args.use_v4_features)
    scores = positive_scores(model, X_test)
    rank = ranking_metrics(y_test, scores)
    thresh = metrics_at_threshold(y_test, scores, threshold)

    summary = {
        "artifact_path": str(Path(args.artifact)),
        "feature_count": int(len(feature_names)),
        "threshold": threshold,
        "roc_auc": rank["roc_auc"],
        "pr_auc": rank["pr_auc"],
        "f1": thresh["f1"],
        "precision": thresh["precision"],
        "recall": thresh["recall"],
        "confusion_matrix": thresh["confusion_matrix"],
        "feature_importance_available": False,
        "feature_names": feature_names,
    }

    names, importances = extract_feature_importance(model, feature_names)
    summary["feature_importance_available"] = bool(names and importances)
    if names and importances:
        summary["top_feature_names"] = names[:25]
        summary["top_feature_importances"] = [float(x) for x in importances[:25]]

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    plot_confusion_matrix(thresh["confusion_matrix"], reports_dir / "v4_confusion_matrix.png")
    plot_roc(y_test, scores, reports_dir / "v4_roc_curve.png")
    plot_pr(y_test, scores, reports_dir / "v4_pr_curve.png")
    plot_calibration(y_test, scores, reports_dir / "v4_calibration_curve.png")
    plot_feature_importance(names, importances, reports_dir / "v4_feature_importance.png")

    print(f"Wrote: {out_path}")
    print(f"ROC-AUC: {rank['roc_auc']:.4f}")
    print(f"PR-AUC:  {rank['pr_auc']:.4f}")
    print(f"F1:      {thresh['f1']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
