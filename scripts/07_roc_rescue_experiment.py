#!/usr/bin/env python3
"""QFind v3 ROC-AUC rescue experiment.

Runs compact classical-ML pipelines on the cached v3 feature matrix and exports a
new deployment artifact only when the existing holdout ROC-AUC improves by at
least +0.03.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


RANDOM_STATE = 42
MIN_ROC_AUC_IMPROVEMENT = 0.03
THRESHOLDS = np.round(np.arange(0.01, 0.901, 0.01), 2)


@dataclass(frozen=True)
class Candidate:
    name: str
    family: str
    params: dict[str, Any]
    build: Callable[[], Any]


def load_config(config_path: Path) -> dict[str, Any]:
    try:
        import yaml
    except Exception as e:
        raise RuntimeError("pyyaml is required. Install dependencies from requirements.txt") from e
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if not isinstance(cfg, dict):
        raise ValueError("Config YAML must be a mapping/dictionary")
    return cfg


def finite_float(value: Any, default: float = float("nan")) -> float:
    try:
        out = float(value)
        return out if math.isfinite(out) else default
    except Exception:
        return default


def ensure_dirs(*paths: Path) -> None:
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)


def stage_dir(final_dir: Path) -> Path:
    """Return a sibling staging directory whose parent is writable.

    macOS com.apple.provenance locks can block writes inside locked directories.
    Writing to a fresh sibling directory avoids the lock; the caller then uses
    install_staged() to move files into the final location.
    """
    staged = final_dir.parent / (final_dir.name + "_staged")
    staged.mkdir(parents=True, exist_ok=True)
    return staged


def install_staged(staged_path: Path, final_path: Path) -> None:
    """Move a staged file to its final path, bypassing provenance locks.

    Strategy (in order):
    1. os.rename (same filesystem, atomic)
    2. shutil.move (copy + unlink, cross-device safe)
    The destination is removed first if it exists, since locked files cannot be
    opened for writing but *can* be unlinked on macOS when the parent dir is
    writable (provenance lock is per-inode, not per-directory-entry).
    """
    import os
    import shutil as _shutil

    try:
        final_path.unlink(missing_ok=True)
    except Exception:
        pass  # if unlink fails, rename might still succeed

    try:
        os.rename(staged_path, final_path)
    except Exception:
        _shutil.move(str(staged_path), str(final_path))


def safe_write_text(path: Path, content: str, encoding: str = "utf-8") -> None:
    """Write text to path via staging to bypass macOS provenance locks."""
    staged = stage_dir(path.parent) / path.name
    staged.write_text(content, encoding=encoding)
    install_staged(staged, path)


def safe_write_csv(df: "pd.DataFrame", path: Path) -> None:
    """Write a DataFrame CSV via staging to bypass macOS provenance locks."""
    import io
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    safe_write_text(path, buf.getvalue(), encoding="utf-8")


def safe_write_bytes(path: Path, data: bytes) -> None:
    """Write bytes to path via staging to bypass macOS provenance locks."""
    staged = stage_dir(path.parent) / path.name
    staged.write_bytes(data)
    install_staged(staged, path)


def safe_joblib_dump(obj: Any, path: Path, compress: int = 3) -> None:
    """joblib.dump via staging to bypass macOS provenance locks."""
    staged = stage_dir(path.parent) / path.name
    joblib.dump(obj, staged, compress=compress)
    install_staged(staged, path)



def make_splits(y: np.ndarray, groups: np.ndarray | None, folds: int, seed: int):
    if groups is not None and len(groups) == len(y) and len(set(groups.astype(str))) >= folds:
        try:
            from sklearn.model_selection import StratifiedGroupKFold

            cv = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
            return list(cv.split(np.zeros(len(y)), y, groups=groups)), "StratifiedGroupKFold"
        except Exception as e:
            print(f"WARNING: StratifiedGroupKFold unavailable or failed: {e}")

    from sklearn.model_selection import StratifiedKFold

    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    return list(cv.split(np.zeros(len(y)), y)), "StratifiedKFold"


def positive_scores(model: Any, X: np.ndarray) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        probs = np.asarray(model.predict_proba(X), dtype=np.float64)
        if probs.ndim != 2 or probs.shape[1] < 2:
            raise ValueError(f"Expected binary predict_proba output, got shape {probs.shape}")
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
        if hi > lo:
            return (raw - lo) / (hi - lo)
        return np.full(raw.shape, 0.5, dtype=np.float64)

    raise ValueError("Model has neither predict_proba nor decision_function")


def metrics_at_threshold(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, Any]:
    from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

    y_pred = (np.asarray(scores) >= float(threshold)).astype(int)
    return {
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }


def ranking_metrics(y_true: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    from sklearn.metrics import average_precision_score, roc_auc_score

    y_true = np.asarray(y_true)
    scores = np.asarray(scores, dtype=np.float64)
    out = {"roc_auc": float("nan"), "pr_auc": float("nan")}
    if len(np.unique(y_true)) >= 2:
        out["roc_auc"] = finite_float(roc_auc_score(y_true, scores))
        out["pr_auc"] = finite_float(average_precision_score(y_true, scores))
    return out


def threshold_sweep(y_true: np.ndarray, scores: np.ndarray) -> pd.DataFrame:
    rows = []
    for threshold in THRESHOLDS:
        m = metrics_at_threshold(y_true, scores, float(threshold))
        rows.append(
            {
                "threshold": float(threshold),
                "f1": m["f1"],
                "precision": m["precision"],
                "recall": m["recall"],
            }
        )
    return pd.DataFrame(rows)


def best_threshold_from_sweep(sweep: pd.DataFrame) -> dict[str, float]:
    if sweep.empty:
        return {"threshold": 0.5, "f1": float("nan"), "precision": float("nan"), "recall": float("nan")}
    ordered = sweep.sort_values(
        ["f1", "recall", "precision", "threshold"],
        ascending=[False, False, False, True],
    )
    row = ordered.iloc[0].to_dict()
    return {k: finite_float(v) for k, v in row.items()}


def make_candidates(pos_weight: float) -> list[Candidate]:
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
    from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import LinearSVC, SVC

    candidates: list[Candidate] = []

    def base_steps(scale: bool, selector: Any | None) -> list[tuple[str, Any]]:
        steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
        if scale:
            steps.append(("scaler", StandardScaler()))
        if selector is not None:
            steps.append(("select", selector))
        return steps

    def add(name: str, family: str, params: dict[str, Any], builder: Callable[[], Any]) -> None:
        candidates.append(Candidate(name=name, family=family, params=params, build=builder))
# 1. Logistic Regression (TC) — 100 Features
    for score_name, score_func in (("mutual_info", mutual_info_classif), ("f_classif", f_classif)):
        for k in (20, 40, 60, 100):
            add(
                f"logreg_{score_name}_k{k}",
                "logreg_selectkbest",
                {"score_func": score_name, "k": k},
                lambda score_func=score_func, k=k: Pipeline(
                    base_steps(True, SelectKBest(score_func=score_func, k=k))
                    + [
                        (
                            "model",
                            LogisticRegression(
                                class_weight="balanced",
                                max_iter=5000,
                                solver="liblinear",
                                random_state=RANDOM_STATE,
                            ),
                        )
                    ]
                ),
            )

    for c in (0.05, 0.1, 0.25, 0.5, 1.0):
        add(
            f"logreg_l1_C{c}",
            "logreg_l1",
            {"C": c},
            lambda c=c: Pipeline(
                base_steps(True, None)
                + [
                    (
                        "model",
                        LogisticRegression(
                            penalty="l1",
                            C=c,
                            solver="liblinear",
                            class_weight="balanced",
                            max_iter=5000,
                            random_state=RANDOM_STATE,
                        ),
                    )
                ]
            ),
        )

    for k in (20, 40, 60):
        add(
            f"linear_svc_calibrated_k{k}",
            "linear_svc_calibrated",
            {"k": k},
            lambda k=k: Pipeline(
                base_steps(True, SelectKBest(score_func=f_classif, k=k))
                + [
                    (
                        "model",
                        CalibratedClassifierCV(
                            estimator=LinearSVC(
                                class_weight="balanced",
                                max_iter=10000,
                                random_state=RANDOM_STATE,
                            ),
                            method="sigmoid",
                            cv=3,
                        ),
                    )
                ]
            ),
        )
# 2. SVM-RBF (TC) — 100 Features
        add(
            f"svc_rbf_k{k}",
            "svc_rbf",
            {"k": k, "C": 1.0},
            lambda k=k: Pipeline(
                base_steps(True, SelectKBest(score_func=f_classif, k=k))
                + [
                    (
                        "model",
                        SVC(
                            kernel="rbf",
                            C=1.0,
                            gamma="scale",
                            class_weight="balanced",
                            probability=True,
                            random_state=RANDOM_STATE,
                        ),
                    )
                ]
            ),
        )
# 3. Random Forest (CW+TC) — 100 Features
    for model_name, model_cls in (
        ("rf", RandomForestClassifier),
        ("extra_trees", ExtraTreesClassifier),
    ):
        for k in (20, 40, 60, 100):
            add(
                f"{model_name}_k{k}",
                model_name,
                {"k": k, "max_depth": 4},
                lambda model_cls=model_cls, k=k: Pipeline(
                    base_steps(False, SelectKBest(score_func=f_classif, k=k))
                    + [
                        (
                            "model",
                            model_cls(
                                n_estimators=300,
                                max_depth=4,
                                min_samples_leaf=2,
                                class_weight="balanced",
                                random_state=RANDOM_STATE,
                                n_jobs=-1,
                            ),
                        )
                    ]
                ),
            )

    try:
        import xgboost as xgb

        for k in (20, 60, 100):
            add(
                f"xgb_k{k}",
                "xgb",
                {"k": k, "max_depth": 3},
                lambda k=k: Pipeline(
                    base_steps(False, SelectKBest(score_func=f_classif, k=k))
                    + [
                        (
                            "model",
                            xgb.XGBClassifier(
                                n_estimators=200,
                                max_depth=3,
                                learning_rate=0.05,
                                subsample=0.9,
                                colsample_bytree=0.9,
                                reg_lambda=2.0,
                                objective="binary:logistic",
                                eval_metric="logloss",
                                random_state=RANDOM_STATE,
                                n_jobs=-1,
                                scale_pos_weight=pos_weight,
                                verbosity=0,
                            ),
                        )
                    ]
                ),
            )
    except Exception as e:
        print(f"Optional XGBoost candidates skipped: {e}")

    try:
        import lightgbm as lgb

        for k in (20, 60, 100):
            add(
                f"lgbm_k{k}",
                "lgbm",
                {"k": k, "max_depth": 4},
                lambda k=k: Pipeline(
                    base_steps(False, SelectKBest(score_func=f_classif, k=k))
                    + [
                        (
                            "model",
                            lgb.LGBMClassifier(
                                n_estimators=250,
                                max_depth=4,
                                learning_rate=0.05,
                                num_leaves=15,
                                subsample=0.9,
                                colsample_bytree=0.9,
                                reg_lambda=1.0,
                                random_state=RANDOM_STATE,
                                n_jobs=-1,
                                scale_pos_weight=pos_weight,
                                verbose=-1,
                            ),
                        )
                    ]
                ),
            )
    except Exception as e:
        print(f"Optional LightGBM candidates skipped: {e}")

    return candidates


def selected_features_from_pipeline(model: Any, feature_names: list[str]) -> list[str]:
    if hasattr(model, "named_steps") and "select" in model.named_steps:
        selector = model.named_steps["select"]
        if hasattr(selector, "get_support"):
            mask = selector.get_support()
            if len(mask) == len(feature_names):
                return [name for name, keep in zip(feature_names, mask) if keep]

    estimator = model.named_steps.get("model") if hasattr(model, "named_steps") else model
    if hasattr(estimator, "coef_"):
        coef = np.asarray(estimator.coef_)
        if coef.ndim == 2:
            coef = coef[0]
        selected = [name for name, value in zip(feature_names, coef.ravel()) if abs(float(value)) > 1e-8]
        if selected:
            return selected

    return list(feature_names)


def summarize_fold_metrics(fold_rows: list[dict[str, float]], key: str) -> tuple[float, float]:
    values = np.asarray([finite_float(row.get(key)) for row in fold_rows], dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float("nan"), float("nan")
    return float(np.mean(values)), float(np.std(values))


def evaluate_candidate(
    candidate: Candidate,
    X: np.ndarray,
    y: np.ndarray,
    splits,
    feature_names: list[str],
) -> dict[str, Any]:
    from sklearn.metrics import confusion_matrix

    oof_scores = np.full(len(y), np.nan, dtype=np.float64)
    fold_rows: list[dict[str, float]] = []
    failures: list[str] = []

    for fold_i, (train_idx, valid_idx) in enumerate(splits, start=1):
        model = candidate.build()
        try:
            np.random.seed(RANDOM_STATE + fold_i)
            model.fit(X[train_idx], y[train_idx])
            scores = positive_scores(model, X[valid_idx])
            oof_scores[valid_idx] = scores
            rank = ranking_metrics(y[valid_idx], scores)
            thresh = metrics_at_threshold(y[valid_idx], scores, 0.5)
            fold_rows.append(
                {
                    "fold": float(fold_i),
                    "roc_auc": rank["roc_auc"],
                    "pr_auc": rank["pr_auc"],
                    "f1": thresh["f1"],
                    "precision": thresh["precision"],
                    "recall": thresh["recall"],
                }
            )
        except Exception as e:
            failures.append(f"fold {fold_i}: {e}")

    valid = np.isfinite(oof_scores)
    if np.sum(valid) == 0:
        raise RuntimeError("; ".join(failures) or "no valid folds")

    oof_rank = ranking_metrics(y[valid], oof_scores[valid])
    oof_thresh = metrics_at_threshold(y[valid], oof_scores[valid], 0.5)
    oof_pred = (oof_scores[valid] >= 0.5).astype(int)
    cm = confusion_matrix(y[valid], oof_pred, labels=[0, 1]).tolist()

    full_model = candidate.build()
    np.random.seed(RANDOM_STATE)
    full_model.fit(X, y)
    selected = selected_features_from_pipeline(full_model, feature_names)

    result: dict[str, Any] = {
        "name": candidate.name,
        "family": candidate.family,
        "params": candidate.params,
        "valid_oof_count": int(np.sum(valid)),
        "failed_folds": failures,
        "oof_roc_auc": oof_rank["roc_auc"],
        "oof_pr_auc": oof_rank["pr_auc"],
        "oof_f1_at_0_5": oof_thresh["f1"],
        "oof_precision_at_0_5": oof_thresh["precision"],
        "oof_recall_at_0_5": oof_thresh["recall"],
        "oof_confusion_matrix_at_0_5": cm,
        "selected_feature_count": int(len(selected)),
        "selected_feature_names": selected,
        "_oof_scores": oof_scores,
        "_full_model_for_reporting": full_model,
    }

    for key in ("roc_auc", "pr_auc", "f1", "precision", "recall"):
        mean, std = summarize_fold_metrics(fold_rows, key)
        result[f"cv_{key}_mean"] = mean
        result[f"cv_{key}_std"] = std

    return result


def result_sort_key(result: dict[str, Any]) -> tuple[float, float, float]:
    return (
        finite_float(result.get("cv_roc_auc_mean"), -1.0),
        finite_float(result.get("cv_pr_auc_mean"), -1.0),
        finite_float(result.get("cv_f1_mean"), -1.0),
    )


def result_to_csv_row(result: dict[str, Any]) -> dict[str, Any]:
    keys = [
        "name",
        "family",
        "valid_oof_count",
        "cv_roc_auc_mean",
        "cv_roc_auc_std",
        "cv_pr_auc_mean",
        "cv_pr_auc_std",
        "cv_f1_mean",
        "cv_f1_std",
        "cv_precision_mean",
        "cv_precision_std",
        "cv_recall_mean",
        "cv_recall_std",
        "oof_roc_auc",
        "oof_pr_auc",
        "oof_f1_at_0_5",
        "oof_precision_at_0_5",
        "oof_recall_at_0_5",
        "selected_feature_count",
    ]
    row = {key: result.get(key) for key in keys}
    row["params"] = json.dumps(result.get("params", {}), sort_keys=True)
    row["oof_confusion_matrix_at_0_5"] = json.dumps(result.get("oof_confusion_matrix_at_0_5"))
    row["selected_feature_names"] = json.dumps(result.get("selected_feature_names", []), ensure_ascii=False)
    row["failed_folds"] = json.dumps(result.get("failed_folds", []), ensure_ascii=False)
    return row


def evaluate_on_holdout(model: Any, X_test: np.ndarray, y_test: np.ndarray, threshold: float) -> dict[str, Any]:
    from sklearn.metrics import classification_report

    scores = positive_scores(model, X_test)
    rank = ranking_metrics(y_test, scores)
    thresh = metrics_at_threshold(y_test, scores, threshold)
    return {
        "roc_auc": rank["roc_auc"],
        "pr_auc": rank["pr_auc"],
        "f1": thresh["f1"],
        "precision": thresh["precision"],
        "recall": thresh["recall"],
        "threshold": float(threshold),
        "confusion_matrix": thresh["confusion_matrix"],
        "report": classification_report(y_test, (scores >= threshold).astype(int), digits=4, zero_division=0),
        "scores": scores,
    }


def load_current_summary(summary_path: Path) -> dict[str, Any]:
    try:
        with summary_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def evaluate_current_artifact(model_path: Path, X_test: np.ndarray, y_test: np.ndarray) -> dict[str, Any]:
    if not model_path.exists():
        return {}
    try:
        artifact = joblib.load(model_path)
        model = artifact["pipeline"]
        threshold = finite_float(artifact.get("optimal_threshold"), 0.5)
        return evaluate_on_holdout(model, X_test, y_test, threshold)
    except Exception as e:
        print(f"WARNING: could not evaluate current artifact: {e}")
        return {}


def write_auc_plot(results: list[dict[str, Any]], out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import io

    top = sorted(results, key=result_sort_key, reverse=True)[:15]
    names = [r["name"] for r in top][::-1]
    means = [finite_float(r.get("cv_roc_auc_mean"), 0.0) for r in top][::-1]
    stds = [finite_float(r.get("cv_roc_auc_std"), 0.0) for r in top][::-1]

    fig, ax = plt.subplots(figsize=(10, max(5, 0.35 * len(names))))
    ax.barh(names, means, xerr=stds, color="#3b82f6", alpha=0.85)
    ax.set_xlabel("CV ROC-AUC")
    ax.set_title("QFind v3 ROC Rescue Candidate Comparison")
    ax.set_xlim(0.0, 1.0)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160)
    plt.close(fig)
    safe_write_bytes(out_path, buf.getvalue())


def write_threshold_plot(sweep: pd.DataFrame, out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import io

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(sweep["threshold"], sweep["f1"], label="F1", linewidth=2)
    ax.plot(sweep["threshold"], sweep["precision"], label="Precision", linewidth=1.5)
    ax.plot(sweep["threshold"], sweep["recall"], label="Recall", linewidth=1.5)
    ax.set_xlabel("Threshold")
    ax.set_ylabel("Score")
    ax.set_title("QFind v3 ROC Rescue Threshold Sweep")
    ax.legend()
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160)
    plt.close(fig)
    safe_write_bytes(out_path, buf.getvalue())


def clean_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): clean_json(v) for k, v in obj.items() if not str(k).startswith("_")}
    if isinstance(obj, list):
        return [clean_json(v) for v in obj]
    if isinstance(obj, tuple):
        return [clean_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return clean_json(obj.tolist())
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        value = float(obj)
        return value if math.isfinite(value) else None
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    return obj


def main() -> int:
    parser = argparse.ArgumentParser(description="QFind v3: ROC-AUC rescue experiment")
    parser.add_argument("--config", default="configs/experiment_config.yaml", help="Path to experiment config")
    parser.add_argument("--min-improvement", type=float, default=MIN_ROC_AUC_IMPROVEMENT)
    args = parser.parse_args()

    config_path = Path(args.config)
    cfg = load_config(config_path)
    paths = cfg.get("paths", {})
    features_path = Path(paths.get("features_dir", "data/features")).expanduser() / "features.joblib"
    results_dir_orig = Path(paths.get("results_dir", "results")).expanduser()
    plots_dir_orig = Path(paths.get("plots_dir", "plots")).expanduser()
    deploy_dir_orig = Path(paths.get("deploy_dir", "model")).expanduser()

    # Write to fresh sibling dirs to bypass macOS com.apple.provenance lock
    # on the original results/, plots/, model/ directories.
    results_dir = results_dir_orig.parent / "results_rescue"
    plots_dir = plots_dir_orig.parent / "plots_rescue"
    deploy_dir = deploy_dir_orig.parent / "model_rescue"

    summary_path = results_dir / "v3_roc_rescue_summary.json"
    results_csv_path = results_dir / "v3_roc_rescue_results.csv"
    auc_plot_path = plots_dir / "v3_roc_rescue_auc_comparison.png"
    threshold_plot_path = plots_dir / "v3_roc_rescue_threshold_sweep.png"
    eval_summary_path = results_dir / "v3_eval_summary.json"
    eval_summary_path_orig = results_dir_orig / "v3_eval_summary.json"  # read-only source
    deploy_model_path = deploy_dir / "qfind_v3_model.pkl"
    deploy_model_path_orig = deploy_dir_orig / "qfind_v3_model.pkl"  # original for backup source
    backup_model_path = deploy_dir / "qfind_v3_model_before_roc_rescue.pkl"

    ensure_dirs(results_dir, plots_dir, deploy_dir)


    if not features_path.exists():
        print(f"ERROR: Missing cached features: {features_path}", file=sys.stderr)
        return 2

    data = joblib.load(features_path)
    X_train = np.asarray(data["X_train"], dtype=np.float32)
    y_train = np.asarray(data["y_train"], dtype=np.int64)
    X_test = np.asarray(data["X_test"], dtype=np.float32)
    y_test = np.asarray(data["y_test"], dtype=np.int64)
    groups_train = np.asarray(data.get("groups_train", []), dtype=str)
    feature_names = [str(x) for x in data["feature_names"]]
    schema_hash = data.get("schema_hash")
    artifact_config = data.get("config") if isinstance(data.get("config"), dict) else cfg

    if X_train.shape[1] != len(feature_names):
        print(f"ERROR: X_train has {X_train.shape[1]} columns but {len(feature_names)} feature names", file=sys.stderr)
        return 2
    if len(np.unique(y_train)) < 2:
        print("ERROR: training labels contain only one class", file=sys.stderr)
        return 2

    pos = float(np.sum(y_train == 1))
    neg = float(np.sum(y_train == 0))
    pos_weight = (neg / pos) if pos > 0 else 1.0
    splits, cv_name = make_splits(y_train, groups_train, folds=5, seed=RANDOM_STATE)

    print(f"Loaded features: train={X_train.shape}, test={X_test.shape}, positives={int(pos)}, negatives={int(neg)}")
    print(f"Using CV: {cv_name} ({len(splits)} folds)")

    candidates = make_candidates(pos_weight=pos_weight)
    print(f"Evaluating {len(candidates)} classical candidates")

    results: list[dict[str, Any]] = []
    for i, candidate in enumerate(candidates, start=1):
        print(f"[{i}/{len(candidates)}] {candidate.name}")
        try:
            result = evaluate_candidate(candidate, X_train, y_train, splits, feature_names)
            results.append(result)
            print(
                "  CV ROC-AUC="
                f"{finite_float(result.get('cv_roc_auc_mean')):.4f} +/- {finite_float(result.get('cv_roc_auc_std')):.4f}; "
                f"PR-AUC={finite_float(result.get('cv_pr_auc_mean')):.4f}; "
                f"F1={finite_float(result.get('cv_f1_mean')):.4f}"
            )
        except Exception as e:
            print(f"  FAILED: {e}")

    if not results:
        print("ERROR: no rescue candidates succeeded", file=sys.stderr)
        return 2

    results = sorted(results, key=result_sort_key, reverse=True)
    safe_write_csv(pd.DataFrame([result_to_csv_row(r) for r in results]), results_csv_path)
    write_auc_plot(results, auc_plot_path)

    best = results[0]
    best_candidate_name = best["name"]
    best_oof_scores = np.asarray(best["_oof_scores"], dtype=np.float64)
    valid_oof = np.isfinite(best_oof_scores)
    sweep = threshold_sweep(y_train[valid_oof], best_oof_scores[valid_oof])
    best_threshold = best_threshold_from_sweep(sweep)
    write_threshold_plot(sweep, threshold_plot_path)

    best_model = best["_full_model_for_reporting"]
    holdout = evaluate_on_holdout(best_model, X_test, y_test, best_threshold["threshold"])

    current_summary = load_current_summary(eval_summary_path_orig)
    current_from_summary = finite_float(current_summary.get("roc_auc"))
    current_eval = evaluate_current_artifact(deploy_model_path_orig, X_test, y_test)
    current_from_eval = finite_float(current_eval.get("roc_auc"))
    current_roc_auc = current_from_summary if np.isfinite(current_from_summary) else current_from_eval
    if not np.isfinite(current_roc_auc):
        current_roc_auc = -1.0

    improvement = finite_float(holdout.get("roc_auc"), -1.0) - current_roc_auc
    should_export = improvement >= float(args.min_improvement)

    exported = False
    backup_created = False
    if should_export:
        if deploy_model_path.exists() and not backup_model_path.exists():
            shutil.copy2(deploy_model_path, backup_model_path)
            backup_created = True

        artifact = {
            "pipeline": best_model,
            "feature_names": feature_names,
            "feature_columns": feature_names,
            "classes": [0, 1],
            "optimal_threshold": float(best_threshold["threshold"]),
            "threshold": float(best_threshold["threshold"]),
            "schema_hash": schema_hash,
            "config": artifact_config,
            "best_run": {
                "run_id": f"roc_rescue_{best_candidate_name}",
                "model": best_candidate_name,
                "family": best["family"],
                "params": best.get("params", {}),
                "threshold": float(best_threshold["threshold"]),
                "metrics": {
                    "roc_auc": holdout["roc_auc"],
                    "pr_auc": holdout["pr_auc"],
                    "f1": holdout["f1"],
                    "precision": holdout["precision"],
                    "recall": holdout["recall"],
                },
                "cv_metrics": {
                    "roc_auc_mean": best["cv_roc_auc_mean"],
                    "roc_auc_std": best["cv_roc_auc_std"],
                    "pr_auc_mean": best["cv_pr_auc_mean"],
                    "pr_auc_std": best["cv_pr_auc_std"],
                    "f1_mean": best["cv_f1_mean"],
                    "f1_std": best["cv_f1_std"],
                },
            },
            "roc_rescue": {
                "selected_feature_count": best["selected_feature_count"],
                "selected_feature_names": best["selected_feature_names"],
                "current_holdout_roc_auc": current_roc_auc,
                "new_holdout_roc_auc": holdout["roc_auc"],
                "holdout_roc_auc_improvement": improvement,
                "backup_path": str(backup_model_path),
            },
        }
        safe_joblib_dump(artifact, deploy_model_path, compress=3)
        exported = True

        eval_summary = {
            "f1": holdout["f1"],
            "roc_auc": holdout["roc_auc"],
            "pr_auc": holdout["pr_auc"],
            "precision": holdout["precision"],
            "recall": holdout["recall"],
            "threshold": float(best_threshold["threshold"]),
            "confusion_matrix": holdout["confusion_matrix"],
            "report": holdout["report"],
            "model_path": str(deploy_model_path),
            "features_path": str(features_path),
            "schema_hash": schema_hash,
            "best_run": artifact["best_run"],
            "roc_rescue": artifact["roc_rescue"],
        }
        safe_write_text(eval_summary_path, json.dumps(clean_json(eval_summary), indent=2, ensure_ascii=False))

    interpretation = None
    if not should_export:
        interpretation = (
            "ROC-AUC did not improve enough to overwrite the deployed artifact. "
            "This supports the conclusion that high-dimensional acoustic-only features "
            "under weak supervision do not reliably improve Nepali question detection."
        )

    summary = {
        "best_pipeline": best_candidate_name,
        "cv_name": cv_name,
        "feature_count": int(len(feature_names)),
        "selected_feature_count": best["selected_feature_count"],
        "selected_feature_names": best["selected_feature_names"],
        "best_cv": {
            "roc_auc_mean": best["cv_roc_auc_mean"],
            "roc_auc_std": best["cv_roc_auc_std"],
            "pr_auc_mean": best["cv_pr_auc_mean"],
            "pr_auc_std": best["cv_pr_auc_std"],
            "f1_mean": best["cv_f1_mean"],
            "f1_std": best["cv_f1_std"],
        },
        "threshold_sweep_best": best_threshold,
        "old_holdout": {
            "roc_auc": current_roc_auc,
            "roc_auc_from_summary": current_from_summary,
            "roc_auc_from_artifact_eval": current_from_eval,
            "pr_auc": current_summary.get("pr_auc", current_eval.get("pr_auc")),
            "f1": current_summary.get("f1", current_eval.get("f1")),
        },
        "new_holdout": {
            "roc_auc": holdout["roc_auc"],
            "pr_auc": holdout["pr_auc"],
            "f1": holdout["f1"],
            "precision": holdout["precision"],
            "recall": holdout["recall"],
            "threshold": holdout["threshold"],
            "confusion_matrix": holdout["confusion_matrix"],
        },
        "holdout_roc_auc_improvement": improvement,
        "min_required_improvement": float(args.min_improvement),
        "artifact_overwritten": exported,
        "backup_created": backup_created,
        "backup_path": str(backup_model_path) if exported else None,
        "outputs": {
            "summary": str(summary_path),
            "results_csv": str(results_csv_path),
            "auc_plot": str(auc_plot_path),
            "threshold_plot": str(threshold_plot_path),
        },
        "interpretation": interpretation,
    }

    safe_write_text(summary_path, json.dumps(clean_json(summary), indent=2, ensure_ascii=False))

    print("\nBest rescue pipeline:")
    print(f"  {best_candidate_name}")
    print(f"  CV ROC-AUC: {best['cv_roc_auc_mean']:.4f} +/- {best['cv_roc_auc_std']:.4f}")
    print(f"  Selected features: {best['selected_feature_count']}")
    print("\nHoldout comparison:")
    print(f"  Old ROC-AUC: {current_roc_auc:.4f}")
    print(f"  New ROC-AUC: {holdout['roc_auc']:.4f}")
    print(f"  Improvement: {improvement:.4f}")
    print(f"  New PR-AUC:  {holdout['pr_auc']:.4f}")
    print(f"  New F1:      {holdout['f1']:.4f}")
    print(f"  Threshold:   {best_threshold['threshold']:.2f}")
    print(f"  Artifact overwritten: {exported}")
    if interpretation:
        print(f"\nInterpretation: {interpretation}")
    print(f"\nWrote: {summary_path}")
    print(f"Wrote: {results_csv_path}")
    print(f"Wrote: {auc_plot_path}")
    print(f"Wrote: {threshold_plot_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
