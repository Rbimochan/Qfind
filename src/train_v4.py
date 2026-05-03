#!/usr/bin/env python3
"""QFind v4 training.

This script is intentionally audit-gated. It loads the cached v3 feature matrix,
optionally appends the new v4 prosodic features, compares a small set of
classical leakage-safe pipelines, calibrates the winner, tunes the threshold on
out-of-fold probabilities, and exports `model/qfind_v4_model.pkl` only when the
candidate meaningfully improves the current deployed model.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from itertools import product
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.feature_extraction_v4 import APPENDED_FEATURE_NAMES, extract_features_from_path


RANDOM_STATE = 42
THRESHOLDS = np.round(np.arange(0.01, 0.91, 0.01), 2)


def load_yaml(path: Path) -> Dict[str, Any]:
    try:
        import yaml
    except Exception as e:
        raise RuntimeError("pyyaml is required for src/train_v4.py") from e
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError("Config YAML must be a mapping/dictionary")
    return data


def safe_float(value: Any, default: float = float("nan")) -> float:
    try:
        out = float(value)
        return out if math.isfinite(out) else default
    except Exception:
        return default


def write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    write_text(path, json.dumps(payload, indent=2, ensure_ascii=False))


def load_audit_gate(reports_dir: Path) -> Dict[str, Any]:
    audit_path = reports_dir / "data_audit.json"
    if not audit_path.exists():
        raise FileNotFoundError(
            f"Missing audit summary: {audit_path}. Run python audit_data.py first."
        )
    with audit_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError("Audit summary must be a JSON object")
    return data


def load_cached_features(features_path: Path) -> Dict[str, Any]:
    obj = joblib.load(features_path)
    if not isinstance(obj, dict):
        raise TypeError("features.joblib must contain a dict-like object")
    return obj


def make_cv(y: np.ndarray, groups: np.ndarray | None, folds: int = 5):
    if groups is not None and len(groups) == len(y) and len(set(map(str, groups))) >= folds:
        try:
            from sklearn.model_selection import StratifiedGroupKFold

            return StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE), "StratifiedGroupKFold"
        except Exception:
            pass
    from sklearn.model_selection import StratifiedKFold

    return StratifiedKFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE), "StratifiedKFold"


def _positive_scores(model: Any, X: np.ndarray) -> np.ndarray:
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


def threshold_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> Dict[str, Any]:
    from sklearn.metrics import confusion_matrix, fbeta_score, f1_score, precision_score, recall_score

    pred = (np.asarray(scores) >= float(threshold)).astype(int)
    return {
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "f2": float(fbeta_score(y_true, pred, beta=2.0, zero_division=0)),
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


def sweep_thresholds(y_true: np.ndarray, scores: np.ndarray) -> Tuple[pd.DataFrame, Dict[str, float]]:
    rows: List[Dict[str, float]] = []
    for threshold in THRESHOLDS:
        m = threshold_metrics(y_true, scores, float(threshold))
        rows.append(
            {
                "threshold": float(threshold),
                "f1": m["f1"],
                "f2": m["f2"],
                "precision": m["precision"],
                "recall": m["recall"],
            }
        )
    sweep = pd.DataFrame(rows)
    if sweep.empty:
        return sweep, {"threshold": 0.5, "f1": float("nan"), "f2": float("nan"), "precision": float("nan"), "recall": float("nan")}
    best = sweep.sort_values(["f2", "f1", "recall", "precision", "threshold"], ascending=[False, False, False, False, True]).iloc[0]
    return sweep, {k: safe_float(best[k]) for k in ("threshold", "f1", "f2", "precision", "recall")}


def append_v4_features(
    split_name: str,
    cached: Dict[str, Any],
    cfg: Dict[str, Any],
    *,
    limit: int | None = None,
) -> Tuple[np.ndarray, List[str]]:
    base_X = np.asarray(cached[f"X_{split_name}"], dtype=np.float32)
    audio_paths = [str(x) for x in cached.get(f"audio_paths_{split_name}", [])]
    base_names = [str(x) for x in cached["feature_names"]]
    if not audio_paths:
        return base_X, base_names

    if limit:
        base_X = base_X[: int(limit)]
        audio_paths = audio_paths[: int(limit)]

    rows = audio_paths
    if len(rows) != len(base_X):
        raise ValueError(f"Audio path count does not match {split_name} matrix rows")

    from joblib import Parallel, delayed

    results = Parallel(n_jobs=-1, prefer="processes")(
        delayed(extract_features_from_path)(REPO_ROOT / p if not Path(p).is_absolute() else Path(p), cfg)
        for p in rows
    )
    full_names = [str(x) for x in results[0].names]
    extra_names = full_names[len(base_names) :]
    extra_vectors = np.vstack([np.asarray(r.vector, dtype=np.float32)[len(base_names) :] for r in results])
    augmented = np.hstack([base_X, extra_vectors])
    return augmented.astype(np.float32), base_names + extra_names


def build_augmented_dataset(cached: Dict[str, Any], cfg: Dict[str, Any], use_v4: bool) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    X_train = np.asarray(cached["X_train"], dtype=np.float32)
    X_test = np.asarray(cached["X_test"], dtype=np.float32)
    y_train = np.asarray(cached["y_train"], dtype=np.int64)
    y_test = np.asarray(cached["y_test"], dtype=np.int64)
    feature_names = [str(x) for x in cached["feature_names"]]

    if not use_v4:
        return X_train, y_train, X_test, y_test, feature_names

    X_train_v4, names = append_v4_features("train", cached, cfg)
    X_test_v4, names_test = append_v4_features("test", cached, cfg)
    if names_test != names:
        raise ValueError("Train/test v4 feature names differ")
    return X_train_v4, y_train, X_test_v4, y_test, names


def make_candidate_specs(pos_weight: float) -> List[Dict[str, Any]]:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.feature_selection import SelectFromModel
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA

    specs: List[Dict[str, Any]] = []

    try:
        from imblearn.ensemble import BalancedRandomForestClassifier
    except Exception:
        BalancedRandomForestClassifier = None  # type: ignore[assignment]

    try:
        import xgboost as xgb
    except Exception:
        xgb = None  # type: ignore[assignment]

    selector_estimator = RandomForestClassifier(
        n_estimators=200,
        max_depth=4,
        min_samples_leaf=10,
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    if BalancedRandomForestClassifier is not None:
        selector = SelectFromModel(selector_estimator, max_features=50)
        classifier = BalancedRandomForestClassifier(
            n_estimators=400,
            max_depth=4,
            min_samples_leaf=10,
            sampling_strategy="auto",
            replacement=False,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        specs.append(
            {
                "family": "balanced_rf",
                "build": lambda: Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("selector", selector),
                        ("classifier", classifier),
                    ]
                ),
                "grid": {
                    "selector__max_features": [30, 50],
                    "selector__estimator__max_depth": [3, 5],
                    "classifier__n_estimators": [200, 400],
                    "classifier__max_depth": [3, 5],
                    "classifier__min_samples_leaf": [10, 20],
                },
            }
        )
    else:
        specs.append(
            {
                "family": "balanced_rf",
                "build": lambda: Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("selector", SelectFromModel(selector_estimator, max_features=50)),
                        (
                            "classifier",
                            RandomForestClassifier(
                                n_estimators=400,
                                max_depth=4,
                                min_samples_leaf=10,
                                class_weight="balanced_subsample",
                                random_state=RANDOM_STATE,
                                n_jobs=-1,
                            ),
                        ),
                    ]
                ),
                "grid": {
                    "selector__max_features": [30, 50],
                    "selector__estimator__max_depth": [3, 5],
                    "classifier__n_estimators": [200, 400],
                    "classifier__max_depth": [3, 5],
                    "classifier__min_samples_leaf": [10, 20],
                },
            }
        )

    if xgb is not None:
        specs.append(
            {
                "family": "xgboost",
                "build": lambda: Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("selector", SelectFromModel(selector_estimator, max_features=50)),
                        (
                            "classifier",
                            xgb.XGBClassifier(
                                objective="binary:logistic",
                                eval_metric="logloss",
                                random_state=RANDOM_STATE,
                                n_jobs=-1,
                                scale_pos_weight=pos_weight,
                                verbosity=0,
                            ),
                        ),
                    ]
                ),
                "grid": {
                    "selector__max_features": [30, 50],
                    "classifier__n_estimators": [200, 400],
                    "classifier__max_depth": [3, 4],
                    "classifier__learning_rate": [0.03, 0.05],
                    "classifier__subsample": [0.8, 0.9],
                    "classifier__colsample_bytree": [0.8, 0.9],
                },
            }
        )

    specs.append(
        {
            "family": "logreg_l1",
            "build": lambda: Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    (
                        "classifier",
                        LogisticRegression(
                            penalty="l1",
                            solver="liblinear",
                            class_weight="balanced",
                            max_iter=5000,
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
            "grid": {
                "classifier__C": [0.05, 0.1, 0.25, 0.5, 1.0],
            },
        }
    )

    specs.append(
        {
            "family": "pca_rf",
            "build": lambda: Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    ("pca", PCA(random_state=RANDOM_STATE)),
                    (
                        "classifier",
                        (BalancedRandomForestClassifier(
                            n_estimators=400,
                            max_depth=4,
                            min_samples_leaf=10,
                            random_state=RANDOM_STATE,
                            n_jobs=-1,
                        )
                         if BalancedRandomForestClassifier is not None
                         else RandomForestClassifier(
                             n_estimators=400,
                             max_depth=4,
                             min_samples_leaf=10,
                             class_weight="balanced_subsample",
                             random_state=RANDOM_STATE,
                             n_jobs=-1,
                         )),
                    ),
                ]
            ),
            "grid": {
                "pca__n_components": [20, 30, 40],
                "classifier__n_estimators": [200, 400],
                "classifier__max_depth": [3, 5],
                "classifier__min_samples_leaf": [10, 20],
            },
        }
    )

    return specs


def iter_param_grid(grid: Dict[str, Sequence[Any]]) -> List[Dict[str, Any]]:
    keys = list(grid.keys())
    values = [list(grid[k]) for k in keys]
    combos = []
    for prod in product(*values):
        combos.append({k: v for k, v in zip(keys, prod, strict=False)})
    return combos or [{}]


def wrap_calibrated(estimator: Any):
    from sklearn.calibration import CalibratedClassifierCV

    return CalibratedClassifierCV(estimator=estimator, method="sigmoid", cv=3)


def select_feature_names(estimator: Any, feature_names: List[str]) -> List[str]:
    if hasattr(estimator, "named_steps"):
        steps = estimator.named_steps
        if "selector" in steps and hasattr(steps["selector"], "get_support"):
            mask = steps["selector"].get_support()
            if len(mask) == len(feature_names):
                return [name for name, keep in zip(feature_names, mask, strict=False) if keep]
        if "pca" in steps:
            n = int(getattr(steps["pca"], "n_components_", getattr(steps["pca"], "n_components", 0)) or 0)
            return [f"pca_component_{i}" for i in range(n)]
        classifier = steps.get("classifier")
        if hasattr(classifier, "feature_importances_"):
            imps = np.asarray(classifier.feature_importances_, dtype=np.float64)
            if imps.size == len(feature_names):
                order = np.argsort(imps)[::-1]
                return [feature_names[i] for i in order[: min(50, len(order))]]
        if hasattr(classifier, "coef_"):
            coef = np.asarray(classifier.coef_)
            if coef.ndim == 2:
                coef = coef[0]
            selected = [name for name, value in zip(feature_names, coef.ravel(), strict=False) if abs(float(value)) > 1e-8]
            return selected or list(feature_names)
    return list(feature_names)


def evaluate_candidate(
    family: str,
    base_estimator: Any,
    params: Dict[str, Any],
    X: np.ndarray,
    y: np.ndarray,
    cv,
    groups: np.ndarray | None,
    feature_names: List[str],
) -> Dict[str, Any]:
    from sklearn.metrics import confusion_matrix
    from sklearn.base import clone

    estimator = clone(base_estimator)
    if params:
        estimator = estimator.set_params(**params)

    oof_scores = np.full(len(y), np.nan, dtype=np.float64)
    fold_rows: List[Dict[str, float]] = []
    failures: List[str] = []

    if groups is not None and "Group" in type(cv).__name__:
        split_iter = cv.split(np.zeros(len(y)), y, groups=groups)
    else:
        split_iter = cv.split(np.zeros(len(y)), y)

    for fold_i, split in enumerate(split_iter, start=1):
        train_idx, valid_idx = split
        try:
            model_fold = wrap_calibrated(clone(estimator))
            model_fold.fit(X[train_idx], y[train_idx])
            scores = _positive_scores(model_fold, X[valid_idx])
            oof_scores[valid_idx] = scores
            rank = ranking_metrics(y[valid_idx], scores)
            thresh = threshold_metrics(y[valid_idx], scores, 0.5)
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
    if not np.any(valid):
        raise RuntimeError("; ".join(failures) or "No valid OOF predictions")

    oof_rank = ranking_metrics(y[valid], oof_scores[valid])
    sweep, best_thr = sweep_thresholds(y[valid], oof_scores[valid])

    full_model = wrap_calibrated(estimator)
    full_model.fit(X, y)
    selected = select_feature_names(estimator, feature_names)

    def fold_summary(key: str) -> Tuple[float, float]:
        vals = np.asarray([safe_float(r.get(key)) for r in fold_rows], dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            return float("nan"), float("nan")
        return float(np.mean(vals)), float(np.std(vals))

    result: Dict[str, Any] = {
        "family": family,
        "params": params,
        "cv_roc_auc_mean": fold_summary("roc_auc")[0],
        "cv_roc_auc_std": fold_summary("roc_auc")[1],
        "cv_pr_auc_mean": fold_summary("pr_auc")[0],
        "cv_pr_auc_std": fold_summary("pr_auc")[1],
        "cv_f1_mean": fold_summary("f1")[0],
        "cv_f1_std": fold_summary("f1")[1],
        "cv_precision_mean": fold_summary("precision")[0],
        "cv_precision_std": fold_summary("precision")[1],
        "cv_recall_mean": fold_summary("recall")[0],
        "cv_recall_std": fold_summary("recall")[1],
        "oof_roc_auc": oof_rank["roc_auc"],
        "oof_pr_auc": oof_rank["pr_auc"],
        "oof_best_threshold": best_thr["threshold"],
        "oof_best_f1": best_thr["f1"],
        "oof_best_f2": best_thr["f2"],
        "oof_best_precision": best_thr["precision"],
        "oof_best_recall": best_thr["recall"],
        "oof_confusion_matrix": threshold_metrics(y[valid], oof_scores[valid], best_thr["threshold"])["confusion_matrix"],
        "oof_scores": oof_scores,
        "best_threshold": best_thr["threshold"],
        "best_threshold_metrics": best_thr,
        "full_model": full_model,
        "selected_feature_count": len(selected),
        "selected_feature_names": selected,
        "failed_folds": failures,
        "threshold_sweep": sweep,
    }
    return result


def holdout_metrics(model: Any, X_test: np.ndarray, y_test: np.ndarray, threshold: float) -> Dict[str, Any]:
    from sklearn.metrics import classification_report

    scores = _positive_scores(model, X_test)
    rank = ranking_metrics(y_test, scores)
    thresh = threshold_metrics(y_test, scores, threshold)
    return {
        "roc_auc": rank["roc_auc"],
        "pr_auc": rank["pr_auc"],
        "f1": thresh["f1"],
        "precision": thresh["precision"],
        "recall": thresh["recall"],
        "threshold": float(threshold),
        "confusion_matrix": thresh["confusion_matrix"],
        "classification_report": classification_report(y_test, (scores >= threshold).astype(int), digits=4, zero_division=0),
        "scores": scores,
    }


def select_best_result(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    def key(result: Dict[str, Any]) -> Tuple[float, float, float]:
        return (
            safe_float(result.get("cv_pr_auc_mean"), -1.0),
            safe_float(result.get("cv_roc_auc_mean"), -1.0),
            safe_float(result.get("cv_f1_mean"), -1.0),
        )

    return sorted(results, key=key, reverse=True)[0]


def build_model_comparison_table(results: List[Dict[str, Any]]) -> str:
    header = "| family | CV PR-AUC | CV ROC-AUC | CV F1 | threshold | selected features |"
    sep = "|---|---:|---:|---:|---:|---:|"
    rows = [header, sep]
    for r in results:
        rows.append(
            "| {family} | {pr:.4f} | {roc:.4f} | {f1:.4f} | {thr:.2f} | {n} |".format(
                family=r["family"],
                pr=safe_float(r.get("cv_pr_auc_mean")),
                roc=safe_float(r.get("cv_roc_auc_mean")),
                f1=safe_float(r.get("cv_f1_mean")),
                thr=safe_float(r.get("best_threshold")),
                n=int(r.get("selected_feature_count", 0)),
            )
        )
    return "\n".join(rows) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Train QFind v4 classical rescue models")
    parser.add_argument("--config", type=str, default=str(REPO_ROOT / "configs" / "experiment_config.yaml"))
    parser.add_argument("--audit-report", type=str, default=str(REPO_ROOT / "reports" / "data_audit.json"))
    parser.add_argument("--use-v4-features", action="store_true", default=True)
    parser.add_argument("--no-v4-features", action="store_false", dest="use_v4_features")
    parser.add_argument("--min-pr-improvement", type=float, default=0.05)
    parser.add_argument("--min-f1-improvement", type=float, default=0.05)
    args = parser.parse_args()

    config_path = Path(args.config)
    cfg = load_yaml(config_path)
    paths = cfg.get("paths", {}) if isinstance(cfg, dict) else {}
    features_path = Path(paths.get("features_dir", "data/features")).expanduser() / "features.joblib"
    results_dir = Path(paths.get("results_dir", "results")).expanduser()
    reports_dir = REPO_ROOT / "reports"
    model_dir = Path(paths.get("deploy_dir", "model")).expanduser()
    model_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    audit = load_audit_gate(reports_dir)
    if not audit.get("audit_pass", False):
        write_text(reports_dir / "diagnosis.md", (reports_dir / "diagnosis.md").read_text(encoding="utf-8") if (reports_dir / "diagnosis.md").exists() else "Audit failed. Run python audit_data.py first.\n")
        print("ERROR: audit gate failed. Training is blocked until the data issues are fixed.", file=sys.stderr)
        return 2

    cached = load_cached_features(features_path)
    X_train, y_train, X_test, y_test, feature_names = build_augmented_dataset(cached, cfg, args.use_v4_features)
    groups_train = np.asarray(cached.get("groups_train", []), dtype=str)

    pos = float(np.sum(y_train == 1))
    neg = float(np.sum(y_train == 0))
    pos_weight = (neg / pos) if pos > 0 else 1.0
    cv, cv_name = make_cv(y_train, groups_train, folds=int(cfg.get("training", {}).get("cv_folds", 5)))

    current_summary_path = results_dir / "v3_eval_summary.json"
    current_summary = {}
    if current_summary_path.exists():
        with current_summary_path.open("r", encoding="utf-8") as f:
            current_summary = json.load(f) or {}
    current_pr_auc = safe_float(current_summary.get("pr_auc"), -1.0)
    current_f1 = safe_float(current_summary.get("f1"), -1.0)
    current_roc_auc = safe_float(current_summary.get("roc_auc"), -1.0)

    specs = make_candidate_specs(pos_weight)
    results: List[Dict[str, Any]] = []
    for spec in specs:
        base = spec["build"]()
        for params in iter_param_grid(spec["grid"]):
            print(f"Evaluating {spec['family']} | {params}")
            result = evaluate_candidate(spec["family"], base, params, X_train, y_train, cv, groups_train if len(groups_train) == len(y_train) else None, feature_names)
            results.append(result)
            print(
                f"  CV PR-AUC={result['cv_pr_auc_mean']:.4f} ROC-AUC={result['cv_roc_auc_mean']:.4f} F1={result['cv_f1_mean']:.4f}"
            )

    if not results:
        print("ERROR: no candidate trained successfully", file=sys.stderr)
        return 2

    best = select_best_result(results)
    best_model = best["full_model"]
    holdout = holdout_metrics(best_model, X_test, y_test, best["best_threshold"])

    improvement_pr = holdout["pr_auc"] - current_pr_auc
    improvement_f1 = holdout["f1"] - current_f1
    should_export = improvement_pr >= args.min_pr_improvement and improvement_f1 >= args.min_f1_improvement

    comparison_md = build_model_comparison_table(results)
    write_text(reports_dir / "model_comparison.md", "# QFind v4 Model Comparison\n\n" + comparison_md)

    summary = {
        "best_pipeline": best["family"],
        "cv_name": cv_name,
        "feature_count": int(len(feature_names)),
        "selected_feature_count": int(best["selected_feature_count"]),
        "selected_feature_names": best["selected_feature_names"],
        "best_cv": {
            "roc_auc_mean": best["cv_roc_auc_mean"],
            "roc_auc_std": best["cv_roc_auc_std"],
            "pr_auc_mean": best["cv_pr_auc_mean"],
            "pr_auc_std": best["cv_pr_auc_std"],
            "f1_mean": best["cv_f1_mean"],
            "f1_std": best["cv_f1_std"],
            "precision_mean": best["cv_precision_mean"],
            "precision_std": best["cv_precision_std"],
            "recall_mean": best["cv_recall_mean"],
            "recall_std": best["cv_recall_std"],
        },
        "threshold_sweep_best": best["best_threshold_metrics"],
        "old_holdout": {
            "pr_auc": current_pr_auc,
            "f1": current_f1,
            "roc_auc": current_roc_auc,
        },
        "new_holdout": {
            "pr_auc": holdout["pr_auc"],
            "roc_auc": holdout["roc_auc"],
            "f1": holdout["f1"],
            "precision": holdout["precision"],
            "recall": holdout["recall"],
            "threshold": holdout["threshold"],
            "confusion_matrix": holdout["confusion_matrix"],
        },
        "improvement": {
            "pr_auc": improvement_pr,
            "f1": improvement_f1,
        },
        "artifact_overwritten": bool(should_export),
        "feature_names": feature_names,
        "schema_hash": cached.get("schema_hash"),
        "config": cfg,
        "outputs": {
            "model_path": str(model_dir / "qfind_v4_model.pkl"),
            "summary_path": str(results_dir / "v4_eval_summary.json"),
            "comparison_path": str(reports_dir / "model_comparison.md"),
        },
    }

    write_json(results_dir / "v4_eval_summary.json", summary)

    if should_export:
        artifact = {
            "pipeline": best_model,
            "feature_names": feature_names,
            "feature_columns": feature_names,
            "classes": [0, 1],
            "optimal_threshold": float(best["best_threshold"]),
            "threshold": float(best["best_threshold"]),
            "schema_hash": cached.get("schema_hash"),
            "config": cfg,
            "best_run": {
                "model": best["family"],
                "params": best["params"],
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
                "selected_feature_count": best["selected_feature_count"],
                "selected_feature_names": best["selected_feature_names"],
            },
            "v4": {
                "appended_feature_names": APPENDED_FEATURE_NAMES,
                "current_holdout_pr_auc": current_pr_auc,
                "current_holdout_f1": current_f1,
                "current_holdout_roc_auc": current_roc_auc,
                "new_holdout_pr_auc": holdout["pr_auc"],
                "new_holdout_f1": holdout["f1"],
                "new_holdout_roc_auc": holdout["roc_auc"],
            },
        }
        joblib.dump(artifact, model_dir / "qfind_v4_model.pkl", compress=3)

    print(f"Best family: {best['family']}")
    print(f"CV PR-AUC: {best['cv_pr_auc_mean']:.4f} +/- {best['cv_pr_auc_std']:.4f}")
    print(f"Holdout PR-AUC: {holdout['pr_auc']:.4f}")
    print(f"Holdout F1: {holdout['f1']:.4f}")
    print(f"Exported: {should_export}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
