#!/usr/bin/env python3
"""Probe whether transcript-level question markers carry signal.

Run from repo root:
  python src/probe_text.py
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Dict, List

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.diagnostic_common import (
    REPORTS_DIR,
    clean_json,
    ensure_dir,
    load_feature_bundle,
    load_metadata,
    prepare_runtime,
    summarize_correlations,
    write_json,
)


RANDOM_STATE = 42
QUESTION_WORDS = [
    "के",
    "किन",
    "कहाँ",
    "कति",
    "कसरी",
    "कुन",
    "कहिले",
    "कसले",
    "कसलाई",
    "कसको",
    "कस्तो",
    "कस्ता",
]
PARTICLES = ["के", "हो", "नि"]
QUESTION_MARKS = ["?", "？", "؟"]


def combine_cached_features(bundle: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    X = np.vstack([np.asarray(bundle["X_train"], dtype=np.float64), np.asarray(bundle["X_test"], dtype=np.float64)])
    y = np.concatenate([np.asarray(bundle["y_train"], dtype=np.int64), np.asarray(bundle["y_test"], dtype=np.int64)])
    ids = [str(x) for x in bundle.get("utt_ids_train", [])] + [str(x) for x in bundle.get("utt_ids_test", [])]
    split = ["train"] * len(bundle.get("utt_ids_train", [])) + ["test"] * len(bundle.get("utt_ids_test", []))
    if len(ids) != len(y):
        raise ValueError("Cached feature IDs do not match feature rows")
    return X, y, ids, split


def text_features(transcripts: pd.Series) -> tuple[np.ndarray, list[str]]:
    rows: list[dict[str, float]] = []
    for text in transcripts.fillna("").astype(str):
        tokens = text.split()
        token_set = set(tokens)
        qmark_count = sum(text.count(mark) for mark in QUESTION_MARKS)
        question_word_token_count = sum(1 for token in tokens if token in QUESTION_WORDS)
        question_word_substring_count = sum(text.count(word) for word in QUESTION_WORDS)
        row: dict[str, float] = {
            "char_len": float(len(text)),
            "token_count": float(len(tokens)),
            "question_mark_count": float(qmark_count),
            "has_question_mark": float(qmark_count > 0),
            "ends_with_question_mark": float(any(text.rstrip().endswith(mark) for mark in QUESTION_MARKS)),
            "question_word_token_count": float(question_word_token_count),
            "question_word_substring_count": float(question_word_substring_count),
            "has_question_word_token": float(question_word_token_count > 0),
            "has_question_word_substring": float(question_word_substring_count > 0),
        }
        for particle in PARTICLES:
            row[f"token_{particle}_count"] = float(sum(1 for token in tokens if token == particle))
            row[f"contains_{particle}"] = float(particle in text)
            row[f"has_token_{particle}"] = float(particle in token_set)
        rows.append(row)
    df = pd.DataFrame(rows)
    return df.to_numpy(dtype=np.float64), df.columns.tolist()


def cv_logreg_probe(X: np.ndarray, y: np.ndarray) -> dict[str, float]:
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scores = np.full((len(y),), np.nan, dtype=np.float64)
    for train_idx, valid_idx in cv.split(X, y):
        model = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=1000,
                        solver="liblinear",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        )
        model.fit(X[train_idx], y[train_idx])
        scores[valid_idx] = model.predict_proba(X[valid_idx])[:, 1]

    valid = np.isfinite(scores)
    pred = (scores[valid] >= 0.5).astype(int)
    return {
        "cv_pr_auc": float(average_precision_score(y[valid], scores[valid])),
        "cv_roc_auc": float(roc_auc_score(y[valid], scores[valid])),
        "cv_f1": float(f1_score(y[valid], pred, zero_division=0)),
        "cv_precision": float(precision_score(y[valid], pred, zero_division=0)),
        "cv_recall": float(recall_score(y[valid], pred, zero_division=0)),
    }


def fit_coefficients(X: np.ndarray, y: np.ndarray, names: list[str]) -> list[dict[str, float | str]]:
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    model = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    solver="liblinear",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    model.fit(X, y)
    coef = model.named_steps["model"].coef_[0]
    order = np.argsort(np.abs(coef))[::-1]
    return [{"feature": names[i], "coefficient": float(coef[i])} for i in order[:10]]


def write_report(path, payload: dict[str, Any]) -> None:
    rows = [
        "| Feature Set | Samples | Positives | Max abs r | Dims abs r > 0.08 | CV PR-AUC | CV ROC-AUC | CV F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in payload["comparisons"]:
        rows.append(
            "| {name} | {n} | {pos} | {max_r:.4f} | {dims} | {pr:.4f} | {roc:.4f} | {f1:.4f} |".format(
                name=item["name"],
                n=item["samples"],
                pos=item["positives"],
                max_r=float(item["corr"]["max_abs_r"]),
                dims=int(item["corr"]["dims_abs_r_gt_0_08"]),
                pr=float(item["metrics"]["cv_pr_auc"]),
                roc=float(item["metrics"]["cv_roc_auc"]),
                f1=float(item["metrics"]["cv_f1"]),
            )
        )

    lines = [
        "# QFind Text Probe",
        "",
        f"Transcript source: `{payload['transcript_source']}`",
        f"Evaluation set: current cached v3 split intersection ({payload['samples']} samples).",
        "",
        "\n".join(rows),
        "",
        "## Top Text Coefficients",
    ]
    for item in payload["top_text_coefficients"]:
        lines.append(f"- `{item['feature']}`: {item['coefficient']:.4f}")
    lines.append("")
    if payload["text_signal"]:
        lines.append("## Interpretation")
        lines.append("Text features exceed the PR-AUC pivot threshold, so question detection is more lexical than acoustic in this dataset.")
    else:
        lines.append("## Interpretation")
        lines.append("The simple lexical markers did not clear the PR-AUC pivot threshold on the cached split.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    prepare_runtime(RANDOM_STATE)
    reports_dir = ensure_dir(REPORTS_DIR)
    metadata = load_metadata()

    if "transcript" not in metadata.columns:
        note = {
            "status": "skipped",
            "reason": "No transcript column or transcript file found.",
        }
        write_json(reports_dir / "text_probe.json", note)
        (reports_dir / "text_probe.md").write_text(
            "# QFind Text Probe\n\nSkipped: no transcripts found in metadata or data/raw/transcripts.\n",
            encoding="utf-8",
        )
        print("Skipped text probe: no transcripts found.")
        return 0

    bundle = load_feature_bundle()
    X_acoustic, y, utt_ids, split = combine_cached_features(bundle)
    meta_by_id = metadata.set_index(metadata["utt_id"].astype(str), drop=False)
    aligned = meta_by_id.loc[utt_ids].reset_index(drop=True)
    X_text, text_names = text_features(aligned["transcript"])

    text_metrics = cv_logreg_probe(X_text, y)
    acoustic_metrics = cv_logreg_probe(X_acoustic, y)
    text_corr = summarize_correlations(X_text, y)
    acoustic_corr = summarize_correlations(X_acoustic, y)
    top_coefficients = fit_coefficients(X_text, y, text_names)

    payload = {
        "status": "ok",
        "transcript_source": "data/raw/metadata.csv:transcript",
        "samples": int(len(y)),
        "positives": int(np.sum(y == 1)),
        "comparisons": [
            {
                "name": "Text markers",
                "samples": int(len(y)),
                "positives": int(np.sum(y == 1)),
                "feature_count": int(X_text.shape[1]),
                "corr": text_corr,
                "metrics": text_metrics,
            },
            {
                "name": "Classical 578",
                "samples": int(len(y)),
                "positives": int(np.sum(y == 1)),
                "feature_count": int(X_acoustic.shape[1]),
                "corr": acoustic_corr,
                "metrics": acoustic_metrics,
            },
        ],
        "top_text_coefficients": top_coefficients,
        "text_signal": bool(text_metrics["cv_pr_auc"] > 0.50),
    }
    write_json(reports_dir / "text_probe.json", clean_json(payload))
    write_report(reports_dir / "text_probe.md", payload)
    print(f"Wrote {reports_dir / 'text_probe.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
