#!/usr/bin/env python3
"""Probe frozen pretrained audio embeddings for question signal.

Run from repo root:
  python src/probe_embeddings.py

This script does not train a deployable model and does not create artifacts. It
only extracts frozen vectors when a backend is already available, then runs a
single simple logistic-regression CV probe.
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import sys
from typing import Any, Callable, Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.diagnostic_common import (
    DATA_FEATURES,
    REPORTS_DIR,
    clean_json,
    ensure_dir,
    load_audio,
    load_config,
    load_feature_bundle,
    prepare_runtime,
    resolve_audio_path,
    summarize_correlations,
    write_json,
)


RANDOM_STATE = 42


def combine_train_split(bundle: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    X = np.asarray(bundle["X_train"], dtype=np.float64)
    y = np.asarray(bundle["y_train"], dtype=np.int64)
    ids = [str(x) for x in bundle.get("utt_ids_train", [])]
    audio_paths = [str(x) for x in bundle.get("audio_paths_train", [])]
    if len(ids) != len(y) or len(audio_paths) != len(y):
        raise ValueError("Cached train IDs/audio paths do not match y_train")
    return X, y, ids, audio_paths


def stratified_subset(y: np.ndarray, max_samples: int) -> np.ndarray:
    y = np.asarray(y, dtype=np.int64)
    if max_samples <= 0 or max_samples >= len(y):
        return np.arange(len(y))
    from sklearn.model_selection import StratifiedShuffleSplit

    splitter = StratifiedShuffleSplit(n_splits=1, train_size=int(max_samples), random_state=RANDOM_STATE)
    idx, _ = next(splitter.split(np.zeros(len(y)), y))
    return np.sort(idx)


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
                        penalty=None,
                        class_weight="balanced",
                        max_iter=1000,
                        solver="lbfgs",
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


def deps_available(*module_names: str) -> tuple[bool, str]:
    missing = [name for name in module_names if importlib.util.find_spec(name) is None]
    if missing:
        return False, "missing dependencies: " + ", ".join(missing)
    return True, ""


def extract_wav2vec2(audio_paths: list[str], ids: list[str], cfg: dict[str, Any]) -> np.ndarray:
    ok, reason = deps_available("torch", "transformers")
    if not ok:
        raise RuntimeError(reason)

    import torch
    from transformers import AutoModel, AutoProcessor

    processor = AutoProcessor.from_pretrained("facebook/wav2vec2-base", local_files_only=True)
    model = AutoModel.from_pretrained("facebook/wav2vec2-base", local_files_only=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    vectors: list[np.ndarray] = []
    with torch.no_grad():
        for utt_id, raw_path in zip(ids, audio_paths, strict=False):
            audio_path = resolve_audio_path(raw_path, utt_id=utt_id)
            y, sr = load_audio(audio_path, cfg)
            inputs = processor(y, sampling_rate=sr, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}
            outputs = model(**inputs)
            hidden = outputs.last_hidden_state.detach().cpu().numpy()[0]
            vectors.append(hidden.mean(axis=0).astype(np.float32))
    return np.vstack(vectors)


def extract_openl3(audio_paths: list[str], ids: list[str], cfg: dict[str, Any]) -> np.ndarray:
    ok, reason = deps_available("openl3")
    if not ok:
        raise RuntimeError(reason)
    import openl3

    vectors: list[np.ndarray] = []
    for utt_id, raw_path in zip(ids, audio_paths, strict=False):
        audio_path = resolve_audio_path(raw_path, utt_id=utt_id)
        y, sr = load_audio(audio_path, cfg)
        emb, _ = openl3.get_audio_embedding(
            y,
            sr,
            input_repr="mel256",
            content_type="env",
            embedding_size=512,
            verbose=False,
        )
        vectors.append(np.asarray(emb, dtype=np.float32).mean(axis=0))
    return np.vstack(vectors)


def extract_ecapa(audio_paths: list[str], ids: list[str], cfg: dict[str, Any]) -> np.ndarray:
    ok, reason = deps_available("torch", "speechbrain")
    if not ok:
        raise RuntimeError(reason)
    import torch
    from speechbrain.inference.speaker import EncoderClassifier

    savedir = DATA_FEATURES / "speechbrain_ecapa_cache"
    classifier = EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir=str(savedir),
        run_opts={"device": "cuda" if torch.cuda.is_available() else "cpu"},
    )
    vectors: list[np.ndarray] = []
    for utt_id, raw_path in zip(ids, audio_paths, strict=False):
        audio_path = resolve_audio_path(raw_path, utt_id=utt_id)
        y, sr = load_audio(audio_path, cfg)
        wav = torch.tensor(y, dtype=torch.float32).unsqueeze(0)
        emb = classifier.encode_batch(wav).detach().cpu().numpy().reshape(-1)
        vectors.append(emb.astype(np.float32))
    return np.vstack(vectors)


def evaluate_feature_set(name: str, X: np.ndarray, y: np.ndarray, status: str = "ok", note: str = "") -> dict[str, Any]:
    payload: dict[str, Any] = {
        "name": name,
        "status": status,
        "note": note,
        "samples": int(len(y)),
        "positives": int(np.sum(y == 1)),
    }
    if status != "ok":
        return payload
    payload.update(
        {
            "feature_count": int(X.shape[1]),
            "corr": summarize_correlations(X, y),
            "metrics": cv_logreg_probe(X, y),
        }
    )
    return payload


def save_embeddings(name: str, embeddings: np.ndarray, ids: list[str]) -> tuple[Path, Path]:
    safe_name = name.replace("/", "_").replace("-", "_").replace(" ", "_").lower()
    emb_path = DATA_FEATURES / f"embeddings_{safe_name}.npy"
    ids_path = DATA_FEATURES / f"embeddings_{safe_name}_ids.json"
    ensure_dir(DATA_FEATURES)
    np.save(emb_path, embeddings.astype(np.float32))
    write_json(ids_path, ids)
    return emb_path, ids_path


def write_report(path: Path, rows: list[dict[str, Any]], subset_note: str) -> None:
    table = [
        "| Feature Set | Status | Samples | Max abs r | Dims abs r > 0.08 | Dims abs r > 0.15 | CV PR-AUC | CV ROC-AUC | CV F1 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        if row["status"] != "ok":
            table.append(f"| {row['name']} | {row['status']} | {row.get('samples', 0)} | n/a | n/a | n/a | n/a | n/a | n/a |")
            continue
        corr = row["corr"]
        metrics = row["metrics"]
        table.append(
            "| {name} | ok | {samples} | {max_r:.4f} | {gt08} | {gt15} | {pr:.4f} | {roc:.4f} | {f1:.4f} |".format(
                name=row["name"],
                samples=row["samples"],
                max_r=float(corr["max_abs_r"]),
                gt08=int(corr["dims_abs_r_gt_0_08"]),
                gt15=int(corr["dims_abs_r_gt_0_15"]),
                pr=float(metrics["cv_pr_auc"]),
                roc=float(metrics["cv_roc_auc"]),
                f1=float(metrics["cv_f1"]),
            )
        )

    lines = [
        "# QFind Embedding Probe",
        "",
        subset_note,
        "",
        "\n".join(table),
        "",
        "## Backend Notes",
    ]
    for row in rows:
        if row.get("note"):
            lines.append(f"- `{row['name']}`: {row['note']}")
    if not any(row["status"] == "ok" and row["name"] != "Classical 578" for row in rows):
        lines.append("- No pretrained embedding backend was available in this environment, so no embedding signal could be measured.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Probe frozen pretrained audio embeddings")
    parser.add_argument("--max-samples", type=int, default=500, help="Stratified train subset size; <=0 means all train samples")
    args = parser.parse_args()

    prepare_runtime(RANDOM_STATE)
    cfg = load_config()
    reports_dir = ensure_dir(REPORTS_DIR)
    bundle = load_feature_bundle()
    X_classical, y_all, ids_all, audio_paths_all = combine_train_split(bundle)
    idx = stratified_subset(y_all, int(args.max_samples))
    X_classical = X_classical[idx]
    y = y_all[idx]
    ids = [ids_all[i] for i in idx]
    audio_paths = [audio_paths_all[i] for i in idx]

    rows: list[dict[str, Any]] = [
        evaluate_feature_set("Classical 578", X_classical, y),
    ]

    backends: list[tuple[str, Callable[[list[str], list[str], dict[str, Any]], np.ndarray]]] = [
        ("wav2vec2-base", extract_wav2vec2),
        ("openl3", extract_openl3),
        ("ECAPA-TDNN", extract_ecapa),
    ]

    for name, extractor in backends:
        try:
            embeddings = extractor(audio_paths, ids, cfg)
            emb_path, ids_path = save_embeddings(name, embeddings, ids)
            row = evaluate_feature_set(name, embeddings, y)
            row["note"] = f"embeddings saved to {emb_path}; ids saved to {ids_path}"
        except Exception as e:
            row = evaluate_feature_set(name, np.zeros((len(y), 1), dtype=np.float32), y, status="unavailable", note=str(e))
        rows.append(row)

    payload = {
        "subset": {
            "source": "data/features/features.joblib:X_train",
            "samples": int(len(y)),
            "positives": int(np.sum(y == 1)),
            "max_samples": int(args.max_samples),
        },
        "rows": rows,
        "embedding_signal": any(
            row.get("status") == "ok"
            and row.get("name") != "Classical 578"
            and row.get("metrics", {}).get("cv_pr_auc", 0.0) > 0.20
            for row in rows
        ),
    }
    write_json(reports_dir / "embedding_probe_comparison.json", clean_json(payload))
    write_report(
        reports_dir / "embedding_probe_comparison.md",
        rows,
        f"Evaluation subset: stratified cached v3 train subset ({len(y)} samples, {int(np.sum(y == 1))} positives).",
    )
    print(f"Wrote {reports_dir / 'embedding_probe_comparison.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
