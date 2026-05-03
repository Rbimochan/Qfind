#!/usr/bin/env python3
"""Audit QFind label quality and write the final diagnostic decision.

Run from repo root:
  python src/audit_labels.py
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
    load_json,
    load_metadata,
    prepare_runtime,
    resolve_audio_path,
    sample_by_label,
    write_json,
)


RANDOM_STATE = 42
N_LISTEN_PER_CLASS = 20
N_BOOTSTRAPS = 100


def _reason_for_label(row: pd.Series) -> str:
    label_rule = str(row.get("label_rule", "") or "unknown")
    transcript = str(row.get("transcript", "") or "")
    markers = []
    for marker in ("?", "？", "؟", "के", "किन", "कहाँ", "कति", "कसरी", "कुन", "कहिले"):
        if marker in transcript:
            markers.append(marker)
    marker_text = ",".join(markers[:5]) if markers else "none"
    return f"label_rule={label_rule}; transcript_markers={marker_text}"


def write_listen_check(metadata: pd.DataFrame, reports_dir: Path) -> Path:
    positives = sample_by_label(metadata, 1, N_LISTEN_PER_CLASS, RANDOM_STATE)
    negatives = sample_by_label(metadata, 0, N_LISTEN_PER_CLASS, RANDOM_STATE + 1)
    sample = pd.concat([positives, negatives], ignore_index=True)
    rows = []
    for _, row in sample.iterrows():
        utt_id = str(row["utt_id"])
        resolved = resolve_audio_path(str(row["audio_path"]), utt_id=utt_id)
        rows.append(
            {
                "file_id": utt_id,
                "is_question": int(row["label"]),
                "reason_for_label": _reason_for_label(row),
                "audio_path": str(row["audio_path"]),
                "resolved_audio_path": str(resolved),
                "speaker_id": str(row.get("speaker_id", "")),
                "transcript": str(row.get("transcript", "")),
                "label_rule": str(row.get("label_rule", "")),
            }
        )
    out_path = reports_dir / "listen_check_samples.csv"
    pd.DataFrame(rows).to_csv(out_path, index=False)
    return out_path


def annotator_agreement(metadata: pd.DataFrame) -> dict[str, Any]:
    lower = {col: col.lower() for col in metadata.columns}
    annotator_label_cols = [
        col
        for col, low in lower.items()
        if ("annotator" in low or "rater" in low or "labeler" in low) and "label" in low
    ]
    if len(annotator_label_cols) < 2:
        return {
            "status": "skipped",
            "reason": "No multiple annotator label columns found.",
            "columns": annotator_label_cols,
        }
    from sklearn.metrics import cohen_kappa_score

    rows = []
    for i, col_a in enumerate(annotator_label_cols):
        for col_b in annotator_label_cols[i + 1 :]:
            mask = metadata[col_a].notna() & metadata[col_b].notna()
            if int(mask.sum()) == 0:
                continue
            rows.append(
                {
                    "annotator_a": col_a,
                    "annotator_b": col_b,
                    "n": int(mask.sum()),
                    "cohens_kappa": float(cohen_kappa_score(metadata.loc[mask, col_a], metadata.loc[mask, col_b])),
                }
            )
    return {
        "status": "ok" if rows else "skipped",
        "columns": annotator_label_cols,
        "pairwise": rows,
    }


def confidence_audit(metadata: pd.DataFrame, reports_dir: Path) -> dict[str, Any]:
    confidence_cols = [
        col
        for col in metadata.columns
        if "confidence" in col.lower() or col.lower() in {"score", "label_score", "probability"}
    ]
    if not confidence_cols:
        return {"status": "skipped", "reason": "No confidence score columns found.", "columns": []}

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    col = confidence_cols[0]
    values = pd.to_numeric(metadata[col], errors="coerce")
    plot_df = pd.DataFrame({"confidence": values, "label": metadata["label"].astype(int)})
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(data=plot_df, x="confidence", hue="label", bins=30, common_norm=False, stat="density", ax=ax)
    ax.set_title(f"Label confidence distribution: {col}")
    out_path = reports_dir / "label_confidence_distribution.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return {
        "status": "ok",
        "columns": confidence_cols,
        "primary_column": col,
        "plot": str(out_path),
    }


def combined_feature_matrix(bundle: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    X = np.vstack([np.asarray(bundle["X_train"], dtype=np.float64), np.asarray(bundle["X_test"], dtype=np.float64)])
    y = np.concatenate([np.asarray(bundle["y_train"], dtype=np.int64), np.asarray(bundle["y_test"], dtype=np.int64)])
    ids = [str(x) for x in bundle.get("utt_ids_train", [])] + [str(x) for x in bundle.get("utt_ids_test", [])]
    if len(ids) != len(y):
        raise ValueError("Cached feature IDs do not match labels")
    X = np.asarray(X, dtype=np.float64)
    if not np.all(np.isfinite(X)):
        med = np.nanmedian(np.where(np.isfinite(X), X, np.nan), axis=0)
        inds = np.where(~np.isfinite(X))
        X[inds] = med[inds[1]]
    return X, y, ids


def bootstrap_centroid_variance(X: np.ndarray, n_bootstraps: int, seed: int) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    n = int(len(X))
    means = []
    for _ in range(int(n_bootstraps)):
        idx = rng.integers(0, n, size=n)
        means.append(np.mean(X[idx], axis=0))
    means = np.vstack(means)
    per_feature_var = np.var(means, axis=0)
    l2_norms = np.linalg.norm(means, axis=1)
    return {
        "sample_count": n,
        "bootstrap_replicates": int(n_bootstraps),
        "centroid_var_mean": float(np.mean(per_feature_var)),
        "centroid_var_median": float(np.median(per_feature_var)),
        "centroid_l2_var": float(np.var(l2_norms)),
        "scaled_centroid_var_mean": float(np.mean(per_feature_var) * n),
    }


def label_stability(bundle: dict[str, Any]) -> dict[str, Any]:
    X, y, ids = combined_feature_matrix(bundle)
    pos_X = X[y == 1]
    neg_X = X[y == 0]
    if len(pos_X) < 2 or len(neg_X) < 2:
        return {"status": "skipped", "reason": "Too few samples in at least one class."}
    pos = bootstrap_centroid_variance(pos_X, N_BOOTSTRAPS, RANDOM_STATE)
    neg = bootstrap_centroid_variance(neg_X, N_BOOTSTRAPS, RANDOM_STATE + 1)
    label_noise_risk = bool(pos["scaled_centroid_var_mean"] > neg["scaled_centroid_var_mean"] * 1.10)
    return {
        "status": "ok",
        "feature_source": "data/features/features.joblib current cached train+test split",
        "feature_coverage": {
            "samples": int(len(y)),
            "positives": int(np.sum(y == 1)),
            "negatives": int(np.sum(y == 0)),
        },
        "positive": pos,
        "negative": neg,
        "label_noise_risk": label_noise_risk,
        "interpretation": (
            "Positive centroid dispersion is higher after scaling by sample count; labels may be heterogeneous."
            if label_noise_risk
            else "Positive centroid dispersion is not higher after scaling by sample count."
        ),
    }


def prosody_signal(reports_dir: Path) -> dict[str, Any]:
    stats_path = reports_dir / "prosody_stats_test.csv"
    if not stats_path.exists():
        return {"available": False, "signal": False, "reason": "prosody stats not found"}
    stats = pd.read_csv(stats_path)
    valid = stats[np.isfinite(stats["p_value"]) & np.isfinite(stats["rank_biserial_r"])]
    moderate = valid[(valid["p_value"] < 0.05) & (valid["rank_biserial_r"].abs() >= 0.30)]
    strong = valid[(valid["p_value"] < 0.05) & (valid["rank_biserial_r"].abs() >= 0.50)]
    return {
        "available": True,
        "signal": bool(len(strong) >= 1 or len(moderate) >= 2),
        "moderate_count": int(len(moderate)),
        "strong_count": int(len(strong)),
        "top_stat": valid.sort_values("p_value").head(1).to_dict(orient="records"),
    }


def write_decision(reports_dir: Path, label_payload: dict[str, Any]) -> Path:
    embedding_payload = load_json(reports_dir / "embedding_probe_comparison.json", default={}) or {}
    text_payload = load_json(reports_dir / "text_probe.json", default={}) or {}
    prosody_payload = prosody_signal(reports_dir)

    embedding_signal = bool(embedding_payload.get("embedding_signal", False))
    text_signal = bool(text_payload.get("text_signal", False))
    label_noise = bool(label_payload.get("stability", {}).get("label_noise_risk", False))
    prosody_has_signal = bool(prosody_payload.get("signal", False))

    text_pr_auc = None
    if text_payload.get("comparisons"):
        for row in text_payload["comparisons"]:
            if row.get("name") == "Text markers":
                text_pr_auc = row.get("metrics", {}).get("cv_pr_auc")

    if text_signal:
        outcome = "Questions are lexical, not reliably acoustic."
        next_step = "Pivot to a text/ASR baseline or reframe QFind as lexical question detection."
    elif embedding_signal:
        outcome = "Signal exists in frozen temporal audio embeddings."
        next_step = "Proceed to a v5 embedding-based diagnostic experiment, still without changing the deployed v3 contract."
    elif prosody_has_signal:
        outcome = "Prosody inspection shows measurable separation that the 578-feature design missed."
        next_step = "Build targeted temporal/prosodic features before any new model training."
    elif label_noise:
        outcome = "No probe shows enough signal and label stability looks weak."
        next_step = "Recommend manual re-annotation or a smaller verified gold set before model work."
    else:
        outcome = "No available probe shows reliable acoustic signal and labels do not show clear instability."
        next_step = "Report that Nepali question detection may not be reliably solvable from acoustic-only features under weak supervision."

    lines = [
        "# QFind v4.5 Diagnostic Decision",
        "",
        "## Signals",
        f"- Embedding probe signal: {embedding_signal}",
        f"- Text probe signal: {text_signal}" + (f" (PR-AUC={float(text_pr_auc):.4f})" if text_pr_auc is not None else ""),
        f"- Prosody statistical signal: {prosody_has_signal}",
        f"- Label noise risk: {label_noise}",
        "",
        "## Decision",
        f"Outcome: **{outcome}**",
        "",
        f"Next step: {next_step}",
        "",
        "## Evidence Files",
        "- `reports/prosody_summary.csv`",
        "- `reports/prosody_stats_test.csv`",
        "- `reports/embedding_probe_comparison.md`",
        "- `reports/text_probe.md`",
        "- `reports/label_audit.md`",
    ]
    out_path = reports_dir / "decision.md"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def write_label_report(path: Path, payload: dict[str, Any]) -> None:
    stability = payload["stability"]
    lines = [
        "# QFind Label Audit",
        "",
        "## Metadata",
        f"- Rows: {payload['metadata_rows']}",
        f"- Positives: {payload['label_counts'].get('1', 0)}",
        f"- Negatives: {payload['label_counts'].get('0', 0)}",
        "",
        "## Annotator Agreement",
        f"- Status: {payload['annotator_agreement']['status']}",
        f"- Reason: {payload['annotator_agreement'].get('reason', 'see JSON summary')}",
        "",
        "## Confidence Scores",
        f"- Status: {payload['confidence_audit']['status']}",
        f"- Reason: {payload['confidence_audit'].get('reason', 'see JSON summary')}",
        "",
        "## Listen Check",
        f"- Samples written: `{payload['listen_check_csv']}`",
        "",
        "## Label Stability",
        f"- Status: {stability['status']}",
    ]
    if stability["status"] == "ok":
        lines.extend(
            [
                f"- Feature source: {stability['feature_source']}",
                f"- Cached samples: {stability['feature_coverage']['samples']}",
                f"- Cached positives: {stability['feature_coverage']['positives']}",
                f"- Cached negatives: {stability['feature_coverage']['negatives']}",
                f"- Positive scaled centroid variance: {stability['positive']['scaled_centroid_var_mean']:.6g}",
                f"- Negative scaled centroid variance: {stability['negative']['scaled_centroid_var_mean']:.6g}",
                f"- Label noise risk: {stability['label_noise_risk']}",
                f"- Interpretation: {stability['interpretation']}",
            ]
        )
    else:
        lines.append(f"- Reason: {stability.get('reason', 'unknown')}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    prepare_runtime(RANDOM_STATE)
    reports_dir = ensure_dir(REPORTS_DIR)
    metadata = load_metadata()
    bundle = load_feature_bundle()

    listen_path = write_listen_check(metadata, reports_dir)
    payload: dict[str, Any] = {
        "metadata_rows": int(len(metadata)),
        "label_counts": {str(k): int(v) for k, v in metadata["label"].value_counts().to_dict().items()},
        "annotator_agreement": annotator_agreement(metadata),
        "confidence_audit": confidence_audit(metadata, reports_dir),
        "listen_check_csv": str(listen_path),
        "stability": label_stability(bundle),
    }

    write_json(reports_dir / "label_audit.json", clean_json(payload))
    write_label_report(reports_dir / "label_audit.md", payload)
    decision_path = write_decision(reports_dir, payload)
    print(f"Wrote {reports_dir / 'label_audit.md'}")
    print(f"Wrote {listen_path}")
    print(f"Wrote {decision_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
