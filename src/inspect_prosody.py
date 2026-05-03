#!/usr/bin/env python3
"""Inspect QFind prosody visually and statistically.

Run from repo root:
  python src/inspect_prosody.py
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
    extract_f0_contour,
    finite_stats,
    load_audio,
    load_config,
    load_feature_bundle,
    load_metadata,
    normalize_waveform,
    prepare_runtime,
    rank_biserial_from_u,
    resolve_audio_path,
    rms_energy,
    sample_by_label,
    smooth,
    tail_slope,
    write_json,
)


RANDOM_STATE = 42
N_PER_CLASS = 10
TAIL_SECONDS = 0.5


def _feature_settings(cfg: Dict[str, Any]) -> dict[str, Any]:
    feature_cfg = cfg.get("features", {}) if isinstance(cfg, dict) else {}
    return {
        "n_fft": int(feature_cfg.get("n_fft", 2048)),
        "hop_length": int(feature_cfg.get("hop_length", 512)),
        "pitch_floor": float(feature_cfg.get("pitch_floor", 65.0)),
        "pitch_ceiling": float(feature_cfg.get("pitch_ceiling", 500.0)),
    }


def _tail_shade(ax, duration_s: float) -> None:
    start = max(0.0, float(duration_s) - TAIL_SECONDS)
    ax.axvspan(start, float(duration_s), color="#f59e0b", alpha=0.18, linewidth=0)


def _mel_spectrogram_db(y: np.ndarray, sr: int, n_fft: int, hop_length: int) -> np.ndarray:
    import librosa

    mel = librosa.feature.melspectrogram(
        y=np.asarray(y, dtype=np.float32),
        sr=int(sr),
        n_fft=int(n_fft),
        hop_length=int(hop_length),
        n_mels=128,
        power=2.0,
    )
    return librosa.power_to_db(mel, ref=np.max)


def inspect_one(row: pd.Series, cfg: Dict[str, Any]) -> dict[str, Any]:
    settings = _feature_settings(cfg)
    utt_id = str(row["utt_id"])
    label = int(row["label"])
    audio_path = resolve_audio_path(str(row["audio_path"]), utt_id=utt_id)

    y, sr = load_audio(audio_path, cfg)
    y_norm = normalize_waveform(y)
    duration_s = float(len(y_norm) / float(sr))
    wave_times = np.arange(len(y_norm), dtype=np.float64) / float(sr)

    f0_times, f0, voiced, f0_backend = extract_f0_contour(
        y_norm,
        sr,
        n_fft=settings["n_fft"],
        hop_length=settings["hop_length"],
        pitch_floor=settings["pitch_floor"],
        pitch_ceiling=settings["pitch_ceiling"],
    )
    energy_times, energy = rms_energy(
        y_norm,
        sr=sr,
        n_fft=settings["n_fft"],
        hop_length=settings["hop_length"],
    )
    energy_smoothed = smooth(energy, size=5)
    mel_db = _mel_spectrogram_db(y_norm, sr, settings["n_fft"], settings["hop_length"])

    f0_values = f0[np.isfinite(f0)]
    f0_stats = finite_stats(f0_values)
    energy_stats = finite_stats(energy_smoothed)

    summary = {
        "utt_id": utt_id,
        "label": label,
        "group": "question" if label == 1 else "non_question",
        "audio_path": str(row["audio_path"]),
        "resolved_audio_path": str(audio_path),
        "speaker_id": str(row.get("speaker_id", "")),
        "transcript": str(row.get("transcript", "")),
        "label_rule": str(row.get("label_rule", "")),
        "duration_s": duration_s,
        "f0_backend": f0_backend,
        "f0_mean": f0_stats["mean"],
        "f0_std": f0_stats["std"],
        "f0_range": f0_stats["range"],
        "f0_voiced_fraction": float(np.mean(voiced)) if voiced.size else float("nan"),
        "f0_tail500_slope": tail_slope(f0_times, f0, duration_s=duration_s, tail_s=TAIL_SECONDS),
        "energy_mean": energy_stats["mean"],
        "energy_std": energy_stats["std"],
        "energy_tail500_slope": tail_slope(energy_times, energy_smoothed, duration_s=duration_s, tail_s=TAIL_SECONDS),
    }

    return {
        "summary": summary,
        "wave_times": wave_times,
        "waveform": y_norm,
        "f0_times": f0_times,
        "f0": f0,
        "energy_times": energy_times,
        "energy": energy_smoothed,
        "mel_db": mel_db,
        "sr": sr,
        "hop_length": settings["hop_length"],
        "duration_s": duration_s,
    }


def plot_sample(sample: dict[str, Any], out_path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import librosa.display

    fig, axes = plt.subplots(4, 1, figsize=(12, 10), constrained_layout=True)
    duration_s = float(sample["duration_s"])

    axes[0].plot(sample["wave_times"], sample["waveform"], color="#1f2937", linewidth=0.7)
    axes[0].set_title(title)
    axes[0].set_ylabel("Waveform")
    _tail_shade(axes[0], duration_s)

    axes[1].plot(sample["f0_times"], sample["f0"], color="#b91c1c", linewidth=1.2)
    axes[1].set_ylabel("F0 (Hz)")
    _tail_shade(axes[1], duration_s)

    axes[2].plot(sample["energy_times"], sample["energy"], color="#2563eb", linewidth=1.2)
    axes[2].set_ylabel("RMS")
    _tail_shade(axes[2], duration_s)

    librosa.display.specshow(
        sample["mel_db"],
        sr=int(sample["sr"]),
        hop_length=int(sample["hop_length"]),
        x_axis="time",
        y_axis="mel",
        ax=axes[3],
        cmap="magma",
    )
    axes[3].set_ylabel("Mel")
    axes[3].set_xlabel("Time (s)")
    _tail_shade(axes[3], duration_s)

    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_grid(samples: list[dict[str, Any]], out_path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import librosa.display

    n = len(samples)
    fig, axes = plt.subplots(n, 4, figsize=(20, max(8, 2.1 * n)), constrained_layout=True)
    if n == 1:
        axes = np.asarray([axes])
    for row_i, sample in enumerate(samples):
        summary = sample["summary"]
        duration_s = float(sample["duration_s"])
        utt_id = summary["utt_id"]

        ax = axes[row_i, 0]
        ax.plot(sample["wave_times"], sample["waveform"], color="#1f2937", linewidth=0.5)
        ax.set_ylabel(utt_id, fontsize=7)
        ax.set_title("Waveform" if row_i == 0 else "")
        _tail_shade(ax, duration_s)

        ax = axes[row_i, 1]
        ax.plot(sample["f0_times"], sample["f0"], color="#b91c1c", linewidth=0.8)
        ax.set_title("F0" if row_i == 0 else "")
        _tail_shade(ax, duration_s)

        ax = axes[row_i, 2]
        ax.plot(sample["energy_times"], sample["energy"], color="#2563eb", linewidth=0.8)
        ax.set_title("Energy" if row_i == 0 else "")
        _tail_shade(ax, duration_s)

        ax = axes[row_i, 3]
        librosa.display.specshow(
            sample["mel_db"],
            sr=int(sample["sr"]),
            hop_length=int(sample["hop_length"]),
            x_axis="time",
            y_axis="mel",
            ax=ax,
            cmap="magma",
        )
        ax.set_title("Log-mel" if row_i == 0 else "")
        _tail_shade(ax, duration_s)
        for col_i in range(4):
            axes[row_i, col_i].tick_params(labelsize=6)
    fig.suptitle(title, fontsize=14)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def stats_tests(summary: pd.DataFrame) -> pd.DataFrame:
    from scipy.stats import mannwhitneyu

    metrics = [
        "f0_mean",
        "f0_std",
        "f0_range",
        "f0_voiced_fraction",
        "f0_tail500_slope",
        "energy_mean",
        "energy_std",
        "energy_tail500_slope",
        "duration_s",
    ]
    rows = []
    for metric in metrics:
        q = summary.loc[summary["label"] == 1, metric].to_numpy(dtype=np.float64)
        nq = summary.loc[summary["label"] == 0, metric].to_numpy(dtype=np.float64)
        q = q[np.isfinite(q)]
        nq = nq[np.isfinite(nq)]
        if len(q) < 2 or len(nq) < 2:
            rows.append(
                {
                    "statistic": metric,
                    "n_question": int(len(q)),
                    "n_nonquestion": int(len(nq)),
                    "question_mean": np.nan,
                    "nonquestion_mean": np.nan,
                    "question_median": np.nan,
                    "nonquestion_median": np.nan,
                    "u_statistic": np.nan,
                    "p_value": np.nan,
                    "rank_biserial_r": np.nan,
                }
            )
            continue
        u, p = mannwhitneyu(q, nq, alternative="two-sided")
        rows.append(
            {
                "statistic": metric,
                "n_question": int(len(q)),
                "n_nonquestion": int(len(nq)),
                "question_mean": float(np.mean(q)),
                "nonquestion_mean": float(np.mean(nq)),
                "question_median": float(np.median(q)),
                "nonquestion_median": float(np.median(nq)),
                "u_statistic": float(u),
                "p_value": float(p),
                "rank_biserial_r": rank_biserial_from_u(float(u), len(q), len(nq)),
            }
        )
    return pd.DataFrame(rows)


def main() -> int:
    prepare_runtime(RANDOM_STATE)
    cfg = load_config()
    metadata = load_metadata()
    features = load_feature_bundle()
    reports_dir = ensure_dir(REPORTS_DIR)
    plots_dir = ensure_dir(reports_dir / "prosody_plots")

    questions = sample_by_label(metadata, 1, N_PER_CLASS, RANDOM_STATE)
    nonquestions = sample_by_label(metadata, 0, N_PER_CLASS, RANDOM_STATE + 1)
    samples_df = pd.concat([questions, nonquestions], ignore_index=True)

    sample_records = []
    for row in samples_df.to_dict(orient="records"):
        resolved = resolve_audio_path(row["audio_path"], utt_id=str(row["utt_id"]))
        sample_records.append({**row, "resolved_audio_path": str(resolved)})
    write_json(reports_dir / "inspection_samples.json", clean_json(sample_records))

    inspected: list[dict[str, Any]] = []
    for row in samples_df.itertuples(index=False):
        row_series = pd.Series(row._asdict())
        try:
            sample = inspect_one(row_series, cfg)
            title = f"{sample['summary']['group']} | {sample['summary']['utt_id']} | {sample['summary']['duration_s']:.2f}s"
            plot_sample(sample, plots_dir / f"{sample['summary']['utt_id']}.png", title)
            inspected.append(sample)
            print(f"Inspected {sample['summary']['utt_id']}")
        except Exception as e:
            print(f"WARNING: failed to inspect {row_series.get('utt_id')}: {e}")

    if not inspected:
        raise RuntimeError("No samples inspected successfully")

    summary_df = pd.DataFrame([sample["summary"] for sample in inspected])
    summary_path = reports_dir / "prosody_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    stats_df = stats_tests(summary_df)
    stats_path = reports_dir / "prosody_stats_test.csv"
    stats_df.to_csv(stats_path, index=False)

    question_samples = [sample for sample in inspected if sample["summary"]["label"] == 1]
    nonquestion_samples = [sample for sample in inspected if sample["summary"]["label"] == 0]
    if question_samples:
        plot_grid(question_samples, reports_dir / "prosody_grid_questions.png", "QFind v4.5 prosody grid: questions")
    if nonquestion_samples:
        plot_grid(nonquestion_samples, reports_dir / "prosody_grid_nonquestions.png", "QFind v4.5 prosody grid: non-questions")

    summary_json = {
        "sample_count": int(len(summary_df)),
        "question_count": int((summary_df["label"] == 1).sum()),
        "nonquestion_count": int((summary_df["label"] == 0).sum()),
        "feature_matrix_shapes": {
            "X_train": list(np.asarray(features["X_train"]).shape),
            "X_test": list(np.asarray(features["X_test"]).shape),
            "feature_count": int(len(features["feature_names"])),
        },
        "outputs": {
            "samples": str(reports_dir / "inspection_samples.json"),
            "summary_csv": str(summary_path),
            "stats_csv": str(stats_path),
            "question_grid": str(reports_dir / "prosody_grid_questions.png"),
            "nonquestion_grid": str(reports_dir / "prosody_grid_nonquestions.png"),
            "individual_plot_dir": str(plots_dir),
        },
        "strongest_stat": stats_df.sort_values("p_value", na_position="last").head(1).to_dict(orient="records"),
    }
    write_json(reports_dir / "prosody_summary.json", clean_json(summary_json))

    print(f"Wrote {summary_path}")
    print(f"Wrote {stats_path}")
    print(f"Wrote plots under {plots_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
