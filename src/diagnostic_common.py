"""Shared helpers for QFind diagnostic scripts."""

from __future__ import annotations

import json
import math
import os
import random
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, Sequence

import joblib
import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = REPO_ROOT / "data" / "raw"
DATA_FEATURES = REPO_ROOT / "data" / "features"
REPORTS_DIR = REPO_ROOT / "reports"
RANDOM_STATE = 42


def prepare_runtime(seed: int = RANDOM_STATE) -> None:
    random.seed(seed)
    np.random.seed(seed)
    cache_dir = REPO_ROOT / ".cache"
    mpl_cache = cache_dir / "matplotlib"
    cache_dir.mkdir(parents=True, exist_ok=True)
    mpl_cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("XDG_CACHE_HOME", str(cache_dir))
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_cache))
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_json(path: Path, default: Any = None) -> Any:
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def write_json(path: Path, payload: Any) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def load_config(path: Path | None = None) -> Dict[str, Any]:
    import yaml

    cfg_path = path or (REPO_ROOT / "configs" / "experiment_config.yaml")
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if not isinstance(cfg, dict):
        raise ValueError(f"Config must be a mapping: {cfg_path}")
    return cfg


def load_metadata(path: Path | None = None) -> pd.DataFrame:
    metadata_path = path or (DATA_RAW / "metadata.csv")
    if not metadata_path.exists():
        raise FileNotFoundError(f"Missing metadata: {metadata_path}")
    df = pd.read_csv(metadata_path)
    required = {"utt_id", "audio_path", "label"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Metadata missing required columns: {missing}")
    return df


def load_feature_bundle(path: Path | None = None) -> Dict[str, Any]:
    features_path = path or (DATA_FEATURES / "features.joblib")
    if not features_path.exists():
        raise FileNotFoundError(f"Missing cached features: {features_path}")
    bundle = joblib.load(features_path)
    if not isinstance(bundle, dict):
        raise TypeError("features.joblib must contain a dictionary")
    return bundle


def resolve_audio_path(audio_path: str | Path, utt_id: str | None = None) -> Path:
    raw = Path(str(audio_path))
    candidates = []
    candidates.append(raw)
    if not raw.is_absolute():
        candidates.append(REPO_ROOT / raw)
    basename = raw.name
    if utt_id:
        for suffix in (".flac", ".wav", ".mp3", ".ogg", ".m4a"):
            candidates.append(DATA_RAW / "audio" / f"{utt_id}{suffix}")
            candidates.append(REPO_ROOT / "data" / "audio" / f"{utt_id}{suffix}")
            candidates.append(REPO_ROOT / "samples" / f"{utt_id}{suffix}")
    candidates.extend(
        [
            DATA_RAW / "audio" / basename,
            REPO_ROOT / "data" / "audio" / basename,
            REPO_ROOT / "samples" / basename,
        ]
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Could not resolve audio path for {audio_path}")


def sample_by_label(df: pd.DataFrame, label: int, n: int, seed: int = RANDOM_STATE) -> pd.DataFrame:
    subset = df[df["label"].astype(int) == int(label)].copy()
    if subset.empty:
        return subset
    return subset.sample(n=min(int(n), len(subset)), random_state=seed)


def load_audio(audio_path: Path, cfg: Dict[str, Any] | None = None) -> tuple[np.ndarray, int]:
    from scripts.utils.audio_features import load_audio as load_audio_file

    cfg = cfg or {}
    audio_cfg = cfg.get("audio", {}) if isinstance(cfg, dict) else {}
    y, sr = load_audio_file(
        audio_path,
        sr=int(audio_cfg.get("sr", 16000)),
        mono=bool(audio_cfg.get("mono", True)),
        min_duration_s=float(audio_cfg.get("min_duration_s", 0.25)),
    )
    return np.asarray(y, dtype=np.float32), int(sr)


def normalize_waveform(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=np.float32)
    max_abs = float(np.nanmax(np.abs(y))) if y.size else 0.0
    if max_abs <= 0 or not math.isfinite(max_abs):
        return y
    return (y / max_abs).astype(np.float32)


def extract_f0_contour(
    y: np.ndarray,
    sr: int,
    *,
    n_fft: int = 2048,
    hop_length: int = 512,
    pitch_floor: float = 65.0,
    pitch_ceiling: float = 500.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    import librosa

    try:
        f0, voiced, _ = librosa.pyin(
            np.asarray(y, dtype=np.float32),
            fmin=float(pitch_floor),
            fmax=float(pitch_ceiling),
            sr=int(sr),
            frame_length=int(n_fft),
            hop_length=int(hop_length),
        )
        f0 = np.asarray(f0, dtype=np.float64)
        voiced = np.asarray(voiced, dtype=bool) if voiced is not None else np.isfinite(f0)
        times = librosa.frames_to_time(np.arange(len(f0)), sr=sr, hop_length=hop_length)
        return times, f0, voiced, "librosa.pyin"
    except Exception:
        try:
            import parselmouth

            sound = parselmouth.Sound(np.asarray(y, dtype=np.float64), sampling_frequency=sr)
            pitch = sound.to_pitch(pitch_floor=float(pitch_floor), pitch_ceiling=float(pitch_ceiling))
            f0 = np.asarray(pitch.selected_array["frequency"], dtype=np.float64)
            voiced = np.isfinite(f0) & (f0 > 0)
            f0 = np.where(voiced, f0, np.nan)
            time_step = float(pitch.get_time_step())
            times = np.arange(len(f0), dtype=np.float64) * time_step
            return times, f0, voiced, "parselmouth"
        except Exception:
            return np.asarray([], dtype=np.float64), np.asarray([], dtype=np.float64), np.asarray([], dtype=bool), "failed"


def rms_energy(
    y: np.ndarray,
    *,
    sr: int = 16000,
    n_fft: int = 2048,
    hop_length: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    import librosa

    energy = librosa.feature.rms(y=np.asarray(y, dtype=np.float32), frame_length=n_fft, hop_length=hop_length)[0]
    times = librosa.frames_to_time(np.arange(len(energy)), sr=int(sr), hop_length=hop_length)
    return times.astype(np.float64), np.asarray(energy, dtype=np.float64)


def smooth(values: np.ndarray, size: int = 5) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if values.size < 3 or size <= 1:
        return values
    try:
        from scipy.ndimage import uniform_filter1d

        return uniform_filter1d(values, size=min(size, values.size), mode="nearest")
    except Exception:
        return values


def tail_slope(times: np.ndarray, values: np.ndarray, *, duration_s: float, tail_s: float = 0.5) -> float:
    times = np.asarray(times, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    if times.size == 0 or values.size == 0:
        return float("nan")
    n = min(times.size, values.size)
    times = times[:n]
    values = values[:n]
    mask = (times >= max(0.0, float(duration_s) - float(tail_s))) & np.isfinite(values)
    if int(np.sum(mask)) < 3:
        return float("nan")
    x = times[mask] - float(np.min(times[mask]))
    y = values[mask]
    try:
        return float(np.polyfit(x, y, deg=1)[0])
    except Exception:
        return float("nan")


def finite_stats(values: np.ndarray) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {"mean": float("nan"), "std": float("nan"), "range": float("nan")}
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "range": float(np.max(arr) - np.min(arr)),
    }


def point_biserial_vector(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    out = np.full((X.shape[1],), np.nan, dtype=np.float64)
    for i in range(X.shape[1]):
        xi = X[:, i]
        mask = np.isfinite(xi) & np.isfinite(y)
        if int(np.sum(mask)) < 3:
            continue
        xv = xi[mask]
        yv = y[mask]
        if len(np.unique(xv)) < 2 or len(np.unique(yv)) < 2:
            continue
        p = float(np.mean(yv == 1))
        q = 1.0 - p
        std = float(np.std(xv, ddof=1))
        if std <= 0 or not np.isfinite(std):
            continue
        out[i] = float((np.mean(xv[yv == 1]) - np.mean(xv[yv == 0])) * math.sqrt(p * q) / std)
    return out


def summarize_correlations(X: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    r = point_biserial_vector(X, y)
    abs_r = np.abs(r[np.isfinite(r)])
    return {
        "max_abs_r": float(np.max(abs_r)) if abs_r.size else float("nan"),
        "dims_abs_r_gt_0_08": int(np.sum(abs_r > 0.08)),
        "dims_abs_r_gt_0_15": int(np.sum(abs_r > 0.15)),
    }


def rank_biserial_from_u(u_stat: float, n_question: int, n_nonquestion: int) -> float:
    denom = float(n_question * n_nonquestion)
    if denom <= 0:
        return float("nan")
    return float(2.0 * float(u_stat) / denom - 1.0)


def clean_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return clean_json(obj.tolist())
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        value = float(obj)
        return value if math.isfinite(value) else None
    return obj
