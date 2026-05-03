"""QFind v4 feature extraction.

This module preserves the existing 578-feature QFind schema and appends a small
set of additional prosodic features computed directly from audio. The appended
features are ordered deterministically and may be safely ignored by older
artifacts through name-based alignment.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from scripts.utils.audio_features import FeatureExtractionResult, extract_features as extract_base_features
from scripts.utils.audio_features import load_audio as load_base_audio


APPENDED_FEATURE_NAMES = [
    "v4_f0_tail500_mean",
    "v4_f0_tail500_std",
    "v4_f0_tail500_range",
    "v4_f0_tail500_slope",
    "v4_f0_tail500_voiced_frac",
    "v4_f0_abs_delta_mean",
    "v4_f0_abs_delta_std",
    "v4_energy_tail500_slope",
    "v4_energy_tail500_delta_mean",
    "v4_energy_tail500_delta_std",
    "v4_centroid_tail300_delta",
    "v4_centroid_tail300_slope",
    "v4_duration_s",
    "v4_pause_ratio_200ms",
    "v4_pause_count_200ms",
    "v4_pause_mean_duration_s",
]


def _safe_float(value: Any) -> float:
    try:
        out = float(value)
        if np.isfinite(out):
            return out
    except Exception:
        pass
    return float("nan")


def _linear_slope(values: np.ndarray) -> float:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size < 3:
        return float("nan")
    x = np.arange(arr.size, dtype=np.float64)
    try:
        return float(np.polyfit(x, arr, 1)[0])
    except Exception:
        return float("nan")


def _window_slice(n_frames: int, window_s: float, sr: int, hop_length: int) -> slice:
    if n_frames <= 0:
        return slice(0, 0)
    frame_span = max(1, int(round(window_s * sr / float(hop_length))))
    frame_span = min(frame_span, n_frames)
    return slice(n_frames - frame_span, n_frames)


def _prev_window_slice(n_frames: int, window_s: float, sr: int, hop_length: int) -> slice:
    if n_frames <= 1:
        return slice(0, 0)
    frame_span = max(1, int(round(window_s * sr / float(hop_length))))
    frame_span = min(frame_span, max(1, n_frames // 2))
    end = max(0, n_frames - frame_span)
    start = max(0, end - frame_span)
    return slice(start, end)


def _summarize_f0_series(
    y: np.ndarray,
    sr: int,
    *,
    n_fft: int,
    hop_length: int,
    pitch_floor: float,
    pitch_ceiling: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return an F0 contour and voiced mask using librosa.pyin first.

    parselmouth is used only as a fallback when librosa.pyin is unavailable or
    fails on the current file.
    """
    try:
        import librosa

        f0, voiced_flag, _ = librosa.pyin(
            y,
            fmin=pitch_floor,
            fmax=pitch_ceiling,
            sr=sr,
            frame_length=n_fft,
            hop_length=hop_length,
        )
        f0 = np.asarray(f0, dtype=np.float64)
        voiced_flag = np.asarray(voiced_flag, dtype=bool) if voiced_flag is not None else np.isfinite(f0)
        return f0, voiced_flag
    except Exception:
        try:
            import parselmouth

            sound = parselmouth.Sound(np.asarray(y, dtype=np.float64), sampling_frequency=sr)
            pitch = sound.to_pitch(pitch_floor=pitch_floor, pitch_ceiling=pitch_ceiling)
            f0 = np.asarray(pitch.selected_array["frequency"], dtype=np.float64)
            voiced_flag = np.isfinite(f0) & (f0 > 0)
            f0 = np.where(voiced_flag, f0, np.nan)
            return f0, voiced_flag
        except Exception:
            return np.full((1,), np.nan, dtype=np.float64), np.zeros((1,), dtype=bool)


def _count_silence_runs(mask: np.ndarray, min_run: int) -> tuple[int, float]:
    mask = np.asarray(mask, dtype=bool)
    if mask.size == 0:
        return 0, float("nan")
    runs: List[int] = []
    run_len = 0
    for value in mask:
        if value:
            run_len += 1
        elif run_len:
            runs.append(run_len)
            run_len = 0
    if run_len:
        runs.append(run_len)
    qualifying = [run for run in runs if run >= min_run]
    if not qualifying:
        return 0, 0.0
    return len(qualifying), float(np.mean(qualifying))


def _append_v4_features(y: np.ndarray, sr: int, cfg: Dict[str, Any]) -> tuple[np.ndarray, List[str]]:
    feature_cfg = cfg.get("features", {}) if isinstance(cfg, dict) else {}
    n_fft = int(feature_cfg.get("n_fft", 2048))
    hop_length = int(feature_cfg.get("hop_length", 512))
    pitch_floor = float(feature_cfg.get("pitch_floor", 65.0))
    pitch_ceiling = float(feature_cfg.get("pitch_ceiling", 500.0))

    duration_s = float(len(y) / float(sr))
    frame_sec = hop_length / float(sr)

    import librosa

    rms = librosa.feature.rms(y=y, frame_length=n_fft, hop_length=hop_length)[0].astype(np.float64)
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr, n_fft=n_fft, hop_length=hop_length)[0].astype(np.float64)
    f0, voiced_flag = _summarize_f0_series(
        y,
        sr,
        n_fft=n_fft,
        hop_length=hop_length,
        pitch_floor=pitch_floor,
        pitch_ceiling=pitch_ceiling,
    )

    # Align series lengths defensively.
    n_frames = int(min(len(rms), len(centroid), len(f0)))
    if n_frames <= 0:
        return np.full((len(APPENDED_FEATURE_NAMES),), np.nan, dtype=np.float32), list(APPENDED_FEATURE_NAMES)
    rms = rms[:n_frames]
    centroid = centroid[:n_frames]
    f0 = f0[:n_frames]
    voiced_flag = voiced_flag[:n_frames]

    tail_500 = _window_slice(n_frames, 0.5, sr, hop_length)
    prev_500 = _prev_window_slice(n_frames, 0.5, sr, hop_length)
    tail_300 = _window_slice(n_frames, 0.3, sr, hop_length)
    prev_300 = _prev_window_slice(n_frames, 0.3, sr, hop_length)

    f0_tail = f0[tail_500]
    f0_tail_voiced = f0_tail[np.isfinite(f0_tail)]
    f0_finite = f0[np.isfinite(f0)]
    f0_abs_delta = np.abs(np.diff(f0_finite)) if f0_finite.size >= 2 else np.asarray([], dtype=np.float64)

    rms_tail = rms[tail_500]
    rms_prev = rms[prev_500]
    rms_abs_delta = np.abs(np.diff(rms)) if rms.size >= 2 else np.asarray([], dtype=np.float64)

    centroid_tail = centroid[tail_300]
    centroid_prev = centroid[prev_300]

    # Pause patterns: use low-energy runs lasting at least 200 ms.
    silence_threshold = float(np.nanpercentile(rms, 20)) if np.isfinite(rms).any() else float("nan")
    silence_mask = np.isfinite(rms) & (rms <= silence_threshold)
    min_silence_frames = max(1, int(round(0.2 / max(frame_sec, 1e-6))))
    silence_run_count, silence_run_mean = _count_silence_runs(silence_mask, min_silence_frames)
    silence_frames = int(np.sum(silence_mask))
    speech_frames = int(np.sum(~silence_mask))
    pause_ratio = float(silence_frames / max(1, speech_frames)) if np.isfinite(silence_threshold) else float("nan")

    feats = np.asarray(
        [
            float(np.nanmean(f0_tail_voiced)) if f0_tail_voiced.size else float("nan"),
            float(np.nanstd(f0_tail_voiced)) if f0_tail_voiced.size else float("nan"),
            float(np.nanmax(f0_tail_voiced) - np.nanmin(f0_tail_voiced)) if f0_tail_voiced.size else float("nan"),
            _linear_slope(f0_tail_voiced),
            float(np.mean(voiced_flag)) if voiced_flag.size else float("nan"),
            float(np.nanmean(f0_abs_delta)) if f0_abs_delta.size else float("nan"),
            float(np.nanstd(f0_abs_delta)) if f0_abs_delta.size else float("nan"),
            _linear_slope(rms_tail),
            float(np.nanmean(rms_tail) - np.nanmean(rms_prev)) if rms_tail.size and rms_prev.size else float("nan"),
            float(np.nanstd(rms_tail - np.nanmean(rms_prev))) if rms_tail.size and rms_prev.size else float("nan"),
            float(np.nanmean(centroid_tail) - np.nanmean(centroid_prev)) if centroid_tail.size and centroid_prev.size else float("nan"),
            _linear_slope(centroid_tail),
            duration_s,
            pause_ratio,
            float(silence_run_count),
            float(silence_run_mean * frame_sec) if np.isfinite(silence_run_mean) else float("nan"),
        ],
        dtype=np.float32,
    )

    return feats, list(APPENDED_FEATURE_NAMES)


def extract_features(y: np.ndarray, sr: int, cfg: Dict[str, Any]) -> tuple[np.ndarray, List[str]]:
    base_vector, base_names = extract_base_features(y, sr, cfg)
    append_vector, append_names = _append_v4_features(y, sr, cfg)
    names = list(base_names) + list(append_names)
    vector = np.concatenate([np.asarray(base_vector, dtype=np.float32), np.asarray(append_vector, dtype=np.float32)]).astype(
        np.float32
    )
    if len(names) != vector.size:
        raise RuntimeError(f"Feature name/size mismatch: {len(names)} names vs {vector.size} dims")
    return vector, names


def extract_features_from_path(audio_path: str | Path, cfg: Dict[str, Any]) -> FeatureExtractionResult:
    try:
        audio_cfg = cfg.get("audio", {}) if isinstance(cfg, dict) else {}
        y, sr = load_base_audio(
            audio_path,
            sr=int(audio_cfg.get("sr", 16000)),
            mono=bool(audio_cfg.get("mono", True)),
            min_duration_s=float(audio_cfg.get("min_duration_s", 0.25)),
        )
        vector, names = extract_features(y, sr, cfg)
        return FeatureExtractionResult(vector=vector, names=names, error=None)
    except Exception as e:
        try:
            y = np.zeros(int(cfg.get("audio", {}).get("sr", 16000)), dtype=np.float32)
            vector, names = extract_features(y, int(cfg.get("audio", {}).get("sr", 16000)), cfg)
            vector[:] = np.nan
        except Exception:
            vector = np.full((len(APPENDED_FEATURE_NAMES) + 1,), np.nan, dtype=np.float32)
            names = ["feature_0"]
        return FeatureExtractionResult(vector=vector, names=names, error=str(e))

