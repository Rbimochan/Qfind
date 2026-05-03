"""Audio feature extraction for QFind v3 (classical ML).

This module implements a stable-order acoustic/prosodic feature vector designed for
question detection in Nepali speech. It uses only classical signal processing and
Praat (via praat-parselmouth) for pitch/voice quality metrics.

Public API:
  - load_audio(path, sr, mono, min_duration_s)
  - extract_features(y, sr, cfg)
  - extract_features_from_path(path, cfg)

Failure handling:
  - If a sub-feature family fails (e.g., Praat on a corrupted file), that block is
	filled with NaNs and extraction continues.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


SUPPORTED_EXTENSIONS = {".flac", ".wav", ".mp3", ".ogg", ".m4a"}


@dataclass(frozen=True)
class FeatureExtractionResult:
	vector: np.ndarray
	names: List[str]
	error: Optional[str] = None


def _safe_float(x: Any) -> float:
	try:
		v = float(x)
		if np.isfinite(v):
			return v
	except Exception:
		pass
	return float("nan")


def _nan_block(n: int, names: Sequence[str]) -> Tuple[np.ndarray, List[str]]:
	return np.full((n,), np.nan, dtype=np.float32), list(names)


def load_audio(
	audio_path: str | Path,
	*,
	sr: int = 16000,
	mono: bool = True,
	min_duration_s: float = 0.25,
) -> Tuple[np.ndarray, int]:
	"""Load audio with librosa; raises ValueError with actionable message."""
	audio_path = Path(audio_path)
	if not audio_path.exists():
		raise ValueError(f"Audio file not found: {audio_path}")
	if audio_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
		raise ValueError(
			f"Unsupported audio extension '{audio_path.suffix}'. "
			f"Supported: {sorted(SUPPORTED_EXTENSIONS)}"
		)

	try:
		import librosa
	except Exception as e:
		raise RuntimeError(
			"librosa is required for audio loading. Install dependencies from requirements.txt"
		) from e

	y, loaded_sr = librosa.load(str(audio_path), sr=sr, mono=mono)
	if y is None or len(y) == 0:
		raise ValueError(f"Failed to load audio or empty audio: {audio_path}")
	y = np.asarray(y, dtype=np.float32)
	duration_s = len(y) / float(loaded_sr)
	if duration_s < float(min_duration_s):
		raise ValueError(
			f"Audio too short ({duration_s:.3f}s < {min_duration_s:.3f}s): {audio_path}"
		)
	if not np.all(np.isfinite(y)):
		y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
	return y, int(loaded_sr)


def _frame_tail_slice(n_frames: int, tail_frames: int) -> slice:
	if n_frames <= 0:
		return slice(0, 0)
	tail_frames = max(1, min(int(tail_frames), int(n_frames)))
	return slice(n_frames - tail_frames, n_frames)


def _stats_1d(x: np.ndarray) -> Dict[str, float]:
	x = np.asarray(x)
	x = x[np.isfinite(x)]
	if x.size == 0:
		return {
			"mean": np.nan,
			"std": np.nan,
			"min": np.nan,
			"max": np.nan,
			"median": np.nan,
			"p10": np.nan,
			"p90": np.nan,
			"iqr": np.nan,
		}
	return {
		"mean": float(np.mean(x)),
		"std": float(np.std(x)),
		"min": float(np.min(x)),
		"max": float(np.max(x)),
		"median": float(np.median(x)),
		"p10": float(np.percentile(x, 10)),
		"p90": float(np.percentile(x, 90)),
		"iqr": float(np.percentile(x, 75) - np.percentile(x, 25)),
	}


def _linear_slope(y: np.ndarray) -> float:
	y = np.asarray(y)
	y = y[np.isfinite(y)]
	if y.size < 3:
		return float("nan")
	x = np.arange(y.size, dtype=np.float32)
	# polyfit can be numerically brittle on constant signals; guard it.
	try:
		return float(np.polyfit(x, y.astype(np.float32), deg=1)[0])
	except Exception:
		return float("nan")


def _extract_mfcc_block(
	y: np.ndarray,
	sr: int,
	*,
	n_mfcc: int,
	n_fft: int,
	hop_length: int,
	tail_window_s: float,
) -> Tuple[np.ndarray, List[str]]:
	import librosa

	mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc, n_fft=n_fft, hop_length=hop_length)
	d1 = librosa.feature.delta(mfcc, order=1)
	d2 = librosa.feature.delta(mfcc, order=2)

	n_frames = mfcc.shape[1]
	tail_frames = int((tail_window_s * sr) / float(hop_length))
	tail = _frame_tail_slice(n_frames, tail_frames)

	features: List[float] = []
	names: List[str] = []

	def add_stats(mat: np.ndarray, prefix: str, window: str) -> None:
		# mat shape: (n_mfcc, frames)
		for i in range(mat.shape[0]):
			row = mat[i]
			v_mean = float(np.mean(row)) if row.size else float("nan")
			v_std = float(np.std(row)) if row.size else float("nan")
			features.extend([v_mean, v_std])
			names.extend([f"{prefix}{i}_{window}_mean", f"{prefix}{i}_{window}_std"])

	add_stats(mfcc, "mfcc_", "full")
	add_stats(mfcc[:, tail], "mfcc_", "tail")
	add_stats(d1, "mfcc_d1_", "full")
	add_stats(d1[:, tail], "mfcc_d1_", "tail")
	add_stats(d2, "mfcc_d2_", "full")
	add_stats(d2[:, tail], "mfcc_d2_", "tail")

	return np.asarray(features, dtype=np.float32), names


def _extract_chroma_block(
	y: np.ndarray,
	sr: int,
	*,
	n_fft: int,
	hop_length: int,
) -> Tuple[np.ndarray, List[str]]:
	import librosa

	chroma = librosa.feature.chroma_stft(y=y, sr=sr, n_fft=n_fft, hop_length=hop_length)
	feats: List[float] = []
	names: List[str] = []
	for i in range(chroma.shape[0]):
		feats.append(float(np.mean(chroma[i])))
		feats.append(float(np.std(chroma[i])))
		names.append(f"chroma_{i}_mean")
		names.append(f"chroma_{i}_std")
	return np.asarray(feats, dtype=np.float32), names


def _extract_tonnetz_block(y: np.ndarray, sr: int) -> Tuple[np.ndarray, List[str]]:
	import librosa

	y_harm = librosa.effects.harmonic(y)
	ton = librosa.feature.tonnetz(y=y_harm, sr=sr)
	feats: List[float] = []
	names: List[str] = []
	for i in range(ton.shape[0]):
		feats.append(float(np.mean(ton[i])))
		feats.append(float(np.std(ton[i])))
		names.append(f"tonnetz_{i}_mean")
		names.append(f"tonnetz_{i}_std")
	return np.asarray(feats, dtype=np.float32), names


def _extract_spectral_block(
	y: np.ndarray,
	sr: int,
	*,
	n_fft: int,
	hop_length: int,
) -> Tuple[np.ndarray, List[str]]:
	import librosa

	centroid = librosa.feature.spectral_centroid(y=y, sr=sr, n_fft=n_fft, hop_length=hop_length)[0]
	bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr, n_fft=n_fft, hop_length=hop_length)[0]
	rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr, n_fft=n_fft, hop_length=hop_length)[0]
	flatness = librosa.feature.spectral_flatness(y=y, n_fft=n_fft, hop_length=hop_length)[0]
	zcr = librosa.feature.zero_crossing_rate(y, hop_length=hop_length)[0]
	rms = librosa.feature.rms(y=y, frame_length=n_fft, hop_length=hop_length)[0]
	contrast = librosa.feature.spectral_contrast(y=y, sr=sr, n_fft=n_fft, hop_length=hop_length)

	feats: List[float] = []
	names: List[str] = []

	def add_1d(x: np.ndarray, prefix: str) -> None:
		feats.append(float(np.mean(x)))
		feats.append(float(np.std(x)))
		names.append(f"{prefix}_mean")
		names.append(f"{prefix}_std")

	add_1d(centroid, "spectral_centroid")
	add_1d(bandwidth, "spectral_bandwidth")
	add_1d(rolloff, "spectral_rolloff")
	add_1d(flatness, "spectral_flatness")
	add_1d(zcr, "zcr")
	add_1d(rms, "rms")

	# Contrast: per-band mean/std (7 bands by default) => 14 dims
	for i in range(contrast.shape[0]):
		feats.append(float(np.mean(contrast[i])))
		feats.append(float(np.std(contrast[i])))
		names.append(f"spectral_contrast_{i}_mean")
		names.append(f"spectral_contrast_{i}_std")

	return np.asarray(feats, dtype=np.float32), names


def _extract_praat_pitch_and_voice(
	y: np.ndarray,
	sr: int,
	*,
	tail_window_s: float,
	pitch_floor: float,
	pitch_ceiling: float,
) -> Tuple[np.ndarray, List[str]]:
	"""Praat-based pitch + voice quality features.

	Returns:
	  - Pitch stats (~18)
	  - Voice quality stats (6): jitter, shimmer, HNR, F1-3 means
	"""
	try:
		import parselmouth
		from parselmouth.praat import call
	except Exception as e:
		# Missing dependency: provide NaN features with stable names.
		pitch_names = [
			"f0_voiced_frac",
			"f0_mean",
			"f0_std",
			"f0_min",
			"f0_max",
			"f0_median",
			"f0_iqr",
			"f0_p10",
			"f0_p90",
			"f0_start_mean",
			"f0_end_mean",
			"f0_end_minus_start",
			"f0_tail_mean",
			"f0_tail_slope",
			"f0_global_slope",
			"f0_voiced_count",
			"f0_unvoiced_count",
			"f0_tail_rise",
		]
		voice_names = [
			"jitter_local",
			"shimmer_local",
			"hnr_mean",
			"formant_f1_mean",
			"formant_f2_mean",
			"formant_f3_mean",
		]
		vec, names = _nan_block(len(pitch_names) + len(voice_names), pitch_names + voice_names)
		return vec, names

	# ParSelmouth prefers float64
	y64 = np.asarray(y, dtype=np.float64)
	sound = parselmouth.Sound(y64, sampling_frequency=sr)

	pitch_names: List[str] = []
	pitch_feats: List[float] = []
	voice_names: List[str] = []
	voice_feats: List[float] = []

	# --------------------
	# Pitch/F0 features
	# --------------------
	try:
		pitch_obj = sound.to_pitch(pitch_floor=pitch_floor, pitch_ceiling=pitch_ceiling)
		f0 = pitch_obj.selected_array["frequency"]
		f0 = np.asarray(f0, dtype=np.float64)
		voiced = f0[f0 > 0]
		voiced_frac = float(voiced.size / float(f0.size)) if f0.size else float("nan")
		st = _stats_1d(voiced)

		# Start/end means over first/last 10% of voiced samples
		if voiced.size >= 5:
			k = max(1, int(0.1 * voiced.size))
			start_mean = float(np.mean(voiced[:k]))
			end_mean = float(np.mean(voiced[-k:]))
		else:
			start_mean = float("nan")
			end_mean = float("nan")

		# Tail window based on pitch time sampling
		try:
			time_step = float(pitch_obj.get_time_step())
			tail_n = int(max(1, round(tail_window_s / max(1e-6, time_step))))
		except Exception:
			tail_n = max(1, int(0.25 * voiced.size))
		tail_voiced = voiced[-tail_n:] if voiced.size else np.asarray([], dtype=np.float64)
		tail_mean = float(np.mean(tail_voiced)) if tail_voiced.size else float("nan")
		tail_slope = _linear_slope(tail_voiced)
		global_slope = _linear_slope(voiced)
		tail_rise = float(tail_mean - st["mean"]) if np.isfinite(tail_mean) and np.isfinite(st["mean"]) else float("nan")

		pitch_feats = [
			voiced_frac,
			st["mean"],
			st["std"],
			st["min"],
			st["max"],
			st["median"],
			st["iqr"],
			st["p10"],
			st["p90"],
			start_mean,
			end_mean,
			float(end_mean - start_mean) if np.isfinite(start_mean) and np.isfinite(end_mean) else float("nan"),
			tail_mean,
			tail_slope,
			global_slope,
			float(voiced.size),
			float(max(0, f0.size - voiced.size)) if f0.size else float("nan"),
			tail_rise,
		]
		pitch_names = [
			"f0_voiced_frac",
			"f0_mean",
			"f0_std",
			"f0_min",
			"f0_max",
			"f0_median",
			"f0_iqr",
			"f0_p10",
			"f0_p90",
			"f0_start_mean",
			"f0_end_mean",
			"f0_end_minus_start",
			"f0_tail_mean",
			"f0_tail_slope",
			"f0_global_slope",
			"f0_voiced_count",
			"f0_unvoiced_count",
			"f0_tail_rise",
		]
	except Exception:
		pitch_names = [
			"f0_voiced_frac",
			"f0_mean",
			"f0_std",
			"f0_min",
			"f0_max",
			"f0_median",
			"f0_iqr",
			"f0_p10",
			"f0_p90",
			"f0_start_mean",
			"f0_end_mean",
			"f0_end_minus_start",
			"f0_tail_mean",
			"f0_tail_slope",
			"f0_global_slope",
			"f0_voiced_count",
			"f0_unvoiced_count",
			"f0_tail_rise",
		]
		pitch_feats = [float("nan")] * len(pitch_names)

	# --------------------
	# Voice quality features (jitter/shimmer/HNR + formants)
	# --------------------
	try:
		point_process = call(sound, "To PointProcess (periodic, cc)", pitch_floor, pitch_ceiling)
		jitter_local = _safe_float(call(point_process, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3))
		shimmer_local = _safe_float(
			call([sound, point_process], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
		)

		harmonicity = call(sound, "To Harmonicity (cc)", 0.01, pitch_floor, 0.1, 1.0)
		hnr_mean = _safe_float(call(harmonicity, "Get mean", 0, 0))

		formant = call(sound, "To Formant (burg)", 0.0, 5, 5500, 0.025, 50)
		f1 = _safe_float(call(formant, "Get mean", 1, 0, 0, "Hertz"))
		f2 = _safe_float(call(formant, "Get mean", 2, 0, 0, "Hertz"))
		f3 = _safe_float(call(formant, "Get mean", 3, 0, 0, "Hertz"))

		voice_feats = [jitter_local, shimmer_local, hnr_mean, f1, f2, f3]
	except Exception:
		voice_feats = [float("nan")] * 6

	voice_names = [
		"jitter_local",
		"shimmer_local",
		"hnr_mean",
		"formant_f1_mean",
		"formant_f2_mean",
		"formant_f3_mean",
	]

	vec = np.asarray(pitch_feats + voice_feats, dtype=np.float32)
	names = pitch_names + voice_names
	return vec, names


def _extract_temporal_block(
	y: np.ndarray,
	sr: int,
	*,
	n_fft: int,
	hop_length: int,
	tail_window_s: float,
) -> Tuple[np.ndarray, List[str]]:
	import librosa

	duration_s = float(len(y) / float(sr))
	rms = librosa.feature.rms(y=y, frame_length=n_fft, hop_length=hop_length)[0]
	zcr = librosa.feature.zero_crossing_rate(y, hop_length=hop_length)[0]
	centroid = librosa.feature.spectral_centroid(y=y, sr=sr, n_fft=n_fft, hop_length=hop_length)[0]

	n_frames = int(rms.size)
	tail_frames = int((tail_window_s * sr) / float(hop_length))
	tail = _frame_tail_slice(n_frames, tail_frames)

	rms_mean = float(np.mean(rms))
	rms_std = float(np.std(rms))
	rms_tail_mean = float(np.mean(rms[tail])) if rms[tail].size else float("nan")
	rms_tail_ratio = float(rms_tail_mean / (rms_mean + 1e-8)) if np.isfinite(rms_tail_mean) else float("nan")
	rms_slope = _linear_slope(rms)
	# Silence proxy: fraction of frames with RMS below 10th percentile
	try:
		thr = float(np.percentile(rms, 10))
		silence_ratio = float(np.mean(rms <= thr))
	except Exception:
		silence_ratio = float("nan")

	zcr_tail_mean = float(np.mean(zcr[tail])) if zcr[tail].size else float("nan")
	zcr_tail_ratio = float(zcr_tail_mean / (float(np.mean(zcr)) + 1e-8)) if np.isfinite(zcr_tail_mean) else float("nan")
	centroid_tail_mean = float(np.mean(centroid[tail])) if centroid[tail].size else float("nan")
	centroid_tail_ratio = float(centroid_tail_mean / (float(np.mean(centroid)) + 1e-8)) if np.isfinite(centroid_tail_mean) else float("nan")

	feats = np.asarray(
		[
			duration_s,
			rms_mean,
			rms_std,
			rms_tail_mean,
			rms_tail_ratio,
			rms_slope,
			silence_ratio,
			zcr_tail_mean,
			zcr_tail_ratio,
			centroid_tail_mean,
			centroid_tail_ratio,
			float(np.max(rms) if rms.size else np.nan),
		],
		dtype=np.float32,
	)
	names = [
		"duration_s",
		"rms_mean_dup",
		"rms_std_dup",
		"rms_tail_mean",
		"rms_tail_ratio",
		"rms_slope",
		"silence_ratio",
		"zcr_tail_mean",
		"zcr_tail_ratio",
		"centroid_tail_mean",
		"centroid_tail_ratio",
		"rms_max",
	]
	return feats, names


def extract_features(y: np.ndarray, sr: int, cfg: Dict[str, Any]) -> Tuple[np.ndarray, List[str]]:
	"""Extract the full QFind v3 feature vector.

	This function must be deterministic given identical inputs/config.
	"""
	feature_cfg = cfg.get("features", {}) if isinstance(cfg, dict) else {}
	audio_cfg = cfg.get("audio", {}) if isinstance(cfg, dict) else {}

	n_mfcc = int(feature_cfg.get("mfcc_n", 40))
	n_fft = int(feature_cfg.get("n_fft", 2048))
	hop_length = int(feature_cfg.get("hop_length", 512))
	tail_window_s = float(feature_cfg.get("tail_window_s", 0.25))
	use_praat = bool(feature_cfg.get("use_praat", True))
	pitch_floor = float(feature_cfg.get("pitch_floor", 65.0))
	pitch_ceiling = float(feature_cfg.get("pitch_ceiling", 500.0))

	# Normalize/clamp for Praat stability.
	y = np.asarray(y, dtype=np.float32)
	if y.size == 0:
		raise ValueError("Empty audio waveform provided")
	if not np.all(np.isfinite(y)):
		y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
	max_abs = float(np.max(np.abs(y)))
	if max_abs > 0:
		y = (y / max_abs).astype(np.float32)

	blocks: List[np.ndarray] = []
	names: List[str] = []

	# MFCC block (480 dims if mfcc_n=40)
	try:
		vec, nm = _extract_mfcc_block(
			y,
			sr,
			n_mfcc=n_mfcc,
			n_fft=n_fft,
			hop_length=hop_length,
			tail_window_s=tail_window_s,
		)
	except Exception:
		expected = n_mfcc * 3 * 2 * 2
		nm = []
		# Build deterministic names even on failure
		for base in ("mfcc_", "mfcc_d1_", "mfcc_d2_"):
			for i in range(n_mfcc):
				for window in ("full", "tail"):
					nm.extend([f"{base}{i}_{window}_mean", f"{base}{i}_{window}_std"])
		vec, nm = _nan_block(expected, nm)
	blocks.append(vec)
	names.extend(nm)

	# Chroma
	try:
		vec, nm = _extract_chroma_block(y, sr, n_fft=n_fft, hop_length=hop_length)
	except Exception:
		nm = [f"chroma_{i}_mean" for i in range(12)] + [f"chroma_{i}_std" for i in range(12)]
		vec, nm = _nan_block(24, nm)
	blocks.append(vec)
	names.extend(nm)

	# Tonnetz
	try:
		vec, nm = _extract_tonnetz_block(y, sr)
	except Exception:
		nm = []
		for i in range(6):
			nm.extend([f"tonnetz_{i}_mean", f"tonnetz_{i}_std"])
		vec, nm = _nan_block(12, nm)
	blocks.append(vec)
	names.extend(nm)

	# Spectral block (~26)
	try:
		vec, nm = _extract_spectral_block(y, sr, n_fft=n_fft, hop_length=hop_length)
	except Exception:
		base = [
			"spectral_centroid",
			"spectral_bandwidth",
			"spectral_rolloff",
			"spectral_flatness",
			"zcr",
			"rms",
		]
		nm = []
		for b in base:
			nm.extend([f"{b}_mean", f"{b}_std"])
		for i in range(7):
			nm.extend([f"spectral_contrast_{i}_mean", f"spectral_contrast_{i}_std"])
		vec, nm = _nan_block(26, nm)
	blocks.append(vec)
	names.extend(nm)

	# Praat pitch + voice quality (optional)
	if use_praat:
		vec, nm = _extract_praat_pitch_and_voice(
			y,
			sr,
			tail_window_s=tail_window_s,
			pitch_floor=pitch_floor,
			pitch_ceiling=pitch_ceiling,
		)
	else:
		nm = [
			"f0_voiced_frac",
			"f0_mean",
			"f0_std",
			"f0_min",
			"f0_max",
			"f0_median",
			"f0_iqr",
			"f0_p10",
			"f0_p90",
			"f0_start_mean",
			"f0_end_mean",
			"f0_end_minus_start",
			"f0_tail_mean",
			"f0_tail_slope",
			"f0_global_slope",
			"f0_voiced_count",
			"f0_unvoiced_count",
			"f0_tail_rise",
			"jitter_local",
			"shimmer_local",
			"hnr_mean",
			"formant_f1_mean",
			"formant_f2_mean",
			"formant_f3_mean",
		]
		vec, nm = _nan_block(len(nm), nm)
	blocks.append(vec)
	names.extend(nm)

	# Temporal/prosodic (12)
	try:
		vec, nm = _extract_temporal_block(
			y,
			sr,
			n_fft=n_fft,
			hop_length=hop_length,
			tail_window_s=tail_window_s,
		)
	except Exception:
		nm = [
			"duration_s",
			"rms_mean_dup",
			"rms_std_dup",
			"rms_tail_mean",
			"rms_tail_ratio",
			"rms_slope",
			"silence_ratio",
			"zcr_tail_mean",
			"zcr_tail_ratio",
			"centroid_tail_mean",
			"centroid_tail_ratio",
			"rms_max",
		]
		vec, nm = _nan_block(12, nm)
	blocks.append(vec)
	names.extend(nm)

	vector = np.concatenate(blocks).astype(np.float32)
	if len(names) != vector.size:
		raise RuntimeError(f"Feature name/size mismatch: {len(names)} names vs {vector.size} dims")
	return vector, names


def extract_features_from_path(audio_path: str | Path, cfg: Dict[str, Any]) -> FeatureExtractionResult:
	"""Convenience wrapper: load audio then extract features.

	Never raises for per-file errors; returns FeatureExtractionResult with an error string.
	"""
	try:
		audio_cfg = cfg.get("audio", {}) if isinstance(cfg, dict) else {}
		y, sr = load_audio(
			audio_path,
			sr=int(audio_cfg.get("sr", 16000)),
			mono=bool(audio_cfg.get("mono", True)),
			min_duration_s=float(audio_cfg.get("min_duration_s", 0.25)),
		)
		vec, names = extract_features(y, sr, cfg)
		return FeatureExtractionResult(vector=vec, names=names, error=None)
	except Exception as e:
		# Produce deterministic names from config for stable downstream matrices.
		try:
			dummy = np.zeros(int(cfg.get("audio", {}).get("sr", 16000)), dtype=np.float32)
			vec, names = extract_features(dummy, int(cfg.get("audio", {}).get("sr", 16000)), cfg)
			vec[:] = np.nan
		except Exception:
			# Last-resort: unknown schema
			vec = np.full((1,), np.nan, dtype=np.float32)
			names = ["feature_0"]
		return FeatureExtractionResult(vector=vec, names=names, error=str(e))

