"""Waveform augmentation for QFind v3.

Augmentations are classical signal transforms used ONLY for training-time minority
class balancing. They should never be applied to validation/test data.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np


def _clip(y: np.ndarray) -> np.ndarray:
	y = np.asarray(y, dtype=np.float32)
	if not np.all(np.isfinite(y)):
		y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
	return np.clip(y, -1.0, 1.0)


def _add_noise(y: np.ndarray, rng: np.random.Generator, snr_db_min: float, snr_db_max: float) -> np.ndarray:
	y = np.asarray(y, dtype=np.float32)
	snr_db = float(rng.uniform(snr_db_min, snr_db_max))
	signal_power = float(np.mean(y * y) + 1e-12)
	noise_power = signal_power / (10 ** (snr_db / 10.0))
	noise = rng.normal(0.0, np.sqrt(noise_power), size=y.shape).astype(np.float32)
	return _clip(y + noise)


def _gain(y: np.ndarray, rng: np.random.Generator, gain_db_min: float, gain_db_max: float) -> np.ndarray:
	gain_db = float(rng.uniform(gain_db_min, gain_db_max))
	factor = float(10 ** (gain_db / 20.0))
	return _clip(y * factor)


def _time_stretch(y: np.ndarray, rate: float) -> np.ndarray:
	try:
		import librosa
	except Exception:
		return y
	# librosa requires float
	y2 = librosa.effects.time_stretch(np.asarray(y, dtype=np.float32), rate=float(rate))
	return _clip(y2)


def _pitch_shift(y: np.ndarray, sr: int, n_steps: float) -> np.ndarray:
	try:
		import librosa
	except Exception:
		return y
	y2 = librosa.effects.pitch_shift(np.asarray(y, dtype=np.float32), sr=int(sr), n_steps=float(n_steps))
	return _clip(y2)


def augment_waveform(
	y: np.ndarray,
	sr: int,
	rng: np.random.Generator,
	cfg: Dict[str, Any],
) -> List[np.ndarray]:
	"""Generate augmented variants of a waveform.

	Returns a list of augmented waveforms (may be empty). The original waveform is
	NOT included.
	"""
	aug_cfg = (cfg or {}).get("augmentation", {}) if isinstance(cfg, dict) else {}
	enabled = bool(aug_cfg.get("enabled", True))
	if not enabled:
		return []

	n_aug = int(aug_cfg.get("n_aug_per_sample", 1))
	n_aug = max(0, min(n_aug, 8))
	if n_aug == 0:
		return []

	noise_cfg = aug_cfg.get("noise", {})
	stretch_cfg = aug_cfg.get("time_stretch", {})
	pitch_cfg = aug_cfg.get("pitch_shift", {})
	gain_cfg = aug_cfg.get("gain", {})

	snr_min = float(noise_cfg.get("snr_db_min", 10.0))
	snr_max = float(noise_cfg.get("snr_db_max", 30.0))
	stretch_min = float(stretch_cfg.get("rate_min", 0.9))
	stretch_max = float(stretch_cfg.get("rate_max", 1.1))
	pitch_min = float(pitch_cfg.get("steps_min", -1.0))
	pitch_max = float(pitch_cfg.get("steps_max", 1.0))
	gain_min = float(gain_cfg.get("gain_db_min", -3.0))
	gain_max = float(gain_cfg.get("gain_db_max", 3.0))

	min_len = int(float((cfg.get("audio", {}) if isinstance(cfg, dict) else {}).get("min_duration_s", 0.25)) * sr)
	min_len = max(min_len, int(0.1 * sr))

	y0 = _clip(np.asarray(y, dtype=np.float32))

	ops = ["noise", "stretch", "pitch", "gain"]
	out: List[np.ndarray] = []
	for _ in range(n_aug):
		op = str(rng.choice(ops))
		y_aug = y0
		try:
			if op == "noise":
				y_aug = _add_noise(y_aug, rng, snr_min, snr_max)
			elif op == "stretch":
				rate = float(rng.uniform(stretch_min, stretch_max))
				y_aug = _time_stretch(y_aug, rate=rate)
			elif op == "pitch":
				steps = float(rng.uniform(pitch_min, pitch_max))
				y_aug = _pitch_shift(y_aug, sr=sr, n_steps=steps)
			elif op == "gain":
				y_aug = _gain(y_aug, rng, gain_min, gain_max)
		except Exception:
			continue

		if y_aug is None or len(y_aug) < min_len:
			continue
		out.append(_clip(y_aug))

	return out

