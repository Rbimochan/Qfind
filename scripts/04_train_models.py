#!/usr/bin/env python3
"""QFind v3 — Step 4: Train classical ML models (speaker-safe)

Loads data/features/features.joblib and performs a configurable sweep across:
  - Classical classifiers: LogisticRegression, RandomForest, SVM-RBF, XGBoost, LightGBM
  - Feature selection levels (k)
  - Imbalance strategies (none, class_weight, SMOTE, BorderlineSMOTE, threshold_calibration, augmentation)

Uses speaker-grouped cross-validation (StratifiedGroupKFold when available) to
avoid leakage.

Outputs:
  - results/sweep_results.csv
  - models/qfind_v3_model.pkl
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
	sys.path.insert(0, str(_REPO_ROOT))

from scripts.utils.audio_features import load_audio, extract_features
from scripts.utils.augmentation import augment_waveform


def load_config(config_path: Path) -> Dict[str, Any]:
	try:
		import yaml
	except Exception as e:
		raise RuntimeError("pyyaml is required. Install dependencies from requirements.txt") from e
	with config_path.open("r", encoding="utf-8") as f:
		cfg = yaml.safe_load(f) or {}
	if not isinstance(cfg, dict):
		raise ValueError("Config YAML must be a mapping/dictionary")
	return cfg


def _ensure_dir(p: Path) -> None:
	p.mkdir(parents=True, exist_ok=True)


def _now_id() -> str:
	return time.strftime("%Y%m%d_%H%M%S")


def _best_threshold_f1(y_true: np.ndarray, p_pos: np.ndarray) -> Tuple[float, float]:
	from sklearn.metrics import f1_score

	y_true = np.asarray(y_true)
	p_pos = np.asarray(p_pos)
	# Consider thresholds at unique probabilities for speed
	thresholds = np.unique(np.clip(p_pos[np.isfinite(p_pos)], 0.0, 1.0))
	if thresholds.size == 0:
		return 0.5, float("nan")
	# Add boundaries
	thresholds = np.unique(np.concatenate([[0.5], thresholds]))
	best_t = 0.5
	best_f1 = -1.0
	for t in thresholds:
		y_pred = (p_pos >= t).astype(int)
		f1 = f1_score(y_true, y_pred, zero_division=0)
		if f1 > best_f1:
			best_f1 = float(f1)
			best_t = float(t)
	return best_t, best_f1


def _metrics(y_true: np.ndarray, p_pos: np.ndarray, threshold: float) -> Dict[str, float]:
	from sklearn.metrics import (
		average_precision_score,
		f1_score,
		precision_score,
		recall_score,
		roc_auc_score,
	)

	y_true = np.asarray(y_true)
	p_pos = np.asarray(p_pos)
	y_pred = (p_pos >= float(threshold)).astype(int)
	out: Dict[str, float] = {}
	out["f1"] = float(f1_score(y_true, y_pred, zero_division=0))
	out["precision"] = float(precision_score(y_true, y_pred, zero_division=0))
	out["recall"] = float(recall_score(y_true, y_pred, zero_division=0))
	try:
		out["roc_auc"] = float(roc_auc_score(y_true, p_pos))
	except Exception:
		out["roc_auc"] = float("nan")
	try:
		out["pr_auc"] = float(average_precision_score(y_true, p_pos))
	except Exception:
		out["pr_auc"] = float("nan")
	return out


def _schema_hash(cfg: Dict[str, Any]) -> str:
	relevant = {
		"audio": cfg.get("audio", {}),
		"features": cfg.get("features", {}),
	}
	s = json.dumps(relevant, sort_keys=True, ensure_ascii=False).encode("utf-8")
	return hashlib.sha256(s).hexdigest()[:16]


def _make_cv(cfg: Dict[str, Any]):
	from sklearn.model_selection import GroupKFold

	folds = int(cfg.get("training", {}).get("cv_folds", 5))
	folds = max(2, min(folds, 10))
	try:
		from sklearn.model_selection import StratifiedGroupKFold

		return StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=int(cfg.get("split", {}).get("seed", 42)))
	except Exception:
		print("WARNING: StratifiedGroupKFold unavailable; falling back to GroupKFold (no stratification)")
		return GroupKFold(n_splits=folds)


def _build_preprocess(cfg: Dict[str, Any], *, k: str | int, scale: bool):
	from sklearn.impute import SimpleImputer
	from sklearn.pipeline import Pipeline
	from sklearn.preprocessing import StandardScaler
	from sklearn.feature_selection import SelectKBest, mutual_info_classif

	steps: List[Tuple[str, Any]] = []
	steps.append(("imputer", SimpleImputer(strategy="median")))
	if scale:
		steps.append(("scaler", StandardScaler()))
	if k != "all":
		steps.append(("select", SelectKBest(score_func=mutual_info_classif, k=int(k))))
	return Pipeline(steps)


def _make_model(model_name: str, params: Dict[str, Any], *, class_weight: Optional[str], scale_pos_weight: Optional[float]):
	model_name = str(model_name)
	if model_name == "logreg":
		from sklearn.linear_model import LogisticRegression

		return LogisticRegression(
			max_iter=int(params.get("max_iter", 2000)),
			C=float(params.get("C", 1.0)),
			solver=str(params.get("solver", "liblinear")),
			class_weight=("balanced" if class_weight else None),
		)
	if model_name == "svm_rbf":
		from sklearn.svm import SVC

		return SVC(
			C=float(params.get("C", 1.0)),
			gamma=str(params.get("gamma", "scale")),
			probability=True,
			class_weight=("balanced" if class_weight else None),
		)
	if model_name == "rf":
		from sklearn.ensemble import RandomForestClassifier

		cw = None
		if class_weight:
			cw = "balanced_subsample"
		return RandomForestClassifier(
			n_estimators=int(params.get("n_estimators", 400)),
			max_depth=params.get("max_depth", None),
			min_samples_split=int(params.get("min_samples_split", 2)),
			random_state=int(params.get("seed", 42)),
			n_jobs=-1,
			class_weight=cw,
		)
	if model_name == "xgb":
		import xgboost as xgb

		spw = scale_pos_weight if scale_pos_weight is not None else float(params.get("scale_pos_weight", 1.0))
		return xgb.XGBClassifier(
			n_estimators=int(params.get("n_estimators", 600)),
			max_depth=int(params.get("max_depth", 6)),
			learning_rate=float(params.get("learning_rate", 0.05)),
			subsample=float(params.get("subsample", 0.9)),
			colsample_bytree=float(params.get("colsample_bytree", 0.9)),
			reg_lambda=float(params.get("reg_lambda", 1.0)),
			objective="binary:logistic",
			eval_metric="logloss",
			random_state=int(params.get("seed", 42)),
			n_jobs=-1,
			scale_pos_weight=float(spw),
		)
	if model_name == "lgbm":
		import lightgbm as lgb

		spw = scale_pos_weight if scale_pos_weight is not None else float(params.get("scale_pos_weight", 1.0))
		return lgb.LGBMClassifier(
			n_estimators=int(params.get("n_estimators", 800)),
			learning_rate=float(params.get("learning_rate", 0.05)),
			num_leaves=int(params.get("num_leaves", 31)),
			subsample=float(params.get("subsample", 0.9)),
			colsample_bytree=float(params.get("colsample_bytree", 0.9)),
			reg_lambda=float(params.get("reg_lambda", 0.0)),
			random_state=int(params.get("seed", 42)),
			n_jobs=-1,
			class_weight=None,
			scale_pos_weight=float(spw),
		)
	raise ValueError(f"Unknown model_name: {model_name}")


def _param_grid(cfg: Dict[str, Any], model_name: str) -> List[Dict[str, Any]]:
	from sklearn.model_selection import ParameterGrid

	grids = cfg.get("training", {}).get("param_grids", {})
	grid = grids.get(model_name, {})
	if not grid:
		return [{}]
	return list(ParameterGrid(grid))


def _needs_scaling(model_name: str) -> bool:
	return model_name in {"logreg", "svm_rbf"}


def _predict_proba(model, X: np.ndarray) -> np.ndarray:
	p = model.predict_proba(X)
	if p.ndim != 2 or p.shape[1] < 2:
		raise ValueError("predict_proba did not return 2 columns")
	return p[:, 1]


def _augment_fold(
	X_fold: np.ndarray,
	y_fold: np.ndarray,
	audio_paths_fold: List[str],
	cfg: Dict[str, Any],
	rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
	"""Augment minority samples within a fold.

	This is expensive; we cap total augmented samples.
	"""
	aug_cfg = cfg.get("augmentation", {})
	if not bool(aug_cfg.get("enabled", True)):
		return X_fold, y_fold

	n_aug_per = int(aug_cfg.get("n_aug_per_sample", 1))
	cap = int(aug_cfg.get("max_aug_samples", 2000))
	if n_aug_per <= 0 or cap <= 0:
		return X_fold, y_fold

	# Identify minority class
	pos = int(np.sum(y_fold == 1))
	neg = int(np.sum(y_fold == 0))
	minority_label = 1 if pos < neg else 0
	idx_min = np.where(y_fold == minority_label)[0]
	if idx_min.size == 0:
		return X_fold, y_fold

	new_vecs: List[np.ndarray] = []
	new_labels: List[int] = []

	audio_cfg = cfg.get("audio", {})
	sr = int(audio_cfg.get("sr", 16000))
	mono = bool(audio_cfg.get("mono", True))
	min_duration_s = float(audio_cfg.get("min_duration_s", 0.25))

	# Cap number of base items
	max_bases = max(1, int(cap / max(1, n_aug_per)))
	if idx_min.size > max_bases:
		idx_min = rng.choice(idx_min, size=max_bases, replace=False)

	for i in idx_min:
		ap = audio_paths_fold[int(i)]
		try:
			y_wav, sr_loaded = load_audio(ap, sr=sr, mono=mono, min_duration_s=min_duration_s)
			augs = augment_waveform(y_wav, sr_loaded, rng, cfg)
			if not augs:
				continue
			for y_aug in augs[:n_aug_per]:
				vec, _ = extract_features(y_aug, sr_loaded, cfg)
				new_vecs.append(vec)
				new_labels.append(int(minority_label))
		except Exception:
			continue

		if len(new_vecs) >= cap:
			break

	if not new_vecs:
		return X_fold, y_fold

	X_aug = np.vstack(new_vecs).astype(np.float32)
	y_aug = np.asarray(new_labels, dtype=np.int64)
	X_out = np.vstack([X_fold, X_aug]).astype(np.float32)
	y_out = np.concatenate([y_fold, y_aug]).astype(np.int64)
	return X_out, y_out


def main() -> int:
	parser = argparse.ArgumentParser(description="QFind v3: train classical ML models with group CV")
	parser.add_argument(
		"--config",
		type=str,
		default="configs/experiment_config.yaml",
		help="Path to experiment_config.yaml",
	)
	parser.add_argument("--limit", type=int, default=0, help="Optional limit of training rows (debug)")
	args = parser.parse_args()

	cfg = load_config(Path(args.config))
	paths = cfg.get("paths", {})
	features_path = Path(paths.get("features_dir", "data/features")).expanduser() / "features.joblib"
	results_dir = Path(paths.get("results_dir", "results")).expanduser()
	models_dir = Path(paths.get("models_dir", "models")).expanduser()
	_ensure_dir(results_dir)
	_ensure_dir(models_dir)

	if not features_path.exists():
		print(
			"ERROR: Missing data/features/features.joblib. Run:\n"
			"  python scripts/02_extract_features.py --config configs/experiment_config.yaml"
		)
		return 2

	data = joblib.load(features_path)
	X = np.asarray(data["X_train"], dtype=np.float32)
	y = np.asarray(data["y_train"], dtype=np.int64)
	groups = np.asarray(data["groups_train"], dtype=str)
	feature_names = list(data["feature_names"])
	audio_paths = list(data.get("audio_paths_train", []))
	if not audio_paths or len(audio_paths) != len(y):
		audio_paths = [""] * len(y)

	if args.limit and args.limit > 0:
		n = int(args.limit)
		X = X[:n]
		y = y[:n]
		groups = groups[:n]
		audio_paths = audio_paths[:n]
		print(f"Limiting training to {n} rows (debug)")

	if len(np.unique(y)) < 2:
		print("ERROR: Training data contains only one class. Re-run labeling step.")
		return 2

	seed = int(cfg.get("split", {}).get("seed", 42))
	rng = np.random.default_rng(seed)

	model_list = list(cfg.get("training", {}).get("models", ["logreg", "rf", "svm_rbf", "xgb", "lgbm"]))
	k_list = list(cfg.get("training", {}).get("feature_select_k", [50, 100, 150, 200, 300, "all"]))
	imbalance_list = list(
		cfg.get("training", {}).get(
			"imbalance_strategies",
			["none", "class_weight", "smote", "borderline_smote", "threshold_calibration", "augmentation"],
		)
	)
	primary_metric = str(cfg.get("training", {}).get("primary_metric", "f1")).lower()

	cv = _make_cv(cfg)

	out_csv = results_dir / "sweep_results.csv"
	write_header = not out_csv.exists()
	with out_csv.open("a", newline="", encoding="utf-8") as f:
		writer = csv.DictWriter(
			f,
			fieldnames=[
				"run_id",
				"model",
				"k",
				"imbalance",
				"params",
				"threshold",
				"f1",
				"precision",
				"recall",
				"roc_auc",
				"pr_auc",
			],
		)
		if write_header:
			writer.writeheader()

		best = None
		best_key: Tuple[float, float] = (-1e9, -1e9)

		print(f"Sweep: models={model_list}, k={k_list}, imbalance={imbalance_list}")
		run_id_prefix = _now_id()

		for model_name in model_list:
			for k in k_list:
				for imb in imbalance_list:
					for params in _param_grid(cfg, model_name):
						run_id = f"{run_id_prefix}_{model_name}_{k}_{imb}_{hashlib.md5(json.dumps(params, sort_keys=True).encode()).hexdigest()[:6]}"
						print(f"\n[{run_id}] Training...")

						# Determine imbalance settings
						class_weight = (imb == "class_weight")
						do_smote = (imb == "smote")
						do_bsmote = (imb == "borderline_smote")
						do_thresh = (imb == "threshold_calibration")
						do_aug = (imb == "augmentation")

						pos = float(np.sum(y == 1))
						neg = float(np.sum(y == 0))
						scale_pos_weight = (neg / pos) if (class_weight and pos > 0) else None

						oof = np.full((len(y),), np.nan, dtype=np.float32)

						# Fold loop
						ok_folds = 0
						for fold_i, (tr_idx, va_idx) in enumerate(cv.split(X, y, groups=groups), start=1):
							X_tr, y_tr = X[tr_idx], y[tr_idx]
							X_va, y_va = X[va_idx], y[va_idx]
							audio_tr = [audio_paths[i] for i in tr_idx]

							if do_aug:
								X_tr, y_tr = _augment_fold(X_tr, y_tr, audio_tr, cfg, rng)

							scale = _needs_scaling(model_name)
							preprocess = _build_preprocess(cfg, k=k, scale=scale)
							model = _make_model(model_name, params, class_weight=("balanced" if class_weight else None), scale_pos_weight=scale_pos_weight)

							# Handle SMOTE pipelines inside folds
							if do_smote or do_bsmote:
								from imblearn.pipeline import Pipeline as ImbPipeline
								from imblearn.over_sampling import SMOTE, BorderlineSMOTE

								resampler = SMOTE(random_state=seed) if do_smote else BorderlineSMOTE(random_state=seed)
								pipe = ImbPipeline(
									steps=[
										("pre", preprocess),
										("resample", resampler),
										("model", model),
									]
								)
							else:
								from sklearn.pipeline import Pipeline

								pipe = Pipeline(steps=[("pre", preprocess), ("model", model)])

							try:
								pipe.fit(X_tr, y_tr)
								p = _predict_proba(pipe, X_va)
								oof[va_idx] = p.astype(np.float32)
								ok_folds += 1
							except Exception as e:
								print(f"WARNING: fold {fold_i} failed: {e}")
								continue

						if ok_folds < 2:
							print("WARNING: Too many fold failures; skipping run")
							continue

						valid = np.isfinite(oof)
						y_true = y[valid]
						p_pos = oof[valid]

						thr = 0.5
						if do_thresh:
							thr, _ = _best_threshold_f1(y_true, p_pos)
						else:
							# Still compute a suggested threshold for reporting
							thr_suggested, f1_suggested = _best_threshold_f1(y_true, p_pos)
							# Keep 0.5 for non-calibration strategies
							_ = thr_suggested

						m = _metrics(y_true, p_pos, thr)
						row = {
							"run_id": run_id,
							"model": model_name,
							"k": k,
							"imbalance": imb,
							"params": json.dumps(params, sort_keys=True),
							"threshold": thr,
							**m,
						}
						writer.writerow(row)
						f.flush()

						score = float(m.get(primary_metric, np.nan))
						if not np.isfinite(score):
							score = -1e9
						# tie-break with ROC-AUC
						tie = float(m.get("roc_auc", -1.0)) if np.isfinite(m.get("roc_auc", np.nan)) else -1.0
						key = (score, tie)
						if best is None or key > best_key:
							best_key = key
							best = {
								"run_id": run_id,
								"model": model_name,
								"k": k,
								"imbalance": imb,
								"params": params,
								"threshold": float(thr),
								"metrics": m,
							}

		if best is None:
			print("ERROR: No successful training runs; check logs for failures.")
			return 2

	print("\nBest run:")
	print(best)

	# Retrain best model on full training split
	model_name = best["model"]
	k = best["k"]
	imb = best["imbalance"]
	params = best["params"]
	threshold = float(best["threshold"])

	class_weight = (imb == "class_weight")
	do_smote = (imb == "smote")
	do_bsmote = (imb == "borderline_smote")
	do_aug = (imb == "augmentation")

	pos = float(np.sum(y == 1))
	neg = float(np.sum(y == 0))
	scale_pos_weight = (neg / pos) if (class_weight and pos > 0) else None

	X_fit, y_fit = X, y
	if do_aug:
		# Use all training audio paths
		X_fit, y_fit = _augment_fold(X_fit, y_fit, audio_paths, cfg, rng)
		print(f"Augmentation strategy added rows: {X_fit.shape[0]} total")

	scale = _needs_scaling(model_name)
	preprocess = _build_preprocess(cfg, k=k, scale=scale)
	model = _make_model(model_name, params, class_weight=("balanced" if class_weight else None), scale_pos_weight=scale_pos_weight)

	if do_smote or do_bsmote:
		from imblearn.pipeline import Pipeline as ImbPipeline
		from imblearn.over_sampling import SMOTE, BorderlineSMOTE

		resampler = SMOTE(random_state=seed) if do_smote else BorderlineSMOTE(random_state=seed)
		pipeline = ImbPipeline(steps=[("pre", preprocess), ("resample", resampler), ("model", model)])
	else:
		from sklearn.pipeline import Pipeline

		pipeline = Pipeline(steps=[("pre", preprocess), ("model", model)])

	pipeline.fit(X_fit, y_fit)

	artifact = {
		"pipeline": pipeline,
		"feature_names": feature_names,
		"classes": [0, 1],
		"optimal_threshold": threshold,
		"best_run": best,
		"schema_hash": data.get("schema_hash"),
		"config": cfg,
	}

	out_model = models_dir / "qfind_v3_model.pkl"
	joblib.dump(artifact, out_model, compress=3)
	print(f"\nSaved best model: {out_model}")
	return 0


if __name__ == "__main__":
	raise SystemExit(main())

