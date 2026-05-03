#!/usr/bin/env python3
"""QFind v3 — Step 2: Extract features

Loads train/test metadata from data/raw/, extracts ~580 acoustic/prosodic features
per utterance in parallel, caches per-utterance features to avoid recomputation,
and writes a consolidated dataset artifact:

  - data/features/features.joblib

This step uses ONLY audio paths under 10gbdata/ (provided by metadata).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import joblib

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
	sys.path.insert(0, str(_REPO_ROOT))

from scripts.utils.audio_features import FeatureExtractionResult, extract_features_from_path


def load_config(config_path: Path) -> Dict[str, Any]:
	try:
		import yaml
	except Exception as e:
		raise RuntimeError("pyyaml is required. Install dependencies from requirements.txt") from e
	if not config_path.exists():
		raise FileNotFoundError(f"Config not found: {config_path}")
	with config_path.open("r", encoding="utf-8") as f:
		cfg = yaml.safe_load(f) or {}
	if not isinstance(cfg, dict):
		raise ValueError("Config YAML must be a mapping/dictionary")
	return cfg


def _schema_hash(cfg: Dict[str, Any]) -> str:
	"""Hash only the settings that affect feature values."""
	relevant = {
		"audio": cfg.get("audio", {}),
		"features": cfg.get("features", {}),
	}
	s = json.dumps(relevant, sort_keys=True, ensure_ascii=False).encode("utf-8")
	return hashlib.sha256(s).hexdigest()[:16]


def _cache_path(cache_dir: Path, utt_id: str) -> Path:
	# Make sure filename is safe
	safe = "".join(ch for ch in utt_id if ch.isalnum() or ch in ("_", "-"))
	return cache_dir / f"{safe}.joblib"


def _load_cache(cache_file: Path) -> Optional[Dict[str, Any]]:
	try:
		return joblib.load(cache_file)
	except Exception:
		return None


def _save_cache(cache_file: Path, payload: Dict[str, Any]) -> None:
	cache_file.parent.mkdir(parents=True, exist_ok=True)
	joblib.dump(payload, cache_file, compress=3)


def _extract_one(
	row: Dict[str, Any],
	cfg: Dict[str, Any],
	cache_dir: Path,
	schema_hash: str,
	force: bool,
) -> Dict[str, Any]:
	utt_id = str(row["utt_id"])
	audio_path = str(row["audio_path"])
	cache_file = _cache_path(cache_dir, utt_id)

	if not force and cache_file.exists():
		cached = _load_cache(cache_file)
		if cached and cached.get("schema_hash") == schema_hash:
			return {
				"utt_id": utt_id,
				"vector": cached.get("vector"),
				"names": cached.get("names"),
				"error": cached.get("error"),
				"audio_path": audio_path,
			}

	result: FeatureExtractionResult = extract_features_from_path(audio_path, cfg)
	payload = {
		"schema_hash": schema_hash,
		"vector": result.vector,
		"names": result.names,
		"error": result.error,
		"audio_path": audio_path,
	}
	_save_cache(cache_file, payload)
	return {
		"utt_id": utt_id,
		"vector": result.vector,
		"names": result.names,
		"error": result.error,
		"audio_path": audio_path,
	}


def _build_matrix(extractions: List[Dict[str, Any]]) -> Tuple[np.ndarray, List[str], List[str]]:
	if not extractions:
		raise ValueError("No extractions provided")
	# Choose first non-empty names
	names = None
	for e in extractions:
		if e.get("names") is not None and len(e.get("names")) > 1:
			names = e["names"]
			break
	if names is None:
		names = extractions[0]["names"]
	vectors = []
	ids = []
	for e in extractions:
		v = np.asarray(e["vector"], dtype=np.float32)
		if v.ndim != 1 or v.size != len(names):
			# Pad/truncate to schema if possible
			vv = np.full((len(names),), np.nan, dtype=np.float32)
			n = min(v.size, vv.size)
			vv[:n] = v[:n]
			v = vv
		vectors.append(v)
		ids.append(str(e["utt_id"]))
	X = np.vstack(vectors).astype(np.float32)
	return X, list(names), ids


def main() -> int:
	parser = argparse.ArgumentParser(description="QFind v3: extract acoustic/prosodic features")
	parser.add_argument(
		"--config",
		type=str,
		default="configs/experiment_config.yaml",
		help="Path to experiment_config.yaml",
	)
	parser.add_argument("--workers", type=int, default=4, help="Parallel workers")
	parser.add_argument("--limit", type=int, default=0, help="Optional per-split limit for quick runs")
	parser.add_argument("--force", action="store_true", help="Recompute features even if cache exists")
	args = parser.parse_args()

	cfg = load_config(Path(args.config))
	paths = cfg.get("paths", {})
	metadata_dir = Path(paths.get("metadata_dir", "data/raw")).expanduser()
	features_dir = Path(paths.get("features_dir", "data/features")).expanduser()
	cache_dir = Path(paths.get("cache_dir", str(features_dir / "cache"))).expanduser()
	features_dir.mkdir(parents=True, exist_ok=True)
	cache_dir.mkdir(parents=True, exist_ok=True)

	train_meta_path = metadata_dir / "train_metadata.csv"
	test_meta_path = metadata_dir / "test_metadata.csv"
	if not train_meta_path.exists() or not test_meta_path.exists():
		print(
			"ERROR: Missing train/test metadata. Run step 1 first:\n"
			"  python scripts/01_organize_data.py --config configs/experiment_config.yaml"
		)
		return 2

	train_df = pd.read_csv(train_meta_path)
	test_df = pd.read_csv(test_meta_path)
	if args.limit and args.limit > 0:
		train_df = train_df.head(int(args.limit)).copy()
		test_df = test_df.head(int(args.limit)).copy()
		print(f"Limiting to {len(train_df)} train and {len(test_df)} test utterances")

	for col in ("utt_id", "speaker_id", "audio_path", "label"):
		if col not in train_df.columns or col not in test_df.columns:
			print(f"ERROR: Metadata missing required column '{col}'. Re-run step 1.")
			return 2

	schema_hash = _schema_hash(cfg)
	print(f"Feature schema hash: {schema_hash}")

	def run_split(df: pd.DataFrame, split_name: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str], List[str], List[str]]:
		rows = df.to_dict(orient="records")
		if not rows:
			raise ValueError(f"No rows in {split_name} split")

		print(f"\nExtracting {split_name} features: {len(rows)} files (workers={args.workers})")
		extracted: List[Dict[str, Any]] = []
		errors = 0

		from joblib import Parallel, delayed

		extracted = Parallel(n_jobs=int(args.workers), prefer="processes")(
			delayed(_extract_one)(row, cfg, cache_dir, schema_hash, bool(args.force)) for row in rows
		)
		for e in extracted:
			if e.get("error"):
				errors += 1
		if errors:
			print(f"WARNING: {errors} / {len(extracted)} files had extraction errors (filled with NaNs)")

		X, feature_names, utt_ids = _build_matrix(extracted)
		y = df["label"].to_numpy(dtype=np.int64)
		groups = df["speaker_id"].astype(str).to_numpy()
		audio_paths = df["audio_path"].astype(str).to_list()
		return X, y, groups, feature_names, utt_ids, audio_paths

	X_train, y_train, groups_train, feature_names, train_ids, train_paths = run_split(train_df, "train")
	X_test, y_test, groups_test, feature_names2, test_ids, test_paths = run_split(test_df, "test")
	if feature_names2 != feature_names:
		print("WARNING: Feature names mismatch between splits; using train feature order")

	out_path = features_dir / "features.joblib"
	payload = {
		"X_train": X_train,
		"y_train": y_train,
		"groups_train": groups_train,
		"utt_ids_train": train_ids,
		"audio_paths_train": train_paths,
		"X_test": X_test,
		"y_test": y_test,
		"groups_test": groups_test,
		"utt_ids_test": test_ids,
		"audio_paths_test": test_paths,
		"feature_names": feature_names,
		"schema_hash": schema_hash,
		"config": cfg,
	}
	joblib.dump(payload, out_path, compress=3)
	print(f"\nWrote consolidated features: {out_path}")
	print(f"Train matrix: {X_train.shape}, Test matrix: {X_test.shape}")
	return 0


if __name__ == "__main__":
	raise SystemExit(main())

