#!/usr/bin/env python3
"""QFind v3 — Step 1: Organize data

Scans the OpenSLR-style dataset under 10gbdata/, parses utt_spk_text.tsv files,
maps utterance IDs to sharded audio paths, derives question labels from transcripts,
and creates a speaker-grouped train/test split.

Outputs:
  - data/raw/metadata.csv
  - data/raw/train_metadata.csv
  - data/raw/test_metadata.csv

This script uses ONLY 10gbdata/ as the raw audio source.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd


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


def _print_header(msg: str) -> None:
	print(f"\n=== {msg} ===")


def find_utt_spk_text_files(dataset_root: Path) -> List[Path]:
	return sorted(dataset_root.glob("**/utt_spk_text.tsv"))


def parse_utt_spk_text(tsv_path: Path) -> pd.DataFrame:
	rows: List[Tuple[str, str, str]] = []
	with tsv_path.open("r", encoding="utf-8", errors="replace") as f:
		for line in f:
			line = line.strip("\n")
			if not line.strip():
				continue
			parts = line.split("\t", 2)
			if len(parts) < 3:
				continue
			utt_id, spk_id, text = parts[0].strip(), parts[1].strip(), parts[2].strip()
			if not utt_id:
				continue
			rows.append((utt_id, spk_id, text))
	df = pd.DataFrame(rows, columns=["utt_id", "speaker_id", "transcript"])
	return df


def _normalize_text(text: str) -> str:
	return " ".join((text or "").strip().split())


def derive_label_from_transcript(text: str, markers: List[str]) -> Tuple[int, str]:
	"""Return (label, rule) where label=1 means question."""
	t = _normalize_text(text)
	if not t:
		return 0, "empty"

	# Punctuation endings
	endings = ("?", "؟", "？")
	if t.endswith(endings):
		return 1, "punct"

	# Sometimes punctuation appears with whitespace or danda.
	stripped = t.rstrip(" ।!।…")
	if stripped.endswith(endings):
		return 1, "punct"

	# Marker tokens anywhere (very weak label; configurable).
	for m in markers:
		if m and m in t:
			return 1, "marker"
	return 0, "default"


def _maybe_dir_label(dataset_root: Path, audio_path: Path) -> Optional[int]:
	"""Directory-based label if dataset_root/questions|nonquestions exists.

	If present, questions override nonquestions.
	"""
	q_dir = dataset_root / "questions"
	nq_dir = dataset_root / "nonquestions"
	if not q_dir.exists() and not nq_dir.exists():
		return None
	try:
		rel = audio_path.resolve().relative_to(dataset_root.resolve())
	except Exception:
		return None
	parts = set(rel.parts)
	if "questions" in parts:
		return 1
	if "nonquestions" in parts:
		return 0
	return None


def map_audio_path_fast(corpus_root: Path, utt_id: str) -> Optional[Path]:
	"""OpenSLR shard rule: corpus_root/data/<utt_id[:2]>/<utt_id>.flac"""
	shard = utt_id[:2]
	p = corpus_root / "data" / shard / f"{utt_id}.flac"
	return p if p.exists() else None


def map_audio_path_across_corpora(corpus_roots: List[Path], utt_id: str) -> Optional[Path]:
	"""Try mapping an utt_id across multiple corpora.

	Some corpora in 10gbdata/ ship duplicated utt_spk_text.tsv, while the audio
	shards are partitioned across directories (asr_nepali, asr_nepali 2, ...).
	"""
	for cr in corpus_roots:
		p = map_audio_path_fast(cr, utt_id)
		if p is not None:
			return p
	# Fallback: try within the shard folder first for each corpus
	for cr in corpus_roots:
		p = map_audio_path_fallback(cr, utt_id)
		if p is not None:
			return p
	return None


def map_audio_path_fallback(corpus_root: Path, utt_id: str) -> Optional[Path]:
	"""Fallback search within corpus_root/data for any extension."""
	data_root = corpus_root / "data"
	if not data_root.exists():
		return None
	# Limit scope: first try shard folder
	shard = utt_id[:2]
	shard_dir = data_root / shard
	if shard_dir.exists():
		for ext in (".flac", ".wav", ".mp3", ".ogg", ".m4a"):
			p = shard_dir / f"{utt_id}{ext}"
			if p.exists():
				return p
	# Last resort: rglob (can be expensive) but constrained to one utterance
	for p in data_root.rglob(f"{utt_id}.*"):
		if p.suffix.lower() in {".flac", ".wav", ".mp3", ".ogg", ".m4a"}:
			return p
	return None


def speaker_grouped_split(
	df: pd.DataFrame,
	*,
	test_size: float,
	seed: int,
	max_tries: int = 200,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
	"""Group split with best-effort label balance and both classes in each split."""
	from sklearn.model_selection import GroupShuffleSplit

	y = df["label"].to_numpy()
	groups = df["speaker_id"].astype(str).to_numpy()
	gss = GroupShuffleSplit(n_splits=max_tries, test_size=test_size, random_state=seed)

	target_rate = float(np.mean(y)) if y.size else 0.0
	best = None
	best_score = float("inf")

	for train_idx, test_idx in gss.split(np.zeros(len(df)), y, groups=groups):
		y_tr = y[train_idx]
		y_te = y[test_idx]
		# Require both classes if possible
		if len(np.unique(y_tr)) < 2 or len(np.unique(y_te)) < 2:
			continue
		score = abs(float(np.mean(y_te)) - target_rate) + abs(float(np.mean(y_tr)) - target_rate)
		if score < best_score:
			best_score = score
			best = (train_idx, test_idx)
			if best_score < 0.01:
				break

	if best is None:
		# Fall back to the first split (may be imbalanced)
		train_idx, test_idx = next(iter(gss.split(np.zeros(len(df)), y, groups=groups)))
		print(
			"WARNING: Could not find a balanced group split with both classes in train/test. "
			"Proceeding with a best-effort split; metrics may be unstable."
		)
		return df.iloc[train_idx].copy(), df.iloc[test_idx].copy()

	train_idx, test_idx = best
	return df.iloc[train_idx].copy(), df.iloc[test_idx].copy()


def main() -> int:
	parser = argparse.ArgumentParser(description="QFind v3: organize OpenSLR-style audio dataset")
	parser.add_argument(
		"--config",
		type=str,
		default="configs/experiment_config.yaml",
		help="Path to experiment_config.yaml",
	)
	parser.add_argument(
		"--limit",
		type=int,
		default=0,
		help="Optional limit on number of utterances (for quick debugging)",
	)
	args = parser.parse_args()

	cfg = load_config(Path(args.config))
	paths = cfg.get("paths", {})
	dataset_root = Path(paths.get("dataset_root", "10gbdata")).expanduser()
	metadata_dir = Path(paths.get("metadata_dir", "data/raw")).expanduser()
	metadata_dir.mkdir(parents=True, exist_ok=True)

	if not dataset_root.exists():
		print(
			f"ERROR: dataset_root not found: {dataset_root}\n"
			"Expected OpenSLR-style data under 10gbdata/. "
			"Make sure the dataset is present before running this step."
		)
		return 2

	label_cfg = cfg.get("labels", {})
	markers = list(label_cfg.get("question_markers", []))
	test_size = float(cfg.get("split", {}).get("test_size", 0.2))
	seed = int(cfg.get("split", {}).get("seed", 42))

	_print_header("Scanning transcripts")
	tsv_files = find_utt_spk_text_files(dataset_root)
	if not tsv_files:
		print(
			f"ERROR: No utt_spk_text.tsv found under {dataset_root}.\n"
			"This pipeline expects OpenSLR-style corpora with utt_spk_text.tsv."
		)
		return 2

	print(f"Found {len(tsv_files)} transcript TSV files")

	all_rows: List[pd.DataFrame] = []
	corpus_root_set = set()
	for tsv in tsv_files:
		corpus_root_set.add(tsv.parent)
		df = parse_utt_spk_text(tsv)
		if df.empty:
			continue
		df["source_corpus"] = str(tsv.parent.name)
		df["corpus_root"] = str(tsv.parent)
		all_rows.append(df)
	corpus_roots_all = [Path(p) for p in sorted({str(p) for p in corpus_root_set})]

	if not all_rows:
		print("ERROR: Transcript TSVs were found, but none contained valid rows.")
		return 2

	meta = pd.concat(all_rows, ignore_index=True)
	# Many corpora include duplicated utt_spk_text.tsv. Deduplicate early so --limit
	# behaves as "unique utterances" rather than "first N duplicated rows".
	before = len(meta)
	meta = meta.drop_duplicates(subset=["utt_id"], keep="first").copy()
	if len(meta) != before:
		print(f"Deduplicated utterances by utt_id: {before} -> {len(meta)}")

	if args.limit and args.limit > 0:
		limit = int(args.limit)
		if len(meta) > limit:
			meta = meta.sample(n=limit, random_state=seed).copy()
			print(f"Sampling {len(meta)} utterances (random, seed={seed})")
		else:
			print(f"Using all {len(meta)} utterances (below limit)")

	_print_header("Mapping utt_id to audio paths")
	print(f"Searching audio across {len(corpus_roots_all)} corpora")
	audio_paths: List[Optional[str]] = []
	missing = 0
	for _, row in meta.iterrows():
		utt_id = str(row["utt_id"])
		p = map_audio_path_across_corpora(corpus_roots_all, utt_id)
		if p is None:
			missing += 1
			audio_paths.append(None)
		else:
			audio_paths.append(str(p))

	meta["audio_path"] = audio_paths
	if missing:
		print(f"WARNING: {missing} / {len(meta)} utterances had no audio file found")
	meta = meta.dropna(subset=["audio_path"]).copy()
	if meta.empty:
		print(
			"ERROR: No audio files could be mapped from transcripts.\n"
			"Expected audio at <corpus>/data/<utt_id[:2]>/<utt_id>.flac under 10gbdata/."
		)
		return 2

	_print_header("Deriving labels")
	labels: List[int] = []
	label_rules: List[str] = []
	prefer_dir = bool(label_cfg.get("prefer_dir_labels", True))

	for _, row in meta.iterrows():
		ap = Path(str(row["audio_path"]))
		label: Optional[int] = None
		rule = ""
		if prefer_dir:
			label = _maybe_dir_label(dataset_root, ap)
			if label is not None:
				rule = "dir"
		if label is None:
			label, rule = derive_label_from_transcript(str(row["transcript"]), markers)
		labels.append(int(label))
		label_rules.append(rule)

	meta["label"] = labels
	meta["label_rule"] = label_rules

	counts = meta["label"].value_counts().to_dict()
	print(f"Label counts: {counts} (1=question, 0=non-question)")
	if len(counts) < 2:
		print(
			"ERROR: Only one class found after labeling.\n"
			"Adjust the transcript labeling heuristic (labels.question_markers / punctuation rules) "
			"or verify transcripts contain question marks/markers."
		)
		return 2

	# Speaker-grouped split
	_print_header("Creating speaker-grouped train/test split")
	meta["speaker_id"] = meta["speaker_id"].astype(str)
	train_df, test_df = speaker_grouped_split(meta, test_size=test_size, seed=seed)
	print(
		f"Train: {len(train_df)} utts, {train_df['speaker_id'].nunique()} speakers, "
		f"pos_rate={train_df['label'].mean():.3f}"
	)
	print(
		f"Test:  {len(test_df)} utts, {test_df['speaker_id'].nunique()} speakers, "
		f"pos_rate={test_df['label'].mean():.3f}"
	)

	# Save
	meta_out = metadata_dir / "metadata.csv"
	train_out = metadata_dir / "train_metadata.csv"
	test_out = metadata_dir / "test_metadata.csv"
	meta.to_csv(meta_out, index=False)
	train_df.to_csv(train_out, index=False)
	test_df.to_csv(test_out, index=False)
	print(f"Wrote: {meta_out}")
	print(f"Wrote: {train_out}")
	print(f"Wrote: {test_out}")

	return 0


if __name__ == "__main__":
	raise SystemExit(main())

