#!/usr/bin/env python3
"""QFind v3 — Step 5: Evaluate best model on holdout test set.

Loads:
  - models/qfind_v3_model.pkl
  - data/features/features.joblib

Computes:
  - F1, ROC-AUC, PR-AUC
Generates:
  - Confusion matrix plot
  - ROC curve plot

Writes:
  - results/v3_eval_summary.json
  - plots/v3_eval/*.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np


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


def main() -> int:
	parser = argparse.ArgumentParser(description="QFind v3: evaluate best model on holdout")
	parser.add_argument(
		"--config",
		type=str,
		default="configs/experiment_config.yaml",
		help="Path to experiment_config.yaml",
	)
	args = parser.parse_args()

	cfg = load_config(Path(args.config))
	paths = cfg.get("paths", {})
	features_path = Path(paths.get("features_dir", "data/features")).expanduser() / "features.joblib"
	model_path = Path(paths.get("models_dir", "models")).expanduser() / "qfind_v3_model.pkl"
	results_dir = Path(paths.get("results_dir", "results")).expanduser()
	plots_dir = Path(paths.get("plots_dir", "plots")).expanduser() / "v3_eval"
	results_dir.mkdir(parents=True, exist_ok=True)
	plots_dir.mkdir(parents=True, exist_ok=True)

	if not features_path.exists():
		print(
			"ERROR: Missing data/features/features.joblib. Run:\n"
			"  python scripts/02_extract_features.py --config configs/experiment_config.yaml"
		)
		return 2
	if not model_path.exists():
		print(
			"ERROR: Missing models/qfind_v3_model.pkl. Run:\n"
			"  python scripts/04_train_models.py --config configs/experiment_config.yaml"
		)
		return 2

	data = joblib.load(features_path)
	artifact = joblib.load(model_path)
	pipeline = artifact["pipeline"]
	threshold = float(artifact.get("optimal_threshold", 0.5))

	X_test = np.asarray(data["X_test"], dtype=np.float32)
	y_test = np.asarray(data["y_test"], dtype=np.int64)
	if len(np.unique(y_test)) < 2:
		print("WARNING: Holdout test set has a single class; ROC/PR may be undefined")

	p_pos = pipeline.predict_proba(X_test)[:, 1]
	y_pred = (p_pos >= threshold).astype(int)

	from sklearn.metrics import (
		average_precision_score,
		classification_report,
		confusion_matrix,
		f1_score,
		roc_auc_score,
		roc_curve,
	)

	f1 = float(f1_score(y_test, y_pred, zero_division=0))
	try:
		roc_auc = float(roc_auc_score(y_test, p_pos))
	except Exception:
		roc_auc = float("nan")
	try:
		pr_auc = float(average_precision_score(y_test, p_pos))
	except Exception:
		pr_auc = float("nan")

	cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
	report = classification_report(y_test, y_pred, digits=4, zero_division=0)

	summary = {
		"f1": f1,
		"roc_auc": roc_auc,
		"pr_auc": pr_auc,
		"threshold": threshold,
		"confusion_matrix": cm.tolist(),
		"report": report,
		"model_path": str(model_path),
		"features_path": str(features_path),
		"schema_hash": artifact.get("schema_hash"),
		"best_run": artifact.get("best_run"),
	}

	out_json = results_dir / "v3_eval_summary.json"
	out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
	print(f"Wrote: {out_json}")
	print("\nHoldout metrics:")
	print(f"  F1:      {f1:.4f}")
	print(f"  ROC-AUC: {roc_auc:.4f}")
	print(f"  PR-AUC:  {pr_auc:.4f}")
	print(f"  Threshold: {threshold:.4f}")

	# Plots
	import matplotlib
	matplotlib.use("Agg")
	import matplotlib.pyplot as plt
	import seaborn as sns

	plt.figure(figsize=(4.8, 4.2))
	sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False)
	plt.title("Confusion Matrix (holdout)")
	plt.xlabel("Predicted")
	plt.ylabel("True")
	plt.tight_layout()
	plt.savefig(plots_dir / "confusion_matrix.png", dpi=150)
	plt.close()

	try:
		fpr, tpr, _ = roc_curve(y_test, p_pos)
		plt.figure(figsize=(5.2, 4.2))
		plt.plot(fpr, tpr, label=f"ROC-AUC={roc_auc:.3f}")
		plt.plot([0, 1], [0, 1], "--", color="gray", linewidth=1)
		plt.xlabel("False Positive Rate")
		plt.ylabel("True Positive Rate")
		plt.title("ROC Curve (holdout)")
		plt.legend(loc="lower right")
		plt.tight_layout()
		plt.savefig(plots_dir / "roc_curve.png", dpi=150)
		plt.close()
	except Exception as e:
		print(f"WARNING: Could not generate ROC curve: {e}")

	print(f"Wrote plots: {plots_dir}")
	return 0


if __name__ == "__main__":
	raise SystemExit(main())

