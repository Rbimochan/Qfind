#!/usr/bin/env python3
"""QFind v3 — Step 3 (Optional): Explore features

Loads data/features/features.joblib and produces:
  - Mutual information ranking
  - Simple t-test ranking
  - PCA 2D scatter
  - Correlation heatmap (top-N MI features)

Outputs under:
  - results/v3_feature_ranking.csv
  - plots/v3_eda/
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
import pandas as pd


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
	parser = argparse.ArgumentParser(description="QFind v3: feature exploration / EDA")
	parser.add_argument(
		"--config",
		type=str,
		default="configs/experiment_config.yaml",
		help="Path to experiment_config.yaml",
	)
	parser.add_argument("--top", type=int, default=40, help="Top-N features to plot")
	args = parser.parse_args()

	cfg = load_config(Path(args.config))
	paths = cfg.get("paths", {})
	features_path = Path(paths.get("features_dir", "data/features")).expanduser() / "features.joblib"
	results_dir = Path(paths.get("results_dir", "results")).expanduser()
	plots_dir = Path(paths.get("plots_dir", "plots")).expanduser() / "v3_eda"
	results_dir.mkdir(parents=True, exist_ok=True)
	plots_dir.mkdir(parents=True, exist_ok=True)

	if not features_path.exists():
		print(
			"ERROR: Missing data/features/features.joblib. Run:\n"
			"  python scripts/02_extract_features.py --config configs/experiment_config.yaml"
		)
		return 2

	data = joblib.load(features_path)
	X = np.asarray(data["X_train"], dtype=np.float32)
	y = np.asarray(data["y_train"], dtype=np.int64)
	names = list(data["feature_names"])

	# Impute NaNs for ranking
	X2 = X.copy()
	col_median = np.nanmedian(X2, axis=0)
	inds = np.where(~np.isfinite(X2))
	if inds[0].size:
		X2[inds] = col_median[inds[1]]

	from sklearn.feature_selection import mutual_info_classif
	from scipy.stats import ttest_ind

	print("Computing mutual information...")
	mi = mutual_info_classif(X2, y, discrete_features=False, random_state=int(cfg.get("split", {}).get("seed", 42)))
	mi = np.asarray(mi, dtype=np.float64)

	print("Computing t-test p-values...")
	x_pos = X2[y == 1]
	x_neg = X2[y == 0]
	if x_pos.shape[0] < 2 or x_neg.shape[0] < 2:
		print("WARNING: Too few samples per class for t-test; skipping p-values")
		pvals = np.full((X2.shape[1],), np.nan)
	else:
		_, pvals = ttest_ind(x_pos, x_neg, axis=0, equal_var=False, nan_policy="omit")

	df_rank = pd.DataFrame({
		"feature": names,
		"mutual_info": mi,
		"ttest_p": pvals,
	}).sort_values("mutual_info", ascending=False)

	out_csv = results_dir / "v3_feature_ranking.csv"
	df_rank.to_csv(out_csv, index=False)
	print(f"Wrote ranking: {out_csv}")

	# Plots
	import matplotlib
	matplotlib.use("Agg")
	import matplotlib.pyplot as plt
	import seaborn as sns
	from sklearn.decomposition import PCA
	from sklearn.preprocessing import StandardScaler

	top_n = int(max(10, min(args.top, len(names))))
	top_features = df_rank.head(top_n)["feature"].tolist()
	top_idx = [names.index(f) for f in top_features]

	# PCA
	scaler = StandardScaler()
	Xs = scaler.fit_transform(X2)
	pca = PCA(n_components=2, random_state=int(cfg.get("split", {}).get("seed", 42)))
	Xp = pca.fit_transform(Xs)
	plt.figure(figsize=(7, 6))
	plt.scatter(Xp[:, 0], Xp[:, 1], c=y, s=8, cmap="coolwarm", alpha=0.6)
	plt.title("PCA (train)")
	plt.xlabel("PC1")
	plt.ylabel("PC2")
	plt.tight_layout()
	plt.savefig(plots_dir / "pca_2d.png", dpi=140)
	plt.close()

	# Correlation heatmap (top-N)
	Xt = X2[:, top_idx]
	corr = np.corrcoef(Xt, rowvar=False)
	plt.figure(figsize=(10, 8))
	sns.heatmap(corr, cmap="vlag", center=0, xticklabels=False, yticklabels=False)
	plt.title(f"Correlation heatmap (top {top_n} MI features)")
	plt.tight_layout()
	plt.savefig(plots_dir / "corr_heatmap_top.png", dpi=140)
	plt.close()

	# MI bar plot
	plt.figure(figsize=(10, 6))
	sns.barplot(x="mutual_info", y="feature", data=df_rank.head(top_n))
	plt.title(f"Top {top_n} mutual information features")
	plt.tight_layout()
	plt.savefig(plots_dir / "mi_top.png", dpi=140)
	plt.close()

	print(f"Wrote plots: {plots_dir}")
	return 0


if __name__ == "__main__":
	raise SystemExit(main())

