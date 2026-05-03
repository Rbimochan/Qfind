#!/usr/bin/env python3
"""QFind v3 — Step 6: Export model for deployment.

Copies the trained artifact from:
  - models/qfind_v3_model.pkl

to the deployment path:
  - model/qfind_v3_model.pkl
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict

import joblib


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
	parser = argparse.ArgumentParser(description="QFind v3: export trained model for deployment")
	parser.add_argument(
		"--config",
		type=str,
		default="configs/experiment_config.yaml",
		help="Path to experiment_config.yaml",
	)
	args = parser.parse_args()

	cfg = load_config(Path(args.config))
	paths = cfg.get("paths", {})
	src = Path(paths.get("models_dir", "models")).expanduser() / "qfind_v3_model.pkl"
	dst_dir = Path(paths.get("deploy_dir", "model")).expanduser()
	dst_dir.mkdir(parents=True, exist_ok=True)

	if not src.exists():
		print(
			"ERROR: Missing models/qfind_v3_model.pkl. Run:\n"
			"  python scripts/04_train_models.py --config configs/experiment_config.yaml"
		)
		return 2

	artifact = joblib.load(src)
	for key in ("pipeline", "feature_names", "optimal_threshold"):
		if key not in artifact:
			print(f"ERROR: Model artifact missing required key '{key}'.")
			return 2

	v3_path = dst_dir / "qfind_v3_model.pkl"
	joblib.dump(artifact, v3_path, compress=3)
	print(f"Exported v3 model: {v3_path}")
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
