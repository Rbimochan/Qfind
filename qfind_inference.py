from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np


REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = REPO_ROOT / "model" / "qfind_v3_model.pkl"
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "experiment_config.yaml"


@dataclass(frozen=True)
class InferenceResult:
    ok: bool
    label: Optional[str]
    confidence: Optional[float]
    probabilities: Optional[Dict[str, float]]
    threshold: Optional[float]
    feature_summary: Dict[str, Any]
    error: Optional[str] = None
    extraction_error: Optional[str] = None
    model_info: Optional[Dict[str, Any]] = None


def _load_yaml_config(config_path: Path) -> Dict[str, Any]:
    try:
        import yaml
    except Exception as e:
        raise RuntimeError("pyyaml is required. Install dependencies from requirements.txt") from e

    with Path(config_path).open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if not isinstance(cfg, dict):
        raise ValueError("Config YAML must be a mapping/dictionary")
    return cfg


def _as_path(p: str | Path) -> Path:
    return p if isinstance(p, Path) else Path(p)


@lru_cache(maxsize=4)
def load_model_artifact(model_path: str | Path = DEFAULT_MODEL_PATH) -> Dict[str, Any]:
    model_path = _as_path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model artifact not found: {model_path}")

    artifact = joblib.load(model_path)
    if not isinstance(artifact, dict):
        raise TypeError("Model artifact must be a dict-like object")

    for key in ("pipeline", "feature_names", "optimal_threshold"):
        if key not in artifact:
            raise KeyError(f"Model artifact missing required key '{key}'")

    if not isinstance(artifact["feature_names"], list) or not artifact["feature_names"]:
        raise ValueError("Model artifact 'feature_names' must be a non-empty list")

    return artifact


def get_effective_config(
    artifact: Dict[str, Any],
    config_path: str | Path = DEFAULT_CONFIG_PATH,
) -> Tuple[Dict[str, Any], str]:
    cfg = artifact.get("config")
    if isinstance(cfg, dict) and cfg:
        return cfg, "artifact"
    return _load_yaml_config(_as_path(config_path)), "file"


def extract_aligned_features(
    audio_path: str | Path,
    *,
    cfg: Dict[str, Any],
    expected_feature_names: List[str],
) -> Tuple[np.ndarray, Dict[str, Any]]:
    try:
        from src.feature_extraction_v4 import extract_features_from_path
    except Exception:
        from scripts.utils.audio_features import extract_features_from_path

    fe = extract_features_from_path(audio_path, cfg)
    extracted_names = list(fe.names)
    extracted_vector = np.asarray(fe.vector, dtype=np.float32)

    # Map by feature name for strict ordering.
    name_to_value: Dict[str, float] = {}
    for name, value in zip(extracted_names, extracted_vector, strict=False):
        # Later duplicates (if any) overwrite earlier; feature schemas should be unique.
        name_to_value[str(name)] = float(value)

    expected_set = set(expected_feature_names)
    extracted_set = set(extracted_names)

    missing = [n for n in expected_feature_names if n not in extracted_set]
    extra_count = max(0, len(extracted_set - expected_set))

    aligned = np.full((len(expected_feature_names),), np.nan, dtype=np.float32)
    for i, name in enumerate(expected_feature_names):
        if name in name_to_value:
            aligned[i] = np.float32(name_to_value[name])

    nan_count = int(np.sum(~np.isfinite(aligned)))
    meta = {
        "extraction_error": fe.error,
        "expected_feature_count": int(len(expected_feature_names)),
        "extracted_feature_count": int(len(extracted_names)),
        "missing_feature_count": int(len(missing)),
        "missing_feature_examples": missing[:20],
        "extra_feature_count": int(extra_count),
        "nan_count": nan_count,
        "nan_fraction": float(nan_count / max(1, len(expected_feature_names))),
    }
    return aligned, meta


def _class_probabilities(
    probs: np.ndarray,
    classes: List[Any] | None,
) -> Tuple[float, float]:
    probs = np.asarray(probs, dtype=np.float64).ravel()
    if probs.size != 2:
        raise ValueError(f"Expected binary probabilities, got shape {probs.shape}")

    # Default assumption: class 0 is non-question, class 1 is question.
    if not classes or len(classes) != 2:
        return float(probs[1]), float(probs[0])

    # Map explicitly based on class labels.
    try:
        idx_question = classes.index(1)
        idx_nonquestion = classes.index(0)
        return float(probs[idx_question]), float(probs[idx_nonquestion])
    except Exception:
        return float(probs[1]), float(probs[0])


def predict_one(
    audio_path: str | Path,
    *,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    return_aligned_vector: bool = False,
) -> Tuple[InferenceResult, Optional[np.ndarray], Optional[List[str]]]:
    audio_path = _as_path(audio_path)

    if not audio_path.exists():
        res = InferenceResult(
            ok=False,
            label=None,
            confidence=None,
            probabilities=None,
            threshold=None,
            feature_summary={},
            error=f"Audio file not found: {audio_path}",
        )
        return res, None, None

    artifact = load_model_artifact(model_path)
    pipeline = artifact["pipeline"]
    expected_feature_names = list(artifact["feature_names"])
    threshold = float(artifact.get("optimal_threshold", 0.5))
    classes = artifact.get("classes")

    cfg, cfg_source = get_effective_config(artifact, config_path)

    aligned, meta = extract_aligned_features(
        audio_path,
        cfg=cfg,
        expected_feature_names=expected_feature_names,
    )

    extraction_error = meta.get("extraction_error")
    if extraction_error:
        res = InferenceResult(
            ok=False,
            label=None,
            confidence=None,
            probabilities=None,
            threshold=threshold,
            feature_summary={"config_source": cfg_source, **meta},
            error="Feature extraction failed",
            extraction_error=str(extraction_error),
            model_info={
                "best_run": artifact.get("best_run"),
                "schema_hash": artifact.get("schema_hash"),
            },
        )
        return res, (aligned if return_aligned_vector else None), (expected_feature_names if return_aligned_vector else None)

    if not hasattr(pipeline, "predict_proba"):
        res = InferenceResult(
            ok=False,
            label=None,
            confidence=None,
            probabilities=None,
            threshold=threshold,
            feature_summary={"config_source": cfg_source, **meta},
            error="Model pipeline does not support predict_proba",
            model_info={
                "best_run": artifact.get("best_run"),
                "schema_hash": artifact.get("schema_hash"),
            },
        )
        return res, (aligned if return_aligned_vector else None), (expected_feature_names if return_aligned_vector else None)

    probs = pipeline.predict_proba([aligned])[0]
    p_question, p_nonquestion = _class_probabilities(probs, classes if isinstance(classes, list) else None)

    is_question = p_question >= threshold
    label = "question" if is_question else "non_question"
    confidence = p_question if is_question else p_nonquestion

    result = InferenceResult(
        ok=True,
        label=label,
        confidence=float(confidence),
        probabilities={"question": float(p_question), "non_question": float(p_nonquestion)},
        threshold=float(threshold),
        feature_summary={"config_source": cfg_source, **meta},
        error=None,
        extraction_error=None,
        model_info={
            "best_run": artifact.get("best_run"),
            "schema_hash": artifact.get("schema_hash"),
        },
    )

    return result, (aligned if return_aligned_vector else None), (expected_feature_names if return_aligned_vector else None)
