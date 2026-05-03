from pathlib import Path

import joblib


FORBIDDEN_TERMS = ("torch", "tensorflow", "keras", "transformers", "whisper", "torchaudio")
ARTIFACT_PATH = Path("model") / "qfind_v3_model.pkl"


def _load_artifact():
    return joblib.load(ARTIFACT_PATH)


def _lower_model_metadata(obj) -> str:
    parts = [type(obj).__module__, type(obj).__name__, repr(obj)]
    if hasattr(obj, "named_steps"):
        parts.extend(str(key) for key in obj.named_steps.keys())
        parts.extend(type(step).__module__ for step in obj.named_steps.values())
        parts.extend(type(step).__name__ for step in obj.named_steps.values())
    return " ".join(parts).lower()


def test_v3_artifact_has_expected_structure():
    artifact = _load_artifact()
    assert isinstance(artifact, dict)

    model = artifact.get("pipeline") or artifact.get("model")
    assert model is not None, "Artifact must contain pipeline or model"

    feature_names = artifact.get("feature_names") or artifact.get("feature_columns")
    assert isinstance(feature_names, list)
    assert feature_names, "Artifact feature schema is empty"
    assert len(feature_names) == len(list(feature_names))

    threshold = artifact.get("threshold", artifact.get("optimal_threshold"))
    assert threshold is not None, "Artifact must contain threshold or optimal_threshold"
    threshold = float(threshold)
    assert 0.0 <= threshold <= 1.0

    feature_count = artifact.get("feature_count") or artifact.get("n_features")
    if feature_count is not None:
        assert int(feature_count) == len(feature_names)

    if hasattr(model, "n_features_in_"):
        assert int(model.n_features_in_) == len(feature_names)

    assert hasattr(model, "predict_proba"), "Dashboard inference expects predict_proba"


def test_no_forbidden_deep_learning_dependencies_or_model_names():
    requirements = Path("requirements.txt").read_text(encoding="utf-8").lower()
    artifact = _load_artifact()
    model = artifact.get("pipeline") or artifact.get("model")
    model_metadata = _lower_model_metadata(model)

    for term in FORBIDDEN_TERMS:
        assert term not in requirements, f"Forbidden dependency term found: {term}"
        assert term not in model_metadata, f"Forbidden model metadata term found: {term}"
