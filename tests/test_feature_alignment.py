from pathlib import Path

import qfind_inference


def _sample_audio() -> Path:
    samples_dir = qfind_inference.REPO_ROOT / "samples"
    preferred = samples_dir / "sample_question_1.flac"
    if preferred.exists():
        return preferred
    matches = sorted(samples_dir.glob("*.flac"))
    assert matches, f"No local sample audio found under: {samples_dir}"
    return matches[0]


def test_aligned_feature_vector_matches_artifact_schema():
    artifact = qfind_inference.load_model_artifact(qfind_inference.DEFAULT_MODEL_PATH)
    feature_names = artifact.get("feature_names") or artifact.get("feature_columns")
    assert isinstance(feature_names, list)
    assert feature_names

    result, aligned_vector, aligned_names = qfind_inference.predict_one(
        _sample_audio(),
        return_aligned_vector=True,
    )

    assert result.ok, (result.error, result.extraction_error)
    assert aligned_vector is not None
    assert aligned_names is not None
    assert len(aligned_vector) == len(feature_names)
    assert len(aligned_names) == len(feature_names)

    missing_count = result.feature_summary.get("missing_feature_count")
    if missing_count is not None:
        assert int(missing_count) == 0, result.feature_summary.get("missing_feature_examples")
