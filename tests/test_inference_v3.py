from __future__ import annotations

from pathlib import Path

import numpy as np

import qfind_inference


def _pick_sample_audio() -> Path:
    samples_dir = qfind_inference.REPO_ROOT / "samples"
    preferred = samples_dir / "sample_question_1.flac"
    if preferred.exists():
        return preferred

    flacs = sorted(samples_dir.glob("*.flac"))
    if not flacs:
        raise AssertionError(f"No sample audio found under: {samples_dir}")
    return flacs[0]


def test_v3_artifact_integrity():
    artifact = qfind_inference.load_model_artifact(qfind_inference.DEFAULT_MODEL_PATH)

    assert "pipeline" in artifact
    assert "feature_names" in artifact
    assert "optimal_threshold" in artifact

    feature_names = artifact["feature_names"]
    assert isinstance(feature_names, list)
    assert len(feature_names) >= 100

    pipeline = artifact["pipeline"]
    assert hasattr(pipeline, "predict_proba"), "v3 app/tests require predict_proba"

    thr = float(artifact["optimal_threshold"])
    assert 0.0 <= thr <= 1.0


def test_feature_alignment_matches_expected_schema():
    audio_path = _pick_sample_audio()
    artifact = qfind_inference.load_model_artifact(qfind_inference.DEFAULT_MODEL_PATH)
    cfg, _ = qfind_inference.get_effective_config(artifact, qfind_inference.DEFAULT_CONFIG_PATH)

    expected = list(artifact["feature_names"])
    vec, meta = qfind_inference.extract_aligned_features(
        audio_path,
        cfg=cfg,
        expected_feature_names=expected,
    )

    assert meta["extraction_error"] is None, meta["extraction_error"]
    assert vec.shape == (len(expected),)
    assert meta["missing_feature_count"] == 0, (
        f"Missing {meta['missing_feature_count']} features; examples: {meta['missing_feature_examples']}"
    )

    # Allow some NaNs (e.g., pitch/voice quality on unvoiced audio), but not all.
    finite = np.isfinite(vec)
    assert finite.any(), "All features are NaN/inf; extraction likely failed silently"


def test_predict_one_smoke_on_local_audio():
    audio_path = _pick_sample_audio()
    inf, _, _ = qfind_inference.predict_one(audio_path)

    assert inf.ok, (inf.error, inf.extraction_error)
    assert inf.probabilities is not None

    p_q = float(inf.probabilities["question"])
    p_nq = float(inf.probabilities["non_question"])

    assert 0.0 <= p_q <= 1.0
    assert 0.0 <= p_nq <= 1.0
    assert abs((p_q + p_nq) - 1.0) < 1e-4

    assert inf.label in {"question", "non_question"}
    assert inf.confidence is not None
    assert 0.0 <= float(inf.confidence) <= 1.0


def test_predict_one_missing_path_graceful():
    missing = qfind_inference.REPO_ROOT / "samples" / "__does_not_exist__.wav"
    inf, _, _ = qfind_inference.predict_one(missing)

    assert not inf.ok
    assert inf.error is not None
    assert "not found" in inf.error.lower()
