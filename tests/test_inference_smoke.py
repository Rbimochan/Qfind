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


def test_predict_one_smoke_on_sample_audio():
    result, _, _ = qfind_inference.predict_one(_sample_audio())

    assert result.ok, (result.error, result.extraction_error)
    assert result.extraction_error is None
    assert result.label in {"question", "non_question"}
    assert result.probabilities is not None

    p_question = result.probabilities.get("question")
    p_non_question = result.probabilities.get("non_question")
    assert p_question is not None
    assert p_non_question is not None
    assert 0.0 <= float(p_question) <= 1.0
    assert 0.0 <= float(p_non_question) <= 1.0
    assert abs((float(p_question) + float(p_non_question)) - 1.0) < 1e-4
