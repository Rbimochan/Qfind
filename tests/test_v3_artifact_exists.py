from pathlib import Path


def test_v3_artifact_exists():
    path = Path("model") / "qfind_v3_model.pkl"
    assert path.exists(), f"Missing v3 deployment artifact: {path}"
    assert path.is_file(), f"v3 artifact path is not a file: {path}"
