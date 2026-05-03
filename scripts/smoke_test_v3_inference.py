#!/usr/bin/env python3
"""Smoke test QFind v3 inference on one local sample audio file."""

from __future__ import annotations

import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import qfind_inference  # noqa: E402


def find_sample_audio() -> Path:
    samples_dir = REPO_ROOT / "samples"
    preferred = samples_dir / "sample_question_1.flac"
    if preferred.exists():
        return preferred

    for pattern in ("*.flac", "*.wav", "*.mp3", "*.ogg", "*.m4a"):
        matches = sorted(samples_dir.glob(pattern))
        if matches:
            return matches[0]

    raise FileNotFoundError(f"No local sample audio found under: {samples_dir}")


def main() -> int:
    artifact_path = qfind_inference.DEFAULT_MODEL_PATH
    config_path = qfind_inference.DEFAULT_CONFIG_PATH

    try:
        audio_path = find_sample_audio()
        result, aligned_vector, aligned_names = qfind_inference.predict_one(
            audio_path,
            model_path=artifact_path,
            config_path=config_path,
            return_aligned_vector=True,
        )

        if not result.ok:
            print(f"ERROR: inference failed: {result.error}", file=sys.stderr)
            if result.extraction_error:
                print(f"ERROR: extraction failed: {result.extraction_error}", file=sys.stderr)
            return 1

        if not result.probabilities:
            print("ERROR: inference returned no probabilities", file=sys.stderr)
            return 1

        feature_count = len(aligned_names or [])
        if aligned_vector is not None and feature_count != len(aligned_vector):
            print(
                f"ERROR: feature name/vector mismatch: {feature_count} names vs {len(aligned_vector)} values",
                file=sys.stderr,
            )
            return 1

        print(f"audio: {audio_path}")
        print(f"label: {result.label}")
        print(
            "probabilities: "
            f"question={result.probabilities.get('question'):.6f}, "
            f"non_question={result.probabilities.get('non_question'):.6f}"
        )
        print(f"threshold: {result.threshold:.6f}")
        print(f"feature_count: {feature_count}")
        print(f"artifact_path: {artifact_path}")
        print(f"config_path: {config_path}")
        return 0

    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
