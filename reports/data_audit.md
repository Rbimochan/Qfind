# QFind Data Audit

## Dataset Overview
- Metadata rows: 3780
- Question labels: 165
- Non-question labels: 3615
- Question rate: 0.0437

## Cached Feature Matrix
- Train shape: [1200, 578]
- Test shape: [776, 578]
- Feature count: 578
- NaN features: 0
- Zero-variance features: 0
- Features with |point-biserial r| > 0.08: 0
- Max |point-biserial r|: 0.0732
- Top-20 mutual information fraction: 0.2066

## Alignment
- Train feature rows: 1200
- Train metadata rows: 3004
- Train aligned IDs: 1200
- Train missing labels: 0
- Train orphaned feature rows: 0
- Test feature rows: 776
- Test metadata rows: 776
- Test aligned IDs: 776
- Test missing labels: 0
- Test orphaned feature rows: 0

## Stop Gate
- FAIL: audit thresholds not met; training should stop.
  - Only 0 features have |point-biserial r| > 0.08, below the stop threshold of 10.

## Notes
- The cached train/test split aligns cleanly by utterance ID and speaker ID.
- Only a small number of features clear the correlation threshold, so the 578-feature space is weakly informative.
- Prosody plots are generated for manual inspection, but no F0 contour evidence should be assumed without review.
