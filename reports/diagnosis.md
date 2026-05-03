# QFind Diagnosis

The audit indicates the current data are not safe for another training run.

## Why training is blocked
- Only 0 features have |point-biserial r| > 0.08, below the stop threshold of 10.

## Interpretation
The current 578-feature representation does contain a small amount of signal, but it is not strong enough to justify training a larger model blindly.
The cached split appears aligned, so the primary issue is weak feature-to-target signal rather than obvious split leakage.

## Next required step
Fix the weak labels or enrich the feature set before attempting v4 model selection.
