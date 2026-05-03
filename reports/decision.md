# QFind v4.5 Diagnostic Decision

## Signals
- Embedding probe signal: False
- Text probe signal: True (PR-AUC=0.9683)
- Prosody statistical signal: True
- Label noise risk: False

## Decision
Outcome: **Questions are lexical, not reliably acoustic.**

Next step: Pivot to a text/ASR baseline or reframe QFind as lexical question detection.

## Evidence Files
- `reports/prosody_summary.csv`
- `reports/prosody_stats_test.csv`
- `reports/embedding_probe_comparison.md`
- `reports/text_probe.md`
- `reports/label_audit.md`
