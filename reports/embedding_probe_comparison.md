# QFind Embedding Probe

Evaluation subset: stratified cached v3 train subset (500 samples, 17 positives).

| Feature Set | Status | Samples | Max abs r | Dims abs r > 0.08 | Dims abs r > 0.15 | CV PR-AUC | CV ROC-AUC | CV F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Classical 578 | ok | 500 | 0.1796 | 88 | 6 | 0.0424 | 0.5510 | 0.0000 |
| wav2vec2-base | unavailable | 500 | n/a | n/a | n/a | n/a | n/a | n/a |
| openl3 | unavailable | 500 | n/a | n/a | n/a | n/a | n/a | n/a |
| ECAPA-TDNN | unavailable | 500 | n/a | n/a | n/a | n/a | n/a | n/a |

## Backend Notes
- `wav2vec2-base`: missing dependencies: torch, transformers
- `openl3`: missing dependencies: openl3
- `ECAPA-TDNN`: missing dependencies: torch, speechbrain
- No pretrained embedding backend was available in this environment, so no embedding signal could be measured.
