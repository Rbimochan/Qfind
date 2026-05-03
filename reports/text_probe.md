# QFind Text Probe

Transcript source: `data/raw/metadata.csv:transcript`
Evaluation set: current cached v3 split intersection (1976 samples).

| Feature Set | Samples | Positives | Max abs r | Dims abs r > 0.08 | CV PR-AUC | CV ROC-AUC | CV F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Text markers | 1976 | 79 | 0.9932 | 7 | 0.9683 | 0.9995 | 0.9937 |
| Classical 578 | 1976 | 79 | 0.0732 | 0 | 0.0451 | 0.4959 | 0.0729 |

## Top Text Coefficients
- `has_question_word_substring`: 1.4049
- `question_word_substring_count`: 1.3359
- `contains_के`: 0.7384
- `has_token_के`: 0.1816
- `has_question_word_token`: -0.1728
- `token_के_count`: 0.1712
- `contains_हो`: 0.1162
- `question_word_token_count`: -0.0713
- `has_token_हो`: -0.0466
- `token_हो_count`: -0.0466

## Interpretation
Text features exceed the PR-AUC pivot threshold, so question detection is more lexical than acoustic in this dataset.
