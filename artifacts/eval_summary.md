# Classifier Evaluation: Trained Baseline vs LLM

- Generated: 2026-12-20T18:49:26+00:00
- Test set: 60 tickets (15 per class, seed 42)
- Training set (baseline only): 2232 labeled tickets
- LLM model: `meta-llama/llama-3.1-8b-instruct`

## Results

| System | Macro F1 | F1 95% CI | Precision | Recall | p50 ms | p95 ms | API err | Schema fail | Scored |
|---|---|---|---|---|---|---|---|---|---|
| TF-IDF + Logistic Regression | 0.867 | [0.773, 0.943] | 0.871 | 0.867 | 0.19 | 1.03 | 0.0% | 0.0% | 60/60 |
| LLM (meta-llama/llama-3.1-8b-instruct) - zero_shot | 0.791 | [0.672, 0.880] | 0.821 | 0.783 | 238.39 | 453.22 | 0.0% | 0.0% | 60/60 |
| LLM (meta-llama/llama-3.1-8b-instruct) - few_shot_cot | 0.823 | [0.705, 0.907] | 0.862 | 0.817 | 263.73 | 351.28 | 0.0% | 0.0% | 60/60 |

Token usage (LLM):

- zero_shot: 13,956 prompt + 615 completion tokens
- few_shot_cot: 23,676 prompt + 1,682 completion tokens

## Recommendation

- Best LLM setup: **LLM (meta-llama/llama-3.1-8b-instruct) - few_shot_cot** (macro F1 0.823) vs baseline 0.867 (gap -0.044).
- Latency: the LLM's p50 is about **1,383x** the baseline's (264 ms vs 0.19 ms).
- LLM reliability: 0.0% API errors, 0.0% schema failures.

**Verdict: train the classifier.** The accuracy difference is within noise (the 95% CIs overlap), so the trained model wins on latency, cost and determinism. Prefer an LLM only when labeled training data is unavailable or the label set changes often.

## Notes

- API errors (429/402/5xx) are left out of LLM scoring and latency. They measure the provider, not the model. Schema failures are scored as wrong answers.
- Baseline latency is in-process CPU inference. LLM latency includes the network round trip.
- With only 15 tickets per class the CIs are wide, so read small gaps as ties.

## Baseline per-class report

```
                  precision    recall  f1-score   support

hardware_support       0.76      0.87      0.81        15
     os_software       0.85      0.73      0.79        15
      automotive       0.88      0.93      0.90        15
    medical_info       1.00      0.93      0.97        15

        accuracy                           0.87        60
       macro avg       0.87      0.87      0.87        60
    weighted avg       0.87      0.87      0.87        60
```
