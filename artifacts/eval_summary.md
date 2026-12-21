# Classifier Evaluation: Trained Baseline vs LLM

- Generated: 2026-12-21T07:52:46+00:00
- LLM results reused from the run at 2026-12-20T20:11:17+00:00 (`--baseline-only`: no API calls; baseline re-run, significance re-tested)
- Test set: 300 tickets (75 per class, seed 42)
- Training set (baseline only): 2232 labeled tickets
- LLM models: `meta-llama/llama-3.1-8b-instruct`, `meta-llama/llama-3.3-70b-instruct`

## Results

| System | Macro F1 | F1 95% CI | ΔF1 vs baseline (paired 95% CI) | Precision | Recall | p50 ms | p95 ms | API err | Schema fail | Scored |
|---|---|---|---|---|---|---|---|---|---|---|
| TF-IDF + Logistic Regression | 0.872 | [0.835, 0.908] | n/a | 0.875 | 0.873 | 0.43 | 0.51 | 0.0% | 0.0% | 300/300 |
| LLM (meta-llama/llama-3.1-8b-instruct) - zero_shot | 0.829 | [0.787, 0.867] | -0.044 [-0.092, +0.005] | 0.846 | 0.823 | 238.43 | 359.53 | 0.0% | 0.0% | 300/300 |
| LLM (meta-llama/llama-3.1-8b-instruct) - few_shot_cot | 0.861 | [0.820, 0.894] | -0.011 [-0.062, +0.032] | 0.875 | 0.857 | 273.27 | 383.96 | 0.0% | 0.0% | 300/300 |
| LLM (meta-llama/llama-3.3-70b-instruct) - zero_shot | 0.864 | [0.826, 0.899] | -0.008 [-0.051, +0.035] | 0.876 | 0.863 | 772.77 | 3554.34 | 0.0% | 0.0% | 300/300 |
| LLM (meta-llama/llama-3.3-70b-instruct) - few_shot_cot | 0.922 | [0.891, 0.951] | +0.050 [+0.011, +0.087] | 0.927 | 0.920 | 1181.47 | 2833.63 | 0.0% | 0.3% | 300/300 |

The baseline was also scored on the **full test split** (1489 tickets): macro F1 0.868, 95% CI [0.850, 0.885].

Token usage (LLM):

- llama-3.1-8b-instruct:zero_shot: 71,572 prompt + 3,093 completion tokens
- llama-3.1-8b-instruct:few_shot_cot: 120,172 prompt + 8,493 completion tokens
- llama-3.3-70b-instruct:zero_shot: 66,672 prompt + 2,495 completion tokens
- llama-3.3-70b-instruct:few_shot_cot: 115,252 prompt + 9,816 completion tokens

## Recommendation

- Best LLM setup: **LLM (meta-llama/llama-3.3-70b-instruct) - few_shot_cot** (macro F1 0.922) vs baseline 0.872 (gap +0.050, paired 95% CI [+0.011, +0.087]).
- Latency: the LLM's p50 is about **2,730x** the baseline's (1181 ms vs 0.43 ms).
- LLM reliability: 0.0% API errors, 0.3% schema failures.

**Verdict: it depends on your latency and cost budget.** The LLM is significantly more accurate (+0.050 F1; the paired 95% CI excludes zero), but about 2,730x slower and paid per request. Use it where accuracy matters more than speed and cost (low volume, high cost of misrouting). Train the classifier for high-volume or real-time routing.

## Notes

- API errors (429/402/5xx) are left out of LLM scoring and latency. They measure the provider, not the model. Schema failures are scored as wrong answers.
- Baseline latency is in-process CPU inference from raw text (TF-IDF + predict). LLM latency includes the network round trip.
- Significance uses a paired bootstrap of the F1 difference on the same tickets. Overlapping per-system CIs alone do not mean the systems are tied.

## Baseline per-class report

```
                  precision    recall  f1-score   support

hardware_support       0.93      0.84      0.88        75
     os_software       0.87      0.77      0.82        75
      automotive       0.84      0.93      0.89        75
    medical_info       0.87      0.95      0.90        75

        accuracy                           0.87       300
       macro avg       0.88      0.87      0.87       300
    weighted avg       0.88      0.87      0.87       300
```
