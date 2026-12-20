# Hybrid Router: Classifier First, LLM for Low-Confidence Tickets

- Generated: 2026-12-20T20:28:08+00:00
- Test set: 300 tickets (75 per class, seed 42)
- LLM: `meta-llama/llama-3.3-70b-instruct` (few_shot_cot), called on 129 tickets (the 40% routing set); 0.0% API errors, 0.0% schema failures, with fallback to the classifier
- Thresholds: 5-fold out-of-fold confidence on the training set (no test-set tuning)

## Routing sweep

| Route rate (target → actual) | Macro F1 | F1 95% CI | ΔF1 vs classifier (paired 95% CI) | Classifier acc. on routed | Hybrid acc. on routed | p50 ms | p95 ms | Mean ms | LLM cost / 1k tickets |
|---|---|---|---|---|---|---|---|---|---|
| 0% → 0.0% | 0.872 | [0.835, 0.908] | +0.000 [+0.000, +0.000] | n/a | n/a | 0.45 | 1 | 1 | $0.000 |
| 5% → 4.0% | 0.899 | [0.867, 0.930] | +0.027 [+0.010, +0.048] | 33.3% | 100.0% | 0.45 | 8 | 58 | $0.009 |
| 10% → 8.7% | 0.913 | [0.882, 0.943] | +0.041 [+0.017, +0.069] | 50.0% | 96.2% | 0.46 | 982 | 129 | $0.020 |
| 15% → 13.0% | 0.923 | [0.893, 0.950] | +0.051 [+0.025, +0.079] | 51.3% | 89.7% | 0.46 | 1252 | 201 | $0.030 |
| 20% → 20.3% | 0.923 | [0.894, 0.951] | +0.051 [+0.023, +0.080] | 62.3% | 86.9% | 0.47 | 1387 | 282 | $0.047 |
| 25% → 24.0% | 0.930 | [0.900, 0.956] | +0.058 [+0.027, +0.092] | 61.1% | 84.7% | 0.48 | 1419 | 330 | $0.055 |
| 30% → 30.0% | 0.927 | [0.895, 0.955] | +0.054 [+0.020, +0.091] | 63.3% | 81.1% | 0.50 | 1856 | 424 | $0.069 |
| 40% → 43.0% | 0.940 | [0.912, 0.964] | +0.068 [+0.035, +0.105] | 70.5% | 86.0% | 0.64 | 2410 | 626 | $0.099 |

Reference, from `analyze.py` on the same test set: **LLM (meta-llama/llama-3.3-70b-instruct) - few_shot_cot** on every ticket scores macro F1 0.922 [0.891, 0.951], p50 1181 ms.

## Notes

- The 0% row is the classifier alone. Each ticket's latency is the classifier time (text to probabilities) plus the LLM round trip if it was routed.
- LLM cost uses the average tokens per call in this run at $0.59/M input and $0.79/M output tokens.
- The routing rate is a budget knob. Every row is an out-of-sample estimate because thresholds come from training data only, but picking the best row after looking at this table would be tuning on the test set.
