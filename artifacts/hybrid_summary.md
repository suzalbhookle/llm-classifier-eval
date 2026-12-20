# Hybrid Router: Classifier First, LLM for Low-Confidence Tickets

- Generated: 2026-12-20T20:48:30+00:00
- Test set: 300 tickets (75 per class, seed 42)
- LLM: `meta-llama/llama-3.3-70b-instruct` (few_shot_cot), called on 129 tickets (the 40% routing set); 0.0% API errors, 0.0% schema failures, with fallback to the classifier
- Thresholds: 5-fold out-of-fold confidence on the training set (no test-set tuning)

![Macro F1 vs LLM cost and p95 latency](hybrid_tradeoff.png)

## Routing sweep

| Route rate (target → actual) | Macro F1 [95% CI] | ΔF1 vs classifier (paired 95% CI) | ΔF1 vs LLM on every ticket (paired 95% CI) | Classifier acc. on routed | Hybrid acc. on routed | p50 ms | p95 ms | Mean ms | LLM cost / 1k tickets |
|---|---|---|---|---|---|---|---|---|---|
| 0% → 0.0% | 0.872 [0.835, 0.908] | +0.000 [+0.000, +0.000] | -0.050 [-0.087, -0.011] | n/a | n/a | 0.45 | 0.7 | 0.7 | $0.000 |
| 5% → 4.0% | 0.899 [0.867, 0.930] | +0.027 [+0.010, +0.048] | -0.023 [-0.058, +0.013] | 33.3% (n=12) | 100.0% (n=12) | 0.46 | 7.4 | 93.5 | $0.009 |
| 10% → 8.7% | 0.913 [0.882, 0.943] | +0.041 [+0.017, +0.069] | -0.009 [-0.040, +0.023] | 50.0% (n=26) | 96.2% (n=26) | 0.47 | 1321.4 | 168.5 | $0.020 |
| 15% → 13.0% | 0.923 [0.893, 0.950] | +0.051 [+0.025, +0.079] | +0.001 [-0.028, +0.031] | 51.3% (n=39) | 89.7% (n=39) | 0.47 | 1685.3 | 231.8 | $0.030 |
| 20% → 20.3% | 0.920 [0.889, 0.948] | +0.048 [+0.021, +0.076] | -0.003 [-0.031, +0.026] | 62.3% (n=61) | 85.2% (n=61) | 0.48 | 1750.7 | 387.4 | $0.047 |
| 25% → 24.0% | 0.926 [0.895, 0.954] | +0.054 [+0.024, +0.086] | +0.004 [-0.021, +0.032] | 61.1% (n=72) | 83.3% (n=72) | 0.49 | 2108.5 | 458.2 | $0.055 |
| 30% → 30.0% | 0.923 [0.891, 0.951] | +0.051 [+0.018, +0.086] | +0.001 [-0.023, +0.025] | 63.3% (n=90) | 80.0% (n=90) | 0.50 | 2268.9 | 569.2 | $0.069 |
| 40% → 43.0% | 0.937 [0.908, 0.961] | +0.065 [+0.031, +0.101] | +0.015 [-0.004, +0.034] | 70.5% (n=129) | 85.3% (n=129) | 0.66 | 2444.9 | 795.2 | $0.098 |

Reference, from `analyze.py` on the same tickets: **LLM (meta-llama/llama-3.3-70b-instruct) - few_shot_cot** on every ticket: macro F1 0.922 [0.891, 0.951], p50 1181 ms, p95 2834 ms, LLM cost $0.253 / 1k tickets.

## Notes

- The 0% row is the classifier alone. Each ticket's latency is the classifier time from raw text (TF-IDF + probabilities) plus the LLM round trip if it was routed.
- "vs LLM on every ticket" pairs the hybrid with the reference run ticket by ticket. The two used separate LLM calls, so run-to-run LLM variation is part of the difference.
- LLM cost uses the average tokens per call in this run at $0.59/M input and $0.79/M output tokens.
- The routing rate is a budget knob. Every row is an out-of-sample estimate because thresholds come from training data only, but picking the best row after looking at this table would be tuning on the test set.
