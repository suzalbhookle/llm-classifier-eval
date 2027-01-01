# llm-classifier-eval

**Should you train a classifier or call an LLM?** This project answers that for one
multi-class text-routing task. It runs a trained classical model and two LLMs on the same
300 test tickets and compares them on accuracy (with confidence intervals), latency,
reliability and cost. It then builds a **hybrid router** that gets the best of both.

It runs on CPU. No GPU is needed, and the LLM side works with any OpenAI-compatible
endpoint: OpenRouter, Groq, Ollama, OpenAI and others.

## TL;DR: findings

| System | Macro F1 | ΔF1 vs baseline (paired 95% CI) | p50 latency (from raw text) | Cost / 1k tickets* |
|---|---|---|---|---|
| **TF-IDF + Logistic Regression** | 0.872 | n/a | **0.43 ms** | **$0** |
| Llama 3.1 8B, zero-shot | 0.829 | −0.044 [−0.092, +0.005] | 238 ms | $0.013 |
| Llama 3.1 8B, few-shot CoT | 0.861 | −0.011 [−0.062, +0.032] | 273 ms | $0.022 |
| Llama 3.3 70B, zero-shot | 0.864 | −0.008 [−0.051, +0.035] | 773 ms | $0.138 |
| **Llama 3.3 70B, few-shot CoT** | **0.922** | **+0.050 [+0.011, +0.087]** | 1,181 ms | $0.253 |

<sub>*Computed from measured token usage and OpenRouter's listed prices on 2026-12-20.
Both latencies start from raw text: the classifier figure includes TF-IDF vectorization
(see section 3).</sub>

- **The 8B model never beats the trained classifier.** Zero-shot is worse (just short of
  significant), and few-shot is not significantly different from it, while being about
  600× slower and paid per request.
- **The 70B model zero-shot is not significantly different from the classifier either.**
  A bigger model alone doesn't win.
- **The 70B model with few-shot CoT is the only setup that wins,** by +0.050 macro F1. It is
  significant: the paired 95% CI excludes zero. It fixes 26 of the baseline's 38 errors and
  makes 12 new ones. But it is about **2,700× slower** (1.2 s vs 0.43 ms per ticket, both
  from raw text) and costs about $0.25 per 1,000 tickets.

### The best answer is both: a hybrid router

The classifier and the 70B make *different* mistakes, so the best system uses each where
it is strong. The classifier answers every ticket. Only tickets it is unsure about (low
max class probability) go to the 70B. Confidence thresholds come from the **training set**,
so nothing is tuned on the test data.

![Macro F1 vs LLM cost and p95 latency for the hybrid router](artifacts/hybrid_tradeoff.png)

The routing rate is a budget knob, so the result is the whole curve, not a single row. I
didn't fix a routing rate before running the sweep, so no row is presented as "the" answer.

| System | Macro F1 | ΔF1 vs 70B on every ticket (paired 95% CI) | p50 latency | p95 latency | Cost / 1k tickets* |
|---|---|---|---|---|---|
| Classifier alone | 0.872 | −0.050 [−0.087, −0.011] | 0.45 ms | 0.7 ms | $0 |
| 70B few-shot on every ticket | 0.922 | n/a | 1,181 ms | 2,834 ms | $0.253 |
| Hybrid, 9–43% routed to the 70B | 0.913–0.937 | every CI includes 0 | **< 1 ms** | 1.3–2.4 s | $0.020–0.098 |

- **From about 9% routed upward, the hybrid's accuracy is statistically indistinguishable
  from the 70B on every ticket,** at 8–39% of the cost. *Indistinguishable is not the same
  as equivalent.* At 8.7% routed the paired CI is [−0.040, +0.023], so the hybrid could
  still be up to 4 F1 points worse. Proving equivalence would need a pre-set margin and
  a CI that falls entirely inside it, which 300 tickets can't deliver at a ±0.01 margin. Its point estimates go slightly
  above the 70B at the highest routing rates (+0.015 at 43%), but that is **not**
  significant: [−0.004, +0.034].
- **The median ticket never touches the network.** p50 latency stays under 1 ms at every
  rate, because more than half of tickets are answered locally.
- **Tail latency is still bound by the LLM.** Once more than about 5% of tickets are routed,
  the p95 ticket is an LLM call: 1.3–2.4 s, which is below the 70B-everywhere's 2.8 s but
  nowhere near the classifier's 0.7 ms. If you have a strict p95 target, keep routing at
  or below about 5%. That still adds +0.027 F1 over the classifier alone, and the gain is
  significant.

**Verdict:**
- For high-volume or real-time routing, **train the classifier.**
- When accuracy matters, **use the hybrid router** and choose the routing rate from your
  cost and p95 budget.
- In this experiment, sending every ticket to the 70B bought no *detectable* accuracy over
  a hybrid routing 9% or more, at 2.6–13× the cost. A small gain isn't ruled out.
- Small LLMs are not worth it for this task. They are never significantly more accurate
  than the trained model, and they are hundreds of times slower and paid per request.

Sources: [`artifacts/eval_summary.md`](artifacts/eval_summary.md) and
[`artifacts/hybrid_summary.md`](artifacts/hybrid_summary.md), plus their `.json` reports.

## What the project does

The task is to route a support-style text into one of four queues. The data comes from
four [20 Newsgroups](https://scikit-learn.org/stable/datasets/real_world.html#newsgroups-dataset)
categories, relabeled as ticket queues:

| Newsgroup | Label |
|---|---|
| `comp.sys.mac.hardware` | `hardware_support` |
| `comp.os.ms-windows.misc` | `os_software` |
| `rec.autos` | `automotive` |
| `sci.med` | `medical_info` |

Five systems classify the same 300 test tickets (75 per class):

1. **Classical baseline:** `TfidfVectorizer` (5k features, unigrams and bigrams, English
   stop words) feeding `LogisticRegression`, trained on 2,232 labeled tickets.
2. **LLM zero-shot** (8B and 70B): the model gets the label list and must return
   `{"label": ...}`.
3. **LLM few-shot chain-of-thought** (8B and 70B): the model also sees one worked example
   per class and returns `{"reasoning": ..., "label": ...}`.

Every LLM response is checked against a strict Pydantic schema, so a reply has to name one
of the four labels exactly. The baseline is also scored on the **full test split** of
1,489 tickets, since it costs nothing to run: macro F1 0.868 [0.850, 0.885]. That is
consistent with its 0.872 on the 300-ticket sample.

### Pipeline

```
dataset.py ──► baseline.py ──┐
     │                       ├──► analyze.py ──► artifacts/
     └───────► llm_runner.py ┘
```

| Module | Responsibility |
|---|---|
| [`dataset.py`](src/llm_classifier_eval/dataset.py) | Fetches the 4 categories and cleans the text: collapses whitespace, drops texts under 40 characters, truncates to 1,200 characters. Builds a stratified, shuffled test split (`test_per_class` per label, `seed=42`). |
| [`baseline.py`](src/llm_classifier_eval/baseline.py) | Trains TF-IDF + LR. Predicts **one ticket at a time** so its latency is comparable to per-request API calls. |
| [`llm_runner.py`](src/llm_classifier_eval/llm_runner.py) | Calls `client.chat.completions.create()` with `temperature=0` and JSON mode, validates with Pydantic, retries 429 and 402 with exponential backoff, and tracks tokens. |
| [`analyze.py`](src/llm_classifier_eval/analyze.py) | Runs every model and strategy, computes bootstrap CIs and paired significance tests, makes the recommendation, and writes the artifacts. |
| [`hybrid.py`](src/llm_classifier_eval/hybrid.py) | Hybrid router: the classifier answers, and tickets below a confidence threshold go to the LLM. Sweeps routing rates from 0% to 40%. |

## Methodology: making the comparison fair

- **No data leakage.** Newsgroup posts include headers, signatures and quoted replies, which
  often give the answer away (for example `Newsgroups: rec.autos`). Every load uses
  `remove=("headers", "footers", "quotes")`, so all systems see only the message body.
- **Same test set.** Every system classifies exactly the same 300 stratified tickets.
- **Deterministic settings.** `seed=42` for sampling and sklearn, and `temperature=0.0` for
  the LLMs. See the reproducibility caveat below.
- **Infrastructure errors are kept apart from model errors.** These are two separate metrics:
  - `api_error_rate`: HTTP 429, 402 or 5xx, and connection failures. These measure the
    *provider*, so those rows are left out of F1 and latency.
  - `schema_failure_rate`: the endpoint answered, but with invalid JSON or a label outside
    the allowed set. This is a *model* failure and counts as a wrong prediction.
- **Clean latency.** Latency is recorded only for requests that got a response. Instant 429
  rejections would otherwise pull p50 and p95 down.
- **Paired significance testing.** Each system gets a 1,000-sample bootstrap 95% CI for
  macro F1. The *verdict*, though, uses a **paired bootstrap of the F1 difference**: both
  systems are rescored on the same resampled tickets, which cancels out how hard each
  ticket is. Checking whether two separate CIs overlap is too conservative. The 70B
  few-shot's CI [0.891, 0.951] overlaps the baseline's [0.835, 0.908], yet the paired
  difference [+0.011, +0.087] is clearly positive. A system "wins" only if the gap is over
  0.03 **and** the paired CI excludes zero.
- **No test-set tuning in the router.** Routing thresholds are percentiles of 5-fold
  *out-of-fold* confidence on the training set. The whole sweep is reported, so no rate is
  cherry-picked after seeing test results. If the LLM fails on a routed ticket, the router
  falls back to the classifier's answer.
- **Incomplete runs are never ranked.** A run with more than 5% API errors is flagged in the
  report and left out of the verdict. Test tickets are shuffled, so a run cut short still
  covers all classes.

## Detailed findings

### 1. Accuracy: scale and prompting both matter, and only together

| | Zero-shot | Few-shot CoT | Few-shot gain |
|---|---|---|---|
| Llama 3.1 8B | 0.829 | 0.861 | +0.032 |
| Llama 3.3 70B | 0.864 | 0.922 | +0.058 |
| Scale gain (8B → 70B) | +0.035 | +0.061 | |

Few-shot examples help both models, and they help the larger one more. Going from 8B to 70B
helps both prompts, but only the combination of a large model and few-shot prompting
clears the trained baseline.

Baseline per-class results (300 tickets):

```
                  precision    recall  f1-score   support
hardware_support       0.93      0.84      0.88        75
     os_software       0.87      0.77      0.82        75
      automotive       0.84      0.93      0.89        75
    medical_info       0.87      0.95      0.90        75
```

### 2. Where each system goes wrong

[`artifacts/misclassifications.csv`](artifacts/misclassifications.csv) lists the 95 tickets
that at least one system got wrong, with every system's prediction side by side.

| System | Errors (of 300) | Fixes baseline errors | New errors vs baseline | Dominant mistake |
|---|---|---|---|---|
| TF-IDF + LR | 38 | n/a | n/a | spread out; `os_software` recall is weakest (0.77) |
| 8B zero-shot | 53 | 23 | 38 | splits Mac and Windows both ways, and also misroutes 16 car tickets |
| 8B few-shot CoT | 43 | 25 | 30 | over-predicts `hardware_support` (29 of 43 errors) |
| 70B zero-shot | 41 | 23 | 26 | over-predicts `os_software` (29 of 41), mostly true Mac-hardware tickets |
| 70B few-shot CoT | 24 | 26 | 12 | residual Mac ↔ Windows confusion |

- **The Mac ↔ Windows boundary is the hard part for every LLM, but each one fails it
  differently.** The 8B few-shot pushes tickets into `hardware_support`; the 70B zero-shot
  pushes them into `os_software`. To a general-purpose model, a printer driver on a Mac or a
  disk problem on a PC could plausibly go either way. The dataset's real boundary is "Mac vs
  Windows", not "hardware vs software". The trained model learns that convention from the
  labels. A zero-shot prompt can't know it, and few-shot examples only partly teach it.
- **The baseline and the best LLM make different mistakes.** The 70B few-shot fixes 26 of
  the baseline's 38 errors. That is why the hybrid router (section 5) works.
- **7 tickets defeat all five systems.** They are mostly off-topic chatter or fragments
  ("Except the drivers.", an atheism argument filed under `sci.med`). This is the dataset's
  noise floor.
- **One schema failure in 1,200 LLM calls.** The 70B few-shot got a Greek-recipe post (filed
  under `sci.med`) and returned a reasoning string with an empty label. Even a strong model
  at temperature 0 can step outside the label set. A trained classifier can't.

### 3. Latency

| System | p50 | p95 |
|---|---|---|
| TF-IDF + LR, from raw text (vectorize + predict) | 0.43 ms | 0.51 ms |
| TF-IDF + LR, excluding vectorization | 0.18 ms | 0.23 ms |
| 8B zero-shot | 238 ms | 360 ms |
| 8B few-shot CoT | 273 ms | 384 ms |
| 70B zero-shot | 773 ms | 3,554 ms |
| 70B few-shot CoT | 1,181 ms | 2,834 ms |

The trained model answers in a fraction of a millisecond with a tight tail. The 70B's p95
is several seconds, mostly provider queueing, which matters for anything user-facing.

### 4. Cost and reliability

| Setup | Prompt tokens / ticket | Completion tokens / ticket | Cost / 1k tickets* | API errors | Schema failures |
|---|---|---|---|---|---|
| 8B zero-shot | 239 | 10 | $0.013 | 0.0% | 0.0% |
| 8B few-shot CoT | 401 | 28 | $0.022 | 0.0% | 0.0% |
| 70B zero-shot | 222 | 8 | $0.138 | 0.0% | 0.0% |
| 70B few-shot CoT | 384 | 33 | $0.253 | 0.0% | 0.3% |

<sub>*OpenRouter list prices on 2026-12-20: 8B $0.05 / $0.08, 70B $0.59 / $0.79 per million
input / output tokens.</sub>

The 70B few-shot costs about $250 per million tickets. That's small for a low-volume queue
and significant at scale, where the trained model costs nothing per prediction.

### 5. Hybrid router

Full sweep from [`artifacts/hybrid_summary.md`](artifacts/hybrid_summary.md): Llama 3.3 70B
few-shot CoT on the routed tickets, 300 test tickets. n is the number of routed tickets.

| Routing rate (target → actual) | Macro F1 | ΔF1 vs classifier (paired 95% CI) | ΔF1 vs 70B on every ticket (paired 95% CI) | Classifier acc. on routed | Hybrid acc. on routed | p50 | p95 | Mean | Cost / 1k |
|---|---|---|---|---|---|---|---|---|---|
| 0% (classifier alone) | 0.872 | n/a | −0.050 [−0.087, −0.011] | n/a | n/a | 0.45 ms | 0.7 ms | 0.7 ms | $0 |
| 5% → 4.0% | 0.899 | +0.027 [+0.010, +0.048] | −0.023 [−0.058, +0.013] | 33.3% (n=12) | 100.0% (n=12) | 0.46 ms | 7.4 ms | 94 ms | $0.009 |
| 10% → 8.7% | 0.913 | +0.041 [+0.017, +0.069] | −0.009 [−0.040, +0.023] | 50.0% (n=26) | 96.2% (n=26) | 0.47 ms | 1,321 ms | 169 ms | $0.020 |
| 15% → 13.0% | 0.923 | +0.051 [+0.025, +0.079] | +0.001 [−0.028, +0.031] | 51.3% (n=39) | 89.7% (n=39) | 0.47 ms | 1,685 ms | 232 ms | $0.030 |
| 20% → 20.3% | 0.920 | +0.048 [+0.021, +0.076] | −0.003 [−0.031, +0.026] | 62.3% (n=61) | 85.2% (n=61) | 0.48 ms | 1,751 ms | 387 ms | $0.047 |
| 25% → 24.0% | 0.926 | +0.054 [+0.024, +0.086] | +0.004 [−0.021, +0.032] | 61.1% (n=72) | 83.3% (n=72) | 0.49 ms | 2,109 ms | 458 ms | $0.055 |
| 30% → 30.0% | 0.923 | +0.051 [+0.018, +0.086] | +0.001 [−0.023, +0.025] | 63.3% (n=90) | 80.0% (n=90) | 0.50 ms | 2,269 ms | 569 ms | $0.069 |
| 40% → 43.0% | 0.937 | +0.065 [+0.031, +0.101] | +0.015 [−0.004, +0.034] | 70.5% (n=129) | 85.3% (n=129) | 0.66 ms | 2,445 ms | 795 ms | $0.098 |

For comparison, the 70B on every ticket: macro F1 0.922 [0.891, 0.951], p50 1,181 ms,
p95 2,834 ms, $0.253 per 1,000 tickets.

- **Confidence is a good routing signal, but read small n carefully.** On the routed tickets
  at the lowest rate the classifier is right only 33% of the time and the LLM gets all of
  them right. That's only **12 tickets**, though, so treat it as a strong signal rather than
  a precise rate. As routing grows, the routed tickets get easier for the classifier (70.5%
  correct at n=129), so each extra percent routed buys less.
- **Every routing rate is a significant improvement over the classifier alone,** since every
  paired CI excludes zero. **No routing rate is significantly different from the 70B on
  every ticket** from 8.7% routed upward.
- **The comparison with the 70B on every ticket spans two LLM runs.** The router's LLM
  answers and the 70B-everywhere answers came from separate calls to the same model, so
  part of any difference is run-to-run LLM variation. The paired test compares the systems
  as they actually ran. As an example of that variation, an earlier run of this sweep scored
  0.940 at 43% routed, against 0.937 here.
- **Why two classifier latencies appear.** Measured on the same 300 tickets:
  - TF-IDF vectorization of the raw text: **0.31 ms**
  - `predict` on already vectorized text: 0.18 ms
  - `predict_proba` on already vectorized text: 0.13 ms

  An LLM receives raw text, so every speed ratio in this README is measured from raw text:
  0.43 ms in [`eval_summary.md`](artifacts/eval_summary.md), and 0.45 ms on the router's
  `predict_proba` path in [`hybrid_summary.md`](artifacts/hybrid_summary.md).
  `baseline.py` warms up, then times every ticket 3 times and keeps the median. Even so,
  separate runs on a busy laptop ranged from 0.42 to 0.51 ms p50, so the speed ratio is
  "roughly 2,300–2,800×", not a precise constant. The conclusion doesn't depend on which
  end of that range is right.

### When an LLM is the right choice

- **High cost of misrouting, low volume.** A +0.05 macro-F1 gain is worth about $0.25 per
  1,000 tickets and a second of latency.
- **No labeled data,** or too little to train on. The baseline used 2,232 labels.
- **The label set changes often,** because changing a prompt is cheaper than relabeling and
  retraining.
- **You need an explanation** for each decision (the `reasoning` field from few-shot CoT).

## Limitations

- **One run per LLM configuration.** LLM results vary a little between runs even at
  temperature 0, because OpenRouter can send requests to different backend providers.
  Across three runs of the 8B few-shot setup, F1 ranged from 0.857 to 0.861. To reduce
  this, pin a provider.
- **Two open models only.** Frontier models (GPT-4-class, Claude) may widen the LLM's lead
  at a higher cost. A fine-tuned small model is another obvious next comparison.
- **The hybrid vs 70B-everywhere comparison crosses two LLM runs.** The paired test includes
  run-to-run LLM variation as well as the difference between the systems (see section 5).
- **Routing rates come out lower than targeted at low rates** (5% → 4.0%, 15% → 13.0%). The
  final classifier is trained on all the training data, so it is slightly more confident
  than the cross-validation models that set the thresholds. The table reports actual rates.
- **Simple baseline.** TF-IDF + LR is deliberately basic. A tuned linear model or small
  transformer would likely narrow the gap further.
- **Proxy dataset.** 20 Newsgroups posts are not real support tickets, but the four classes
  behave like a realistic routing problem with two easily confused queues.

## Running it yourself

Requires [uv](https://docs.astral.sh/uv/) and Python ≥ 3.13.

```bash
uv sync
cp .env.example .env    # then fill in OPENAI_API_KEY, OPENAI_BASE_URL, EVAL_MODEL
```

| Command | What it does |
|---|---|
| `uv run pytest` | Runs the test suite (75 tests, no LLM calls) |
| `uv run llm-classifier-eval --help` | The installed command; same as `python -m llm_classifier_eval.analyze` |
| `uv run python -m llm_classifier_eval.dataset` | Checks that the data loads and splits correctly |
| `uv run python -m llm_classifier_eval.baseline` | Trains and scores the classical baseline only |
| `uv run --env-file .env python -m llm_classifier_eval.analyze --test-per-class 3 --out-dir /tmp/smoke` | **Smoke test** (12 tickets): run this first to check the key and prompts without touching `artifacts/` |
| `uv run --env-file .env python -m llm_classifier_eval.analyze --test-per-class 75 --models meta-llama/llama-3.1-8b-instruct,meta-llama/llama-3.3-70b-instruct` | Reproduces the committed results |
| `uv run python -m llm_classifier_eval.analyze --baseline-only` | Re-runs the baseline and reuses the saved LLM results in `artifacts/`: regenerates all three eval artifacts with no API calls |
| `uv run python -m llm_classifier_eval.analyze --skip-llm` | Baseline-only report with no LLM rows, no API calls |
| `uv run --env-file .env python -m llm_classifier_eval.hybrid --test-per-class 75 --price-in 0.59 --price-out 0.79` | Hybrid router sweep (calls the LLM only for the 40% routing set; about 130 calls) |
| `uv run python -m llm_classifier_eval.hybrid --rescore --price-in 0.59 --price-out 0.79` | Re-scores the saved hybrid predictions and redraws the chart, with no API calls |

`analyze.py` options:
- `--test-per-class N` (default 15).
- `--models a,b` (default `$EVAL_MODELS`, then `$EVAL_MODEL`).
- `--sleep-sec S` (pause between requests, default 0.5).
- `--out-dir DIR` (default `artifacts`).
- `--baseline-only`: rebuild the LLM rows from the saved `eval_report.json` and
  `misclassifications.csv`. It checks that the tickets match and that the rebuilt
  predictions reproduce each saved F1.
- `--skip-llm`.

### Environment variables

| Variable | Purpose |
|---|---|
| `OPENAI_API_KEY` | API key for the endpoint |
| `OPENAI_BASE_URL` | Any OpenAI-compatible URL, for example `https://openrouter.ai/api/v1` |
| `EVAL_MODEL` | Default model ID. If unset, `meta-llama/llama-3.1-8b-instruct`, the model in these results. |
| `EVAL_MODELS` | Optional comma-separated list to compare several models in one run |
| `HYBRID_MODEL` | LLM used by the hybrid router. If unset, `meta-llama/llama-3.3-70b-instruct`. |
| `SLEEP_SEC`, `TEST_PER_CLASS` | Optional pacing and test size for `llm_runner` |

Some free or small models don't support `response_format={"type": "json_object"}`. If the
schema failure rate is high, check that first.

### Tests

[`tests/`](tests/) covers:
- schema validation, including real failure cases seen in runs;
- text cleaning and split determinism;
- the API error vs schema failure split;
- 429 and 402 backoff, and stopping early on 401 and 403;
- latency recorded only on success;
- bootstrap and paired CIs, and the verdict logic;
- the hybrid router's thresholds, fallback to the classifier on LLM failure, and latency and
  cost accounting;
- custom label sets: the baseline, both bootstrap functions, the LLM runner and the router;
- input validation, `on_progress` and early stopping, and a missing API key;
- the default prompts staying exactly the same text.

Every LLM call is faked, so the suite costs nothing. One dataset test downloads 20
Newsgroups (about 14 MB) the first time it runs; CI caches it.

## Use it as a library

Every function defaults to the four newsgroup labels above, so the published results are
unchanged. Pass `labels` to use your own. DataFrames need `text` and `label` columns.

```python
import pandas as pd

from llm_classifier_eval.baseline import run_baseline
from llm_classifier_eval.llm_runner import MissingAPIKeyError, evaluate_llm, make_client

labels = ["billing", "bug", "feature_request"]
train = pd.DataFrame({
    "text": ["I was charged twice", "refund my last invoice", "card payment failed",
             "app crashes on save", "error 500 when I log in", "screen freezes on upload",
             "please add dark mode", "can you support CSV export", "add a Slack integration"],
    "label": ["billing"] * 3 + ["bug"] * 3 + ["feature_request"] * 3,
})
test = pd.DataFrame({
    "text": ["double charge on my card", "crash after the update", "add export to PDF"],
    "label": labels,
})

# Trained classifier: metrics, predictions and the fitted sklearn Pipeline
res = run_baseline(train, test, labels=labels)
print(res["macro_f1"], res["pipeline"].predict(["why was I billed twice?"]))

# LLM: few-shot examples are (text, reasoning, label), required for few_shot_cot with
# custom labels. The newsgroup examples are never used for them.
examples = [
    ("I was charged twice this month.", "Payment problem.", "billing"),
    ("The app crashes when I tap save.", "Something is broken.", "bug"),
    ("Please add a dark mode.", "Asks for something new.", "feature_request"),
]

def progress(done, total, prompt_tokens, completion_tokens):
    print(f"{done}/{total} rows, {prompt_tokens + completion_tokens} tokens")
    return prompt_tokens < 50_000  # returning False stops; remaining rows become NOT_RUN

try:
    client, model = make_client()  # reads OPENAI_API_KEY, OPENAI_BASE_URL, EVAL_MODEL
except MissingAPIKeyError as e:
    raise SystemExit(f"ERROR: {e}")

llm = evaluate_llm(test, client, model, "few_shot_cot", labels=labels,
                   few_shot_examples=examples, on_progress=progress)
print(llm["macro_f1"], llm["n_not_run"], llm["api_error_rate"])
```

Also label-aware: `bootstrap_f1_ci`, `paired_bootstrap_f1_diff_ci`, `add_ci` and
`add_paired_diff` in `analyze`, and `combine` and `score_rate` in `hybrid`; each takes an
optional `labels=`. `evaluate_llm` raises `ValueError` for empty or duplicate labels, a
few-shot example with an unknown label, or `few_shot_cot` with custom labels and no
examples. A run stopped through `on_progress` is never counted as complete.

Bootstrap CIs need a real test set. Macro F1 is computed over every label, so on a handful
of tickets many resamples miss a label entirely and score it 0.

## Artifacts

| File | Contents |
|---|---|
| [`artifacts/eval_summary.md`](artifacts/eval_summary.md) | Readable report: results table with paired deltas, recommendation, per-class baseline report |
| [`artifacts/eval_report.json`](artifacts/eval_report.json) | Every metric, CI, paired CI and token count, in machine-readable form |
| [`artifacts/misclassifications.csv`](artifacts/misclassifications.csv) | Each ticket that any system got wrong, with each system's prediction and any error detail |
| [`artifacts/hybrid_summary.md`](artifacts/hybrid_summary.md) | Hybrid router sweep: F1, paired deltas, accuracy on routed tickets, latency and cost for each routing rate |
| [`artifacts/hybrid_report.json`](artifacts/hybrid_report.json) | The same sweep plus thresholds, in machine-readable form |
| [`artifacts/hybrid_tradeoff.png`](artifacts/hybrid_tradeoff.png) | Chart: macro F1 against LLM cost and against p95 latency |
| [`artifacts/hybrid_predictions.csv`](artifacts/hybrid_predictions.csv) | Each ticket's classifier answer, confidence and latency, plus the LLM answer if it was routed. Lets `--rescore` rebuild every hybrid artifact without API calls. |

The committed artifacts come from full runs on 2026-12-20 with `test_per_class=75`:
`analyze.py` with both models, and `hybrid.py` with the 70B. The baseline rows of the eval
artifacts were regenerated on 2026-12-21 with `--baseline-only`, reusing the 2026-12-20
LLM results unchanged. Running `analyze.py` with the default `--out-dir` again overwrites them.
