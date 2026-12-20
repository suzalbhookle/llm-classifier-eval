# llm-classifier-eval

**Should you train a classifier or call an LLM?** This project answers that for one
multi-class text-routing task. It runs a trained classical model and an LLM on the same
test tickets and compares them on accuracy, latency, reliability and cost.

It runs on CPU. No GPU is needed, and the LLM side works with any OpenAI-compatible
endpoint: OpenRouter, Groq, Ollama, OpenAI and others.

## TL;DR: findings

On 60 held-out tickets across 4 categories, the **trained TF-IDF + Logistic Regression
model beat `meta-llama/llama-3.1-8b-instruct`**. It was more accurate and about
**1,000× faster**, and each prediction costs nothing.

| System | Macro F1 | F1 95% CI | Precision | Recall | p50 latency | p95 latency | Schema failures |
|---|---|---|---|---|---|---|---|
| **TF-IDF + Logistic Regression** | **0.867** | [0.773, 0.943] | 0.871 | 0.867 | **0.19 ms** | **1.03 ms** | n/a |
| Llama 3.1 8B: zero-shot | 0.791 | [0.672, 0.880] | 0.821 | 0.783 | 238 ms | 453 ms | 0.0% |
| Llama 3.1 8B: few-shot CoT | 0.823 | [0.705, 0.907] | 0.862 | 0.817 | 264 ms | 351 ms | 0.0% |

**Verdict: train the classifier.** The LLM's best setup trails the baseline by 0.044 F1.
The 95% confidence intervals overlap, so with this test-set size the accuracy gap alone is
not conclusive. Latency, cost and determinism all favour the trained model, though.

Source: [`artifacts/eval_summary.md`](artifacts/eval_summary.md) and
[`artifacts/eval_report.json`](artifacts/eval_report.json).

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

Three systems classify the same test tickets:

1. **Classical baseline:** `TfidfVectorizer` (5k features, unigrams and bigrams, English
   stop words) feeding `LogisticRegression`, trained on 2,232 labeled tickets.
2. **LLM zero-shot:** the model gets the label list and must return `{"label": ...}`.
3. **LLM few-shot chain-of-thought:** the model also sees one worked example per class and
   returns `{"reasoning": ..., "label": ...}`.

Every LLM response is checked against a strict Pydantic schema, so a reply has to name one
of the four labels exactly.

### Pipeline

```
dataset.py ──► baseline.py ──┐
     │                       ├──► analyze.py ──► artifacts/
     └───────► llm_runner.py ┘
```

| Module | Responsibility |
|---|---|
| [`dataset.py`](src/llm_classifier_eval/dataset.py) | Fetches the 4 categories and cleans the text: collapses whitespace, drops texts under 40 characters, truncates to 1,200 characters. Builds a stratified test split (`test_per_class` per label, `seed=42`). |
| [`baseline.py`](src/llm_classifier_eval/baseline.py) | Trains TF-IDF + LR. Predicts **one ticket at a time** so its latency is comparable to per-request API calls. |
| [`llm_runner.py`](src/llm_classifier_eval/llm_runner.py) | Calls `client.chat.completions.create()` with `temperature=0` and JSON mode, validates with Pydantic, retries on 429 with exponential backoff, and tracks tokens. |
| [`analyze.py`](src/llm_classifier_eval/analyze.py) | Runs everything, computes bootstrap CIs, makes the recommendation, and writes the artifacts. |

## Methodology: making the comparison fair

- **No data leakage.** Newsgroup posts include headers, signatures and quoted replies, which
  often give the answer away (for example `Newsgroups: rec.autos`). Every load uses
  `remove=("headers", "footers", "quotes")`, so both systems see only the message body.
- **Same test set.** Every system classifies exactly the same 60 stratified tickets.
- **Deterministic settings.** `seed=42` for sampling and sklearn, and `temperature=0.0` for
  the LLM. See the reproducibility caveat below.
- **Infrastructure errors are kept apart from model errors.** These are two separate metrics:
  - `api_error_rate`: HTTP 429, 402 or 5xx, and connection failures. These measure the
    *provider*, so those rows are left out of F1 and latency.
  - `schema_failure_rate`: the endpoint answered, but with invalid JSON or a label outside
    the allowed set. This is a *model* failure and counts as a wrong prediction.
- **Clean latency.** Latency is recorded only for requests that got a response. Instant 429
  rejections would otherwise pull p50 and p95 down.
- **Fails fast.** HTTP 401, 402 or 403 (bad key, no credits, spend limit) stops a strategy
  at once instead of using up the remaining requests.
- **Honest uncertainty.** With only 15 tickets per class, one ticket moves recall by about
  7 points. `analyze.py` reports 1,000-sample bootstrap 95% CIs for macro F1. It declares a
  winner on accuracy only if the gap is over 0.03 **and** the CIs don't overlap.

## Detailed findings

### 1. Accuracy

The baseline scored best on all three macro metrics. Few-shot CoT improved on zero-shot
(+0.032 F1, +0.041 precision) at the cost of about 1.7× the prompt tokens.

Baseline per-class results:

```
                  precision    recall  f1-score   support
hardware_support       0.76      0.87      0.81        15
     os_software       0.85      0.73      0.79        15
      automotive       0.88      0.93      0.90        15
    medical_info       1.00      0.93      0.97        15
```

`medical_info` and `automotive` have distinctive vocabulary and are easy. Most of the
difficulty is in the two computing categories.

### 2. Where each system goes wrong

[`artifacts/misclassifications.csv`](artifacts/misclassifications.csv) lists the 19
tickets that at least one system got wrong. They break down like this:

| System | Errors (of 60) | Most common wrong prediction |
|---|---|---|
| TF-IDF + LR | 8 | 5 of 8 are Mac ↔ Windows confusions, in both directions |
| LLM zero-shot | 13 | `hardware_support` (8 of 13), mostly true `os_software` tickets |
| LLM few-shot CoT | 11 | `hardware_support` (9 of 11), mostly true `os_software` tickets |

- **The LLM over-predicts `hardware_support`.** For a general-purpose model, a Windows
  driver or printer problem *sounds* like hardware. The boundary in this dataset is really
  "Mac vs Windows", not "hardware vs software". The trained model learns that convention
  from the labels, and a zero-shot prompt can't know it.
- **All three systems got 4 tickets wrong.** Many of them are short or off-topic posts
  (newsgroup chatter, quoted fragments) with little signal for any method. This is the
  dataset's noise floor.
- **The baseline's errors run in both directions.** It confuses Mac and Windows tickets
  both ways (2 one way, 3 the other), with no systematic bias toward one label.

### 3. Latency

| System | p50 | p95 |
|---|---|---|
| TF-IDF + LR (in-process CPU) | 0.19 ms | 1.03 ms |
| LLM zero-shot (network round trip) | 238 ms | 453 ms |
| LLM few-shot CoT (network round trip) | 264 ms | 351 ms |

The trained model answers in a fraction of a millisecond and needs no network. The LLM's
latency is mostly network and provider queueing, so it varies with load.

### 4. Cost and reliability

| Strategy | Prompt tokens | Completion tokens | API errors | Schema failures |
|---|---|---|---|---|
| Zero-shot | 13,956 | 615 | 0.0% | 0.0% |
| Few-shot CoT | 23,676 | 1,682 | 0.0% | 0.0% |

That is about 233 prompt tokens per ticket for zero-shot and about 395 for few-shot,
charged on every prediction. The baseline's only cost is training, which takes a few
seconds on a laptop CPU.

In an earlier run of the same setup, the few-shot model once answered with
`"label": "None of the above"`, which was correctly recorded as a schema failure. Even at
temperature 0, an LLM can step outside the label set. A trained classifier can't.

### When an LLM *would* be the right choice

These results don't mean "never use an LLM". An LLM makes sense when:

- **you have no labeled data,** or too little to train on. The baseline used 2,232 labels.
- **the label set changes often,** because changing a prompt is cheaper than relabeling
  and retraining.
- **you need an explanation** for each decision (the `reasoning` field from few-shot CoT).
- **the classes depend on world knowledge,** not on vocabulary that a bag of words picks up.

When you have labeled data and stable categories, as here, the trained model wins.

## Limitations

- **Small test set.** 60 tickets give wide CIs. For a firmer answer, run
  `--test-per-class 50`.
- **One LLM.** Only an 8B open model was tested. Bigger models (GPT-4-class, Claude, Llama
  70B) may close the gap, at a higher cost per token and with more latency.
- **LLM results are not perfectly reproducible.** Few-shot F1 was 0.813 in one run and 0.823
  in another, even at temperature 0. OpenRouter can send the same model to different
  backend providers. To reduce this, pin a provider.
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
| `uv run python -m llm_classifier_eval.dataset` | Checks that the data loads and splits correctly |
| `uv run python -m llm_classifier_eval.baseline` | Trains and scores the classical baseline only |
| `uv run --env-file .env python -m llm_classifier_eval.llm_runner` | Runs the two LLM strategies only |
| `uv run --env-file .env python -m llm_classifier_eval.analyze --test-per-class 3` | **Smoke test** (12 tickets): run this first to check the API key and prompts |
| `uv run --env-file .env python -m llm_classifier_eval.analyze` | Full run that writes `artifacts/` |
| `uv run python -m llm_classifier_eval.analyze --skip-llm` | Baseline-only report, no API calls |

`analyze.py` options: `--test-per-class N` (default 15) and `--sleep-sec S` (pause
between requests, default 0.5), plus `--skip-llm`.

### Environment variables

| Variable | Purpose |
|---|---|
| `OPENAI_API_KEY` | API key for the endpoint |
| `OPENAI_BASE_URL` | Any OpenAI-compatible URL, for example `https://openrouter.ai/api/v1` |
| `EVAL_MODEL` | Model ID, for example `meta-llama/llama-3.1-8b-instruct` |
| `SLEEP_SEC`, `TEST_PER_CLASS` | Optional pacing and test size for `llm_runner` |

Some free or small models don't support `response_format={"type": "json_object"}`. If the
schema failure rate is high, check that first.

## Artifacts

| File | Contents |
|---|---|
| [`artifacts/eval_summary.md`](artifacts/eval_summary.md) | Readable report: results table, recommendation, per-class baseline report |
| [`artifacts/eval_report.json`](artifacts/eval_report.json) | Every metric, CI and token count, in machine-readable form |
| [`artifacts/misclassifications.csv`](artifacts/misclassifications.csv) | Each ticket that any system got wrong, with each system's prediction and any error detail |

The committed artifacts come from a full run on 2026-12-20 with `test_per_class=15`.
Running `analyze.py` again overwrites them.
