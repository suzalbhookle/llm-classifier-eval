# llm-classifier-eval

**Should you train a classifier or call an LLM?** This project answers that for one
multi-class text-routing task. It runs a trained classical model and two LLMs on the same
300 test tickets and compares them on accuracy (with confidence intervals), latency,
reliability and cost.

It runs on CPU. No GPU is needed, and the LLM side works with any OpenAI-compatible
endpoint: OpenRouter, Groq, Ollama, OpenAI and others.

## TL;DR: findings

| System | Macro F1 | ΔF1 vs baseline (paired 95% CI) | p50 latency | Cost / 1k tickets* |
|---|---|---|---|---|
| **TF-IDF + Logistic Regression** | 0.872 | n/a | **0.18 ms** | **$0** |
| Llama 3.1 8B, zero-shot | 0.829 | −0.044 [−0.092, +0.005] | 238 ms | $0.013 |
| Llama 3.1 8B, few-shot CoT | 0.861 | −0.011 [−0.062, +0.032] | 273 ms | $0.022 |
| Llama 3.3 70B, zero-shot | 0.864 | −0.008 [−0.051, +0.035] | 773 ms | $0.138 |
| **Llama 3.3 70B, few-shot CoT** | **0.922** | **+0.050 [+0.011, +0.087]** | 1,181 ms | $0.253 |

<sub>*Computed from measured token usage and OpenRouter's listed prices on 2026-12-20.</sub>

- **The 8B model never beats the trained classifier.** Zero-shot is worse, and few-shot is
  statistically tied with it while being about 1,500× slower and paid per request.
- **The 70B model zero-shot is also only a tie.** A bigger model alone doesn't win.
- **The 70B model with few-shot CoT is the only setup that wins,** by +0.050 macro F1. It is
  significant: the paired 95% CI excludes zero. It fixes 26 of the baseline's 38 errors and
  makes 12 new ones. But it is about **6,700× slower** (1.2 s vs 0.18 ms per ticket) and
  costs about $0.25 per 1,000 tickets.

**Verdict: it depends on your latency and cost budget.** For high-volume or real-time
routing, train the classifier. It is nearly as accurate, about 6,700× faster and free to run.
Pay for a large LLM with few-shot prompting only when a misrouted ticket costs more than the
call, and a second or so of latency is acceptable. Small LLMs are not worth it for this
task: the trained model matches or beats them on every axis.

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

Five systems classify the same 300 test tickets (75 per class):

1. **Classical baseline:** `TfidfVectorizer` (5k features, unigrams and bigrams, English
   stop words) feeding `LogisticRegression`, trained on 2,232 labeled tickets.
2. **LLM zero-shot** (8B and 70B): the model gets the label list and must return
   `{"label": ...}`.
3. **LLM few-shot chain-of-thought** (8B and 70B): the model also sees one worked example
   per class and returns `{"reasoning": ..., "label": ...}`.

Every LLM response is checked against a strict Pydantic schema, so a reply has to name one
of the four labels exactly. The baseline is also scored on the **full test split** of
1,489 tickets, since it costs nothing to run: macro F1 0.868 [0.850, 0.885]. That matches
its score on the 300-ticket sample.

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
  the baseline's 38 errors. That suggests a hybrid design: use the classifier, and send only
  its low-confidence tickets to the LLM. This is a natural next experiment.
- **7 tickets defeat all five systems.** They are mostly off-topic chatter or fragments
  ("Except the drivers.", an atheism argument filed under `sci.med`). This is the dataset's
  noise floor.
- **One schema failure in 1,200 LLM calls.** The 70B few-shot got a Greek-recipe post (filed
  under `sci.med`) and returned a reasoning string with an empty label. Even a strong model
  at temperature 0 can step outside the label set. A trained classifier can't.

### 3. Latency

| System | p50 | p95 |
|---|---|---|
| TF-IDF + LR (in-process CPU) | 0.18 ms | 0.23 ms |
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
| `uv run pytest` | Runs the test suite (37 tests, no network) |
| `uv run python -m llm_classifier_eval.dataset` | Checks that the data loads and splits correctly |
| `uv run python -m llm_classifier_eval.baseline` | Trains and scores the classical baseline only |
| `uv run --env-file .env python -m llm_classifier_eval.analyze --test-per-class 3 --out-dir /tmp/smoke` | **Smoke test** (12 tickets): run this first to check the key and prompts without touching `artifacts/` |
| `uv run --env-file .env python -m llm_classifier_eval.analyze --test-per-class 75 --models meta-llama/llama-3.1-8b-instruct,meta-llama/llama-3.3-70b-instruct` | Reproduces the committed results |
| `uv run python -m llm_classifier_eval.analyze --skip-llm` | Baseline-only report, no API calls |

`analyze.py` options:
- `--test-per-class N` (default 15).
- `--models a,b` (default `$EVAL_MODELS`, then `$EVAL_MODEL`).
- `--sleep-sec S` (pause between requests, default 0.5).
- `--out-dir DIR` (default `artifacts`).
- `--skip-llm`.

### Environment variables

| Variable | Purpose |
|---|---|
| `OPENAI_API_KEY` | API key for the endpoint |
| `OPENAI_BASE_URL` | Any OpenAI-compatible URL, for example `https://openrouter.ai/api/v1` |
| `EVAL_MODEL` | Default model ID, for example `meta-llama/llama-3.1-8b-instruct` |
| `EVAL_MODELS` | Optional comma-separated list to compare several models in one run |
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
- bootstrap and paired CIs, and the verdict logic.

Every API call is faked, so the suite is free and runs offline.

## Artifacts

| File | Contents |
|---|---|
| [`artifacts/eval_summary.md`](artifacts/eval_summary.md) | Readable report: results table with paired deltas, recommendation, per-class baseline report |
| [`artifacts/eval_report.json`](artifacts/eval_report.json) | Every metric, CI, paired CI and token count, in machine-readable form |
| [`artifacts/misclassifications.csv`](artifacts/misclassifications.csv) | Each ticket that any system got wrong, with each system's prediction and any error detail |

The committed artifacts come from a full run on 2026-12-20: `test_per_class=75`, both
models. Running `analyze.py` with the default `--out-dir` again overwrites them.
