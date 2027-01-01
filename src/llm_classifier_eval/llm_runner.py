import json
import os
import sys
import time
from collections.abc import Callable, Sequence
from typing import Literal

import numpy as np
import openai
from openai import OpenAI
from pydantic import BaseModel, ValidationError, create_model
from sklearn.metrics import precision_recall_fscore_support

from llm_classifier_eval.dataset import CATEGORY_MAP, load_and_split_data

Labels = Literal["hardware_support", "os_software", "automotive", "medical_info"]
Strategy = Literal["zero_shot", "few_shot_cot"]

# The demo label set; every label argument below defaults to it
DEFAULT_LABELS: tuple[str, ...] = tuple(CATEGORY_MAP.values())

# Sentinel predictions, kept distinct so analysis can tell them apart
API_ERROR = "API_ERROR"
SCHEMA_FAILURE = "SCHEMA_FAILURE"
NOT_RUN = "NOT_RUN"  # never sent: the run was stopped early through on_progress

# Rows that say nothing about model quality: left out of F1 and its CIs
UNSCORED = frozenset({API_ERROR, NOT_RUN})

# A progress callback receives (rows done, total rows, prompt tokens, completion tokens)
# so far; returning False stops the run
ProgressCallback = Callable[[int, int, int, int], "bool | None"]

# (text, reasoning, label)
FewShotExample = tuple[str, str, str]

# Matches the README results; override with EVAL_MODEL
DEFAULT_MODEL = "meta-llama/llama-3.1-8b-instruct"

# 401 bad key, 403 key/spend limit, 402 still failing after retries: stop the run
FATAL_STATUS = {401, 402, 403}


class MissingAPIKeyError(RuntimeError):
    """OPENAI_API_KEY is not set."""


class ZeroShotOutput(BaseModel):
    label: Labels


class FewShotOutput(BaseModel):
    reasoning: str
    label: Labels


# One example per class so the few-shot prompt does not bias toward a subset of labels
DEFAULT_FEW_SHOT_EXAMPLES: tuple[FewShotExample, ...] = (
    (
        "My Quadra monitor flickers at 75Hz and the SCSI drive fails to mount.",
        "Mentions Mac hardware and SCSI drives.",
        "hardware_support",
    ),
    (
        "After installing the new video driver, Program Manager crashes with a GPF in win.ini.",
        "Windows configuration and driver crash.",
        "os_software",
    ),
    (
        "The clutch on my Civic slips in third gear and the engine revs high.",
        "Describes car drivetrain problems.",
        "automotive",
    ),
    (
        "Recurring migraine headaches accompanied by sensitivity to light.",
        "Describes clinical symptoms.",
        "medical_info",
    ),
)
ZERO_SHOT_PREFIX = 'Classify the following text using the JSON key "label":\n'


def validate_labels(labels: Sequence[str] | None) -> tuple[str, ...]:
    """Return the label set to use (the demo labels when None), or raise ValueError."""
    if labels is None:
        return DEFAULT_LABELS
    if isinstance(labels, str):
        raise ValueError("labels must be a sequence of strings, not a single string")
    labels = tuple(labels)
    if not labels:
        raise ValueError("labels must not be empty")
    bad = [lbl for lbl in labels if not isinstance(lbl, str) or not lbl.strip()]
    if bad:
        raise ValueError(f"labels must be non-empty strings, got {bad!r}")
    dupes = sorted({lbl for lbl in labels if labels.count(lbl) > 1})
    if dupes:
        raise ValueError(f"duplicate labels: {dupes}")
    clash = sorted(set(labels) & {API_ERROR, SCHEMA_FAILURE, NOT_RUN})
    if clash:
        raise ValueError(f"labels may not use the reserved names {clash}")
    return labels


def build_system_prompt(labels: Sequence[str] | None = None) -> str:
    labels = validate_labels(labels)
    return (
        "You are a precise text classification engine. Classify the user message into exactly one "
        f"of these labels: {list(labels)}. Respond ONLY with valid JSON."
    )


def build_few_shot_prefix(examples: Sequence[FewShotExample]) -> str:
    """Few-shot block: each example as a Text line and the JSON Output the model should give."""
    parts = ["Examples:\n"]
    for text, reasoning, label in examples:
        parts.append(f"Text: {json.dumps(text)}\n")
        parts.append(f"Output: {json.dumps({'reasoning': reasoning, 'label': label})}\n\n")
    parts.append('Now classify this text using JSON keys "reasoning" and "label":\n')
    return "".join(parts)


def build_schemas(labels: Sequence[str] | None = None) -> tuple[type[BaseModel], type[BaseModel]]:
    """(zero-shot, few-shot) Pydantic output schemas that accept exactly these labels."""
    labels = validate_labels(labels)
    if labels == DEFAULT_LABELS:
        return ZeroShotOutput, FewShotOutput
    label_type = Literal[labels]  # type: ignore[valid-type]
    zero = create_model("ZeroShotOutput", label=(label_type, ...))
    few = create_model("FewShotOutput", reasoning=(str, ...), label=(label_type, ...))
    return zero, few


def resolve_few_shot_examples(
    labels: tuple[str, ...], examples: Sequence[FewShotExample] | None, strategy: str
) -> tuple[FewShotExample, ...]:
    """Check the examples against the labels. The demo examples are used only for the
    demo labels: custom labels never silently get newsgroup examples."""
    custom = set(labels) != set(DEFAULT_LABELS)
    if examples is None:
        if custom and strategy == "few_shot_cot":
            raise ValueError(
                "few_shot_cot with custom labels needs few_shot_examples: "
                "a list of (text, reasoning, label) tuples"
            )
        examples = () if custom else DEFAULT_FEW_SHOT_EXAMPLES
    checked = []
    for ex in examples:
        if isinstance(ex, str) or len(ex) != 3:
            raise ValueError(f"each few-shot example must be (text, reasoning, label), got {ex!r}")
        text, reasoning, label = ex
        if label not in labels:
            raise ValueError(f"few-shot example uses unknown label {label!r}; labels are {list(labels)}")
        checked.append((text, reasoning, label))
    if strategy == "few_shot_cot" and not checked:
        raise ValueError("few_shot_cot needs at least one few-shot example")
    return tuple(checked)


SYSTEM_PROMPT = build_system_prompt()
FEW_SHOT_PREFIX = build_few_shot_prefix(DEFAULT_FEW_SHOT_EXAMPLES)


def _is_retryable(e: openai.APIError) -> bool:
    # 429 rate limit, and 402 too: OpenRouter returns 402 when *in-flight* requests
    # would exceed the balance ("Retry after in-flight requests settle"). If credits
    # are really gone, the 402 persists and becomes fatal once retries run out.
    return isinstance(e, openai.RateLimitError) or getattr(e, "status_code", None) == 402


def _call_with_backoff(
    client: OpenAI, model: str, messages: list, max_retries: int, base_delay: float
):
    """Call the chat endpoint, retrying 429 and 402 with exponential backoff.

    Other errors (401, 403, 5xx, connection) are raised immediately.
    """
    for attempt in range(max_retries + 1):
        try:
            return client.chat.completions.create(
                model=model,
                temperature=0.0,
                response_format={"type": "json_object"},
                messages=messages,
            )
        except openai.APIError as e:
            if not _is_retryable(e) or attempt == max_retries:
                raise
            delay = base_delay * (2**attempt)
            status = getattr(e, "status_code", "?")
            print(f"  HTTP {status}; retry {attempt + 1}/{max_retries} in {delay:.1f}s")
            time.sleep(delay)


def evaluate_llm(
    test_df,
    client: OpenAI,
    model: str,
    strategy: Strategy,
    sleep_sec: float = 0.5,
    max_retries: int = 5,
    base_delay: float = 2.0,
    *,
    labels: Sequence[str] | None = None,
    few_shot_examples: Sequence[FewShotExample] | None = None,
    on_progress: ProgressCallback | None = None,
) -> dict:
    """Classify every row of test_df ("text", "label" columns) with the LLM and score it.

    labels defaults to the demo labels. few_shot_examples, (text, reasoning, label) tuples,
    are required for few_shot_cot with custom labels. on_progress(done, total,
    prompt_tokens, completion_tokens) runs after each row; if it returns False the run
    stops and the remaining rows are marked NOT_RUN.
    """
    if strategy not in ("zero_shot", "few_shot_cot"):
        raise ValueError(f"unknown strategy {strategy!r}; use 'zero_shot' or 'few_shot_cot'")
    labels = validate_labels(labels)
    examples = resolve_few_shot_examples(labels, few_shot_examples, strategy)
    system_prompt = build_system_prompt(labels)
    zero_schema, few_schema = build_schemas(labels)
    if strategy == "few_shot_cot":
        prefix, schema = build_few_shot_prefix(examples), few_schema
    else:
        prefix, schema = ZERO_SHOT_PREFIX, zero_schema

    print(f"\nRunning {strategy.upper()} evaluation on model: {model}...")

    n_rows = len(test_df)
    preds: list[str] = []
    error_details: list[str | None] = []
    latencies_ms: list[float] = []
    row_latencies_ms: list[float | None] = []  # None for API errors and rows not run
    api_errors = 0
    schema_failures = 0
    prompt_tokens = 0
    completion_tokens = 0

    for i, text in enumerate(test_df["text"], start=1):
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"{prefix}Text: {json.dumps(text)}"},
        ]

        fatal = False
        t0 = time.perf_counter()
        try:
            response = _call_with_backoff(client, model, messages, max_retries, base_delay)
        except openai.APIError as e:
            # Infrastructure failure: no latency recorded, not the model's fault
            api_errors += 1
            preds.append(API_ERROR)
            error_details.append(f"{type(e).__name__}: {e}"[:300])
            row_latencies_ms.append(None)
            print(f"  [{i}] API error: {type(e).__name__}")
            if getattr(e, "status_code", None) in FATAL_STATUS:
                # Auth/billing errors will not fix themselves: stop spending requests
                remaining = n_rows - i
                print(f"  Fatal HTTP {e.status_code}; skipping remaining {remaining} rows. {e}"[:400])
                api_errors += remaining
                preds.extend([API_ERROR] * remaining)
                error_details.extend(["skipped after fatal API error"] * remaining)
                row_latencies_ms.extend([None] * remaining)
                fatal = True
        else:
            latency = (time.perf_counter() - t0) * 1000
            row_latencies_ms.append(latency)
            if response.usage:
                prompt_tokens += response.usage.prompt_tokens or 0
                completion_tokens += response.usage.completion_tokens or 0

            raw_content = response.choices[0].message.content or ""
            try:
                parsed = schema.model_validate_json(raw_content)
                preds.append(parsed.label)
                error_details.append(None)
                latencies_ms.append(latency)
            except (ValidationError, json.JSONDecodeError) as e:
                # Model failure: the endpoint answered, but not in the contract we asked for
                schema_failures += 1
                preds.append(SCHEMA_FAILURE)
                error_details.append(f"{type(e).__name__}: {raw_content[:200]!r}")
                latencies_ms.append(latency)

        keep_going = True
        if on_progress is not None:
            keep_going = on_progress(i, n_rows, prompt_tokens, completion_tokens) is not False
        if fatal:
            break
        if not keep_going:
            remaining = n_rows - i
            if remaining:
                print(f"  Stopped by on_progress after {i}/{n_rows} rows; {remaining} not run.")
                preds.extend([NOT_RUN] * remaining)
                error_details.extend(["not run: stopped by on_progress"] * remaining)
                row_latencies_ms.extend([None] * remaining)
            break

        time.sleep(sleep_sec)

    n = n_rows
    n_not_run = preds.count(NOT_RUN)
    n_attempted = n - n_not_run

    # Score only rows the endpoint actually answered: API errors and rows never sent say
    # nothing about model quality. Schema failures stay in and count as wrong.
    answered = [k for k, p in enumerate(preds) if p not in UNSCORED]
    y_true = [test_df["label"].iloc[k] for k in answered]
    y_pred = [preds[k] for k in answered]
    if answered:
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, labels=list(labels), average="macro", zero_division=0
        )
    else:
        precision = recall = f1 = float("nan")

    def pct(q):
        return float(np.percentile(latencies_ms, q)) if latencies_ms else float("nan")

    def rate(count):
        # Over the rows actually attempted, so stopping early does not dilute the rate
        return count / n_attempted if n_attempted else float("nan")

    return {
        "model": f"LLM ({model}) - {strategy}",
        "llm_model": model,
        "strategy": strategy,
        # Short unique key, used for CSV column names
        "key": f"{model.split('/')[-1]}:{strategy}",
        "n_total": n,
        "n_scored": len(answered),
        "n_not_run": n_not_run,
        "macro_f1": float(f1),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "api_error_rate": rate(api_errors),
        "schema_failure_rate": rate(schema_failures),
        "p50_latency_ms": pct(50),
        "p95_latency_ms": pct(95),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "predictions": preds,
        "error_details": error_details,
        "row_latencies_ms": row_latencies_ms,
    }


def make_client() -> tuple[OpenAI, str]:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise MissingAPIKeyError("Set OPENAI_API_KEY (see .env.example).")
    model_name = os.getenv("EVAL_MODEL", DEFAULT_MODEL)
    # Let the SDK do no retries of its own so our backoff and error counts are accurate
    client = OpenAI(api_key=api_key, base_url=os.getenv("OPENAI_BASE_URL"), max_retries=0)
    return client, model_name


def print_result(res: dict) -> None:
    print(f"\n--- {res['model']} ---")
    print(f"Scored:              {res['n_scored']}/{res['n_total']}")
    print(f"Macro F1 Score:      {res['macro_f1']:.4f}")
    print(f"API Error Rate:      {res['api_error_rate']:.1%}")
    print(f"Schema Failure Rate: {res['schema_failure_rate']:.1%}")
    print(f"p50 Latency:         {res['p50_latency_ms']:.2f} ms")
    print(f"p95 Latency:         {res['p95_latency_ms']:.2f} ms")


if __name__ == "__main__":
    try:
        client, model_name = make_client()
    except MissingAPIKeyError as e:
        print(f"ERROR: {e}")
        sys.exit(1)
    test_per_class = int(os.getenv("TEST_PER_CLASS", "15"))
    sleep_sec = float(os.getenv("SLEEP_SEC", "0.5"))

    _, test_df = load_and_split_data(test_per_class=test_per_class)

    for strategy in ("zero_shot", "few_shot_cot"):
        print_result(evaluate_llm(test_df, client, model_name, strategy, sleep_sec=sleep_sec))
