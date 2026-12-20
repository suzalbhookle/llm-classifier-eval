import json
import os
import sys
import time
from typing import Literal

import numpy as np
import openai
from openai import OpenAI
from pydantic import BaseModel, ValidationError
from sklearn.metrics import precision_recall_fscore_support

from llm_classifier_eval.dataset import CATEGORY_MAP, load_and_split_data

Labels = Literal["hardware_support", "os_software", "automotive", "medical_info"]
Strategy = Literal["zero_shot", "few_shot_cot"]

# Sentinel predictions, kept distinct so analysis can tell them apart
API_ERROR = "API_ERROR"
SCHEMA_FAILURE = "SCHEMA_FAILURE"

# Matches the README results; override with EVAL_MODEL
DEFAULT_MODEL = "meta-llama/llama-3.1-8b-instruct"

# 401 bad key, 403 key/spend limit, 402 still failing after retries: stop the run
FATAL_STATUS = {401, 402, 403}


class ZeroShotOutput(BaseModel):
    label: Labels


class FewShotOutput(BaseModel):
    reasoning: str
    label: Labels


SYSTEM_PROMPT = (
    "You are a precise text classification engine. Classify the user message into exactly one "
    f"of these labels: {list(CATEGORY_MAP.values())}. Respond ONLY with valid JSON."
)

# One example per class so the few-shot prompt does not bias toward a subset of labels
FEW_SHOT_PREFIX = (
    "Examples:\n"
    'Text: "My Quadra monitor flickers at 75Hz and the SCSI drive fails to mount."\n'
    'Output: {"reasoning": "Mentions Mac hardware and SCSI drives.", "label": "hardware_support"}\n\n'
    'Text: "After installing the new video driver, Program Manager crashes with a GPF in win.ini."\n'
    'Output: {"reasoning": "Windows configuration and driver crash.", "label": "os_software"}\n\n'
    'Text: "The clutch on my Civic slips in third gear and the engine revs high."\n'
    'Output: {"reasoning": "Describes car drivetrain problems.", "label": "automotive"}\n\n'
    'Text: "Recurring migraine headaches accompanied by sensitivity to light."\n'
    'Output: {"reasoning": "Describes clinical symptoms.", "label": "medical_info"}\n\n'
    'Now classify this text using JSON keys "reasoning" and "label":\n'
)
ZERO_SHOT_PREFIX = 'Classify the following text using the JSON key "label":\n'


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
) -> dict:
    print(f"\nRunning {strategy.upper()} evaluation on model: {model}...")

    n_rows = len(test_df)
    prefix = FEW_SHOT_PREFIX if strategy == "few_shot_cot" else ZERO_SHOT_PREFIX
    schema = FewShotOutput if strategy == "few_shot_cot" else ZeroShotOutput

    preds: list[str] = []
    error_details: list[str | None] = []
    latencies_ms: list[float] = []
    row_latencies_ms: list[float | None] = []  # None for API errors
    api_errors = 0
    schema_failures = 0
    prompt_tokens = 0
    completion_tokens = 0

    for i, text in enumerate(test_df["text"], start=1):
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"{prefix}Text: {json.dumps(text)}"},
        ]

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
                break
            time.sleep(sleep_sec)
            continue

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

        time.sleep(sleep_sec)

    n = len(test_df)
    labels = list(CATEGORY_MAP.values())

    # Score only rows the endpoint actually answered: API errors say nothing about
    # model quality. Schema failures stay in and count as wrong.
    answered = [k for k, p in enumerate(preds) if p != API_ERROR]
    y_true = [test_df["label"].iloc[k] for k in answered]
    y_pred = [preds[k] for k in answered]
    if answered:
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, labels=labels, average="macro", zero_division=0
        )
    else:
        precision = recall = f1 = float("nan")

    def pct(q):
        return float(np.percentile(latencies_ms, q)) if latencies_ms else float("nan")

    return {
        "model": f"LLM ({model}) - {strategy}",
        "llm_model": model,
        "strategy": strategy,
        # Short unique key, used for CSV column names
        "key": f"{model.split('/')[-1]}:{strategy}",
        "n_total": n,
        "n_scored": len(answered),
        "macro_f1": float(f1),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "api_error_rate": api_errors / n,
        "schema_failure_rate": schema_failures / n,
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
        print("ERROR: Set OPENAI_API_KEY (see .env.example).")
        sys.exit(1)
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
    client, model_name = make_client()
    test_per_class = int(os.getenv("TEST_PER_CLASS", "15"))
    sleep_sec = float(os.getenv("SLEEP_SEC", "0.5"))

    _, test_df = load_and_split_data(test_per_class=test_per_class)

    for strategy in ("zero_shot", "few_shot_cot"):
        print_result(evaluate_llm(test_df, client, model_name, strategy, sleep_sec=sleep_sec))
