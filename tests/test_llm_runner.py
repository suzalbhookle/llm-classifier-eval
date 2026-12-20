import json
import math

import openai
import pytest
from pydantic import ValidationError

from conftest import FakeClient, api_error, completion, connection_error
from llm_classifier_eval.llm_runner import (
    API_ERROR,
    SCHEMA_FAILURE,
    FewShotOutput,
    ZeroShotOutput,
    evaluate_llm,
)

# --- Schema validation -------------------------------------------------------


@pytest.mark.parametrize(
    "label", ["hardware_support", "os_software", "automotive", "medical_info"]
)
def test_zero_shot_accepts_every_valid_label(label):
    assert ZeroShotOutput.model_validate_json(json.dumps({"label": label})).label == label


@pytest.mark.parametrize(
    "raw",
    [
        '{"label": "None of the above"}',  # seen in a real run
        '{"label": "Hardware_Support"}',  # case matters
        '{"category": "automotive"}',  # wrong key
        "{}",
        "",  # empty completion
        "not json",
        '```json\n{"label": "automotive"}\n```',  # markdown fence is not valid JSON
    ],
)
def test_zero_shot_rejects_invalid_output(raw):
    with pytest.raises(ValidationError):
        ZeroShotOutput.model_validate_json(raw)


def test_few_shot_requires_reasoning():
    with pytest.raises(ValidationError):
        FewShotOutput.model_validate_json('{"label": "automotive"}')
    ok = FewShotOutput.model_validate_json('{"reasoning": "cars", "label": "automotive"}')
    assert ok.label == "automotive"


# --- evaluate_llm error handling --------------------------------------------


def _ok(label):
    return completion(json.dumps({"label": label}))


def test_all_correct(test_df, no_sleep):
    client = FakeClient([_ok(lbl) for lbl in test_df["label"]])
    res = evaluate_llm(test_df, client, "m", "zero_shot", sleep_sec=0)
    assert res["macro_f1"] == 1.0
    assert res["api_error_rate"] == 0 and res["schema_failure_rate"] == 0
    assert res["prompt_tokens"] == 40 and res["completion_tokens"] == 8
    # Determinism and portability rules
    assert client.last_kwargs["temperature"] == 0.0
    assert client.last_kwargs["response_format"] == {"type": "json_object"}


def test_schema_failure_counts_as_wrong_and_keeps_latency(test_df, no_sleep):
    client = FakeClient(
        [
            _ok("hardware_support"),
            completion('{"label": "None of the above"}'),
            _ok("automotive"),
            _ok("medical_info"),
        ]
    )
    res = evaluate_llm(test_df, client, "m", "zero_shot", sleep_sec=0)
    assert res["predictions"][1] == SCHEMA_FAILURE
    assert res["schema_failure_rate"] == 0.25
    assert res["api_error_rate"] == 0
    assert res["n_scored"] == 4  # schema failures stay in the score
    assert res["macro_f1"] < 1.0
    assert "None of the above" in res["error_details"][1]


def test_api_error_is_not_scored_and_has_no_latency(test_df, no_sleep, monkeypatch):
    # Make every successful request take exactly 100 ms
    ticks = iter([0.0, 0.1, 0.2, 0.2, 0.3, 0.4, 0.5, 0.6])
    monkeypatch.setattr("llm_classifier_eval.llm_runner.time.perf_counter", lambda: next(ticks))
    client = FakeClient(
        [_ok("hardware_support"), connection_error(), _ok("automotive"), _ok("medical_info")]
    )
    res = evaluate_llm(test_df, client, "m", "zero_shot", sleep_sec=0)
    assert res["predictions"][1] == API_ERROR
    assert res["api_error_rate"] == 0.25
    assert res["schema_failure_rate"] == 0
    assert res["n_scored"] == 3
    # The 3 answered rows are all correct; the API error does not drag F1 down
    assert res["macro_f1"] == pytest.approx(0.75)  # os_software class has no scored rows
    assert res["macro_precision"] == pytest.approx(0.75)
    assert res["p50_latency_ms"] == pytest.approx(100.0)


def test_rate_limit_retries_with_exponential_backoff(test_df, no_sleep):
    rl = lambda: api_error(openai.RateLimitError, 429)  # noqa: E731
    client = FakeClient([rl(), rl(), _ok("hardware_support")] + [_ok(lbl) for lbl in test_df["label"][1:]])
    res = evaluate_llm(test_df, client, "m", "zero_shot", sleep_sec=0, base_delay=1.0)
    assert client.calls == 6
    assert res["api_error_rate"] == 0 and res["macro_f1"] == 1.0
    assert no_sleep[:2] == [1.0, 2.0]  # 1s then 2s backoff


def test_rate_limit_exhausted_becomes_api_error(test_df, no_sleep):
    script = [api_error(openai.RateLimitError, 429) for _ in range(3)]
    script += [_ok(lbl) for lbl in test_df["label"][1:]]
    res = evaluate_llm(test_df, FakeClient(script), "m", "zero_shot", sleep_sec=0, max_retries=2)
    assert res["predictions"][0] == API_ERROR
    assert res["api_error_rate"] == 0.25


@pytest.mark.parametrize(
    "cls,status",
    [
        (openai.AuthenticationError, 401),
        (openai.PermissionDeniedError, 403),
    ],
)
def test_fatal_status_stops_early(test_df, no_sleep, cls, status):
    client = FakeClient([api_error(cls, status)])
    res = evaluate_llm(test_df, client, "m", "zero_shot", sleep_sec=0)
    assert client.calls == 1  # no requests wasted on the remaining rows
    assert res["predictions"] == [API_ERROR] * 4
    assert res["api_error_rate"] == 1.0
    assert res["n_scored"] == 0
    assert math.isnan(res["macro_f1"]) and math.isnan(res["p50_latency_ms"])


def test_transient_402_is_retried(test_df, no_sleep):
    # OpenRouter: "would exceed your available credits given your current in-flight requests"
    client = FakeClient(
        [api_error(openai.APIStatusError, 402)] + [_ok(lbl) for lbl in test_df["label"]]
    )
    res = evaluate_llm(test_df, client, "m", "zero_shot", sleep_sec=0, base_delay=1.0)
    assert client.calls == 5
    assert res["api_error_rate"] == 0 and res["macro_f1"] == 1.0


def test_persistent_402_stops_early_after_retries(test_df, no_sleep):
    client = FakeClient([api_error(openai.APIStatusError, 402) for _ in range(3)])
    res = evaluate_llm(test_df, client, "m", "zero_shot", sleep_sec=0, max_retries=2)
    assert client.calls == 3  # 1 try + 2 retries, then the rest of the run is skipped
    assert res["predictions"] == [API_ERROR] * 4
