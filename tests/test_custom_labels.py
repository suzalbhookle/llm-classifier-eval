"""The library works for any label set, and the demo defaults are unchanged."""

import json
import math
import runpy
import sys

import numpy as np
import pandas as pd
import pytest

from conftest import FakeClient, completion, connection_error
from llm_classifier_eval import analyze, hybrid, llm_runner
from llm_classifier_eval.analyze import (
    add_ci,
    add_paired_diff,
    bootstrap_f1_ci,
    is_complete,
    paired_bootstrap_f1_diff_ci,
    recommend,
    slim,
)
from llm_classifier_eval.baseline import run_baseline
from llm_classifier_eval.hybrid import combine, score_rate
from llm_classifier_eval.llm_runner import (
    API_ERROR,
    FEW_SHOT_PREFIX,
    NOT_RUN,
    SCHEMA_FAILURE,
    SYSTEM_PROMPT,
    MissingAPIKeyError,
    build_schemas,
    evaluate_llm,
    make_client,
)

CUSTOM = ["billing", "bug", "feature_request"]
EXAMPLES = [
    ("I was charged twice this month.", "Payment problem.", "billing"),
    ("The app crashes when I tap save.", "Something is broken.", "bug"),
    ('Please add a "dark mode".', "Asks for something new.", "feature_request"),
]


@pytest.fixture
def tickets():
    return pd.DataFrame(
        {
            "text": ["refund my invoice", "app crashes on login", "add export to csv", "double charge"],
            "label": ["billing", "bug", "feature_request", "billing"],
        }
    )


def _answer(label, reasoning=None):
    body = {"label": label} if reasoning is None else {"reasoning": reasoning, "label": label}
    return completion(json.dumps(body))


# --- Defaults are byte-for-byte what they were ------------------------------------------

OLD_SYSTEM_PROMPT = (
    "You are a precise text classification engine. Classify the user message into exactly one "
    "of these labels: ['hardware_support', 'os_software', 'automotive', 'medical_info']. "
    "Respond ONLY with valid JSON."
)
OLD_FEW_SHOT_PREFIX = (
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


def test_default_prompts_are_unchanged():
    assert SYSTEM_PROMPT == OLD_SYSTEM_PROMPT
    assert FEW_SHOT_PREFIX == OLD_FEW_SHOT_PREFIX


def test_default_run_sends_the_old_prompts(test_df, no_sleep):
    client = FakeClient([_answer(lbl, "r") for lbl in test_df["label"]])
    evaluate_llm(test_df, client, "m", "few_shot_cot", sleep_sec=0)
    system, user = client.last_kwargs["messages"]
    assert system["content"] == OLD_SYSTEM_PROMPT
    assert user["content"] == OLD_FEW_SHOT_PREFIX + 'Text: "migraine"'


# --- Baseline ----------------------------------------------------------------------------


def test_baseline_with_custom_labels_and_returned_pipeline():
    train = pd.DataFrame(
        {
            "text": ["refund invoice charge payment", "invoice payment refund card", "charged card twice refund"]
            + ["crash error freeze bug", "error crash stack trace", "app freeze crash button"]
            + ["please add export feature", "feature request add dark mode", "add new export option"],
            "label": ["billing"] * 3 + ["bug"] * 3 + ["feature_request"] * 3,
        }
    )
    test = pd.DataFrame(
        {"text": ["refund my payment", "crash on start", "add export"], "label": CUSTOM}
    )
    res = run_baseline(train, test, labels=CUSTOM)
    assert res["macro_f1"] == 1.0  # with the demo labels this used to be silently 0.0
    assert res["predictions"] == CUSTOM
    assert list(res["pipeline"].predict(["card refund please"])) == ["billing"]
    assert "feature_request" in res["classification_report"]

    # The fitted pipeline must never reach the JSON report
    out = slim(res)
    assert "pipeline" not in out and "predictions" not in out
    assert "Pipeline" not in json.dumps(out, default=str)


def test_baseline_rejects_empty_labels():
    df = pd.DataFrame({"text": ["a b c", "d e f"], "label": ["x", "y"]})
    with pytest.raises(ValueError, match="empty"):
        run_baseline(df, df, labels=[])


# --- Bootstrap ---------------------------------------------------------------------------


def test_bootstrap_with_custom_labels():
    y = CUSTOM * 10
    assert bootstrap_f1_ci(y, y, labels=CUSTOM) == (1.0, 1.0)
    assert bootstrap_f1_ci(y, y) == (0.0, 0.0)  # demo labels: why `labels` is needed
    noisy = ["bug"] * 8 + y[8:]  # 5 billing / feature_request tickets now wrong
    lo, hi = paired_bootstrap_f1_diff_ci(y, y, noisy, labels=CUSTOM)
    assert 0 < lo <= hi


def test_add_ci_and_paired_diff_pass_labels(tickets):
    # Enough rows that every label is in every resample (a missing label scores 0)
    tickets = pd.concat([tickets] * 10, ignore_index=True)
    base = {"predictions": tickets["label"].tolist()}
    res = {"predictions": tickets["label"].tolist()}
    add_ci(res, tickets, labels=CUSTOM)
    add_paired_diff(res, base, tickets, labels=CUSTOM)
    assert res["macro_f1_ci95"] == (1.0, 1.0)
    assert res["f1_diff_vs_baseline_ci95"] == (0.0, 0.0)


# --- LLM runner with custom labels -------------------------------------------------------


def test_zero_shot_with_custom_labels(tickets, no_sleep):
    client = FakeClient([_answer(lbl) for lbl in tickets["label"]])
    res = evaluate_llm(tickets, client, "m", "zero_shot", sleep_sec=0, labels=CUSTOM)
    assert res["macro_f1"] == 1.0 and res["schema_failure_rate"] == 0
    system = client.last_kwargs["messages"][0]["content"]
    assert "['billing', 'bug', 'feature_request']" in system


def test_custom_schema_rejects_demo_labels(tickets, no_sleep):
    client = FakeClient([_answer("hardware_support")] + [_answer(lbl) for lbl in tickets["label"][1:]])
    res = evaluate_llm(tickets, client, "m", "zero_shot", sleep_sec=0, labels=CUSTOM)
    assert res["predictions"][0] == SCHEMA_FAILURE
    zero, few = build_schemas(CUSTOM)
    assert zero.model_validate_json('{"label": "bug"}').label == "bug"
    assert few.model_validate_json('{"reasoning": "x", "label": "billing"}').label == "billing"


def test_few_shot_with_custom_examples_never_uses_newsgroup_examples(tickets, no_sleep):
    client = FakeClient([_answer(lbl, "r") for lbl in tickets["label"]])
    res = evaluate_llm(
        tickets, client, "m", "few_shot_cot", sleep_sec=0, labels=CUSTOM, few_shot_examples=EXAMPLES
    )
    assert res["macro_f1"] == 1.0
    user = client.last_kwargs["messages"][1]["content"]
    assert 'Text: "I was charged twice this month."' in user
    assert 'Text: "Please add a \\"dark mode\\"."' in user  # quotes are escaped
    assert "Quadra" not in user and "hardware_support" not in user


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"labels": []}, "empty"),
        ({"labels": ["bug", "bug"]}, "duplicate"),
        ({"labels": "bug"}, "single string"),
        ({"labels": ["bug", ""]}, "non-empty strings"),
        ({"labels": ["bug", "API_ERROR"]}, "reserved"),
        ({"labels": CUSTOM, "few_shot_examples": [("t", "r", "refund")]}, "unknown label 'refund'"),
        ({"labels": CUSTOM, "few_shot_examples": [("t", "billing")]}, r"\(text, reasoning, label\)"),
    ],
)
def test_invalid_labels_or_examples_raise(tickets, kwargs, match):
    with pytest.raises(ValueError, match=match):
        evaluate_llm(tickets, FakeClient([]), "m", "zero_shot", sleep_sec=0, **kwargs)


def test_few_shot_with_custom_labels_requires_examples(tickets):
    client = FakeClient([])
    with pytest.raises(ValueError, match="needs few_shot_examples"):
        evaluate_llm(tickets, client, "m", "few_shot_cot", sleep_sec=0, labels=CUSTOM)
    with pytest.raises(ValueError, match="at least one"):
        evaluate_llm(tickets, client, "m", "few_shot_cot", sleep_sec=0, labels=CUSTOM, few_shot_examples=[])
    assert client.calls == 0  # validated before any request


def test_unknown_strategy_raises(tickets):
    with pytest.raises(ValueError, match="unknown strategy"):
        evaluate_llm(tickets, FakeClient([]), "m", "one_shot", sleep_sec=0)


# --- on_progress and early stopping ------------------------------------------------------


def test_on_progress_reports_every_row_with_token_totals(tickets, no_sleep):
    calls = []
    client = FakeClient([_answer(lbl) for lbl in tickets["label"]])
    res = evaluate_llm(
        tickets, client, "m", "zero_shot", sleep_sec=0, labels=CUSTOM,
        on_progress=lambda *a: calls.append(a),  # returns None: keep going
    )
    assert calls == [(1, 4, 10, 2), (2, 4, 20, 4), (3, 4, 30, 6), (4, 4, 40, 8)]
    assert res["n_not_run"] == 0 and is_complete(res)


def test_on_progress_is_called_after_api_errors(tickets, no_sleep):
    calls = []
    client = FakeClient([connection_error()] + [_answer(lbl) for lbl in tickets["label"][1:]])
    evaluate_llm(tickets, client, "m", "zero_shot", sleep_sec=0, labels=CUSTOM,
                 on_progress=lambda *a: calls.append(a))
    assert [c[0] for c in calls] == [1, 2, 3, 4]
    assert calls[0] == (1, 4, 0, 0)  # an API error uses no tokens


def test_early_stop_marks_not_run(tickets, no_sleep):
    client = FakeClient([_answer(lbl) for lbl in tickets["label"]])
    res = evaluate_llm(
        tickets, client, "m", "zero_shot", sleep_sec=0, labels=CUSTOM,
        on_progress=lambda done, total, p, c: done < 2,  # False after the 2nd row
    )
    assert client.calls == 2
    assert res["predictions"] == ["billing", "bug", NOT_RUN, NOT_RUN]
    assert res["n_not_run"] == 2 and res["n_scored"] == 2
    assert res["api_error_rate"] == 0.0  # NOT_RUN is not an API error
    assert res["error_details"][2].startswith("not run")
    assert res["row_latencies_ms"][2:] == [None, None]
    assert res["prompt_tokens"] == 20
    # Scored on the 2 answered rows only, and never treated as complete
    assert not is_complete(res)
    add_ci(res, tickets, labels=CUSTOM)
    assert not math.isnan(res["macro_f1_ci95"][0])


def test_error_rates_use_attempted_rows_after_an_early_stop(tickets, no_sleep):
    client = FakeClient([connection_error(), _answer("bug")])
    res = evaluate_llm(tickets, client, "m", "zero_shot", sleep_sec=0, labels=CUSTOM,
                       on_progress=lambda done, *_: done < 2)
    assert res["predictions"] == [API_ERROR, "bug", NOT_RUN, NOT_RUN]
    assert res["api_error_rate"] == 0.5  # 1 of 2 attempted, not 1 of 4


def test_stopping_on_the_last_row_leaves_nothing_not_run(tickets, no_sleep):
    client = FakeClient([_answer(lbl) for lbl in tickets["label"]])
    res = evaluate_llm(tickets, client, "m", "zero_shot", sleep_sec=0, labels=CUSTOM,
                       on_progress=lambda done, total, *_: done < total)
    assert res["n_not_run"] == 0 and NOT_RUN not in res["predictions"]


def test_stopped_run_is_excluded_from_the_verdict():
    def run(f1, n_not_run, model):
        return {"model": model, "macro_f1": f1, "macro_f1_ci95": (f1 - 0.02, f1 + 0.02),
                "f1_diff_vs_baseline_ci95": (f1 - 0.87, f1 - 0.83), "p50_latency_ms": 200.0,
                "api_error_rate": 0.0, "schema_failure_rate": 0.0,
                "n_scored": 100 - n_not_run, "n_total": 100, "n_not_run": n_not_run}

    base = run(0.85, 0, "baseline")
    out = "\n".join(recommend(base, [run(0.99, 60, "stopped"), run(0.80, 0, "full")]))
    assert "**full**" in out
    assert "Excluded **stopped**" in out and "60 tickets not run" in out


# --- Router ------------------------------------------------------------------------------


def test_combine_and_score_rate_with_custom_labels():
    base = ["billing", "billing", "bug"]
    llm_preds = [None, "feature_request", NOT_RUN]
    routed = [False, True, True]
    assert combine(base, llm_preds, routed, labels=CUSTOM) == (["billing", "feature_request", "bug"], 1)
    # With the demo labels a valid custom answer would be rejected
    assert combine(base, llm_preds, routed)[0][1] == "billing"

    # Repeat the 3 tickets so every label is in every bootstrap resample
    y = np.array(["billing", "feature_request", "bug"] * 10)
    llm = {"preds": llm_preds * 10, "latency": [None, 800.0, None] * 10}
    conf = np.array([0.9, 0.3, 0.4] * 10)
    r = score_rate(0.5, 0.5, y, base * 10, np.full(30, 0.2), conf, llm, (100, 10), labels=CUSTOM)
    assert r["accuracy"] == 1.0 and r["macro_f1"] == 1.0
    assert r["macro_f1_ci95"] == (1.0, 1.0)
    assert r["f1_diff_vs_baseline_ci95"][0] > 0  # the LLM fixed the classifier's misses
    assert r["llm_fallbacks"] == 10  # each NOT_RUN ticket fell back to the classifier


# --- Missing API key ---------------------------------------------------------------------


def test_make_client_raises_without_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(MissingAPIKeyError, match="OPENAI_API_KEY"):
        make_client()


def test_analyze_cli_exits_cleanly_without_key(monkeypatch, capsys):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(sys, "argv", ["analyze"])
    monkeypatch.setattr(analyze, "load_and_split_data", lambda **_: pytest.fail("loaded data before key check"))
    with pytest.raises(SystemExit) as exc:
        analyze.main()
    assert exc.value.code == 1
    assert capsys.readouterr().out.strip() == "ERROR: Set OPENAI_API_KEY (see .env.example)."


def test_hybrid_cli_exits_cleanly_without_key(monkeypatch, capsys, tmp_path, test_df):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(sys, "argv", ["hybrid", "--out-dir", str(tmp_path)])
    monkeypatch.setattr(hybrid, "load_and_split_data", lambda **_: (test_df, test_df))
    with pytest.raises(SystemExit) as exc:
        hybrid.main()
    assert exc.value.code == 1
    assert "ERROR: Set OPENAI_API_KEY" in capsys.readouterr().out


def test_llm_runner_cli_exits_cleanly_without_key(monkeypatch, capsys):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delitem(sys.modules, "llm_classifier_eval.llm_runner", raising=False)
    with pytest.raises(SystemExit) as exc:
        runpy.run_module("llm_classifier_eval.llm_runner", run_name="__main__")
    assert exc.value.code == 1
    assert "ERROR: Set OPENAI_API_KEY" in capsys.readouterr().out
    assert llm_runner.make_client is not None  # the imported module is untouched
