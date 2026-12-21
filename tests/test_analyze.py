import math

from llm_classifier_eval.analyze import (
    bootstrap_f1_ci,
    paired_bootstrap_f1_diff_ci,
    parse_models,
    recommend,
)

LABELS = ["hardware_support", "os_software", "automotive", "medical_info"] * 10


def test_bootstrap_ci_perfect_predictions():
    assert bootstrap_f1_ci(LABELS, LABELS) == (1.0, 1.0)


def test_bootstrap_ci_is_deterministic_and_ordered():
    noisy = LABELS[:-6] + ["automotive"] * 6
    a = bootstrap_f1_ci(LABELS, noisy)
    assert a == bootstrap_f1_ci(LABELS, noisy)  # seeded
    assert 0.0 <= a[0] < a[1] <= 1.0


def test_bootstrap_ci_empty():
    assert all(math.isnan(x) for x in bootstrap_f1_ci([], []))


def _sys(f1, ci, p50=200.0, diff=None, **kw):
    return {
        "f1_diff_vs_baseline_ci95": diff or (f1 - 0.85 - 0.02, f1 - 0.85 + 0.02),
        "model": kw.get("model", "sys"),
        "macro_f1": f1,
        "macro_f1_ci95": ci,
        "p50_latency_ms": p50,
        "api_error_rate": 0.0,
        "schema_failure_rate": 0.0,
        "n_scored": 100,
        "n_total": 100,
    }


BASE = _sys(0.85, (0.80, 0.90), p50=0.2, model="baseline")


def test_verdict_depends_when_llm_significantly_better():
    out = "\n".join(recommend(BASE, [_sys(0.95, (0.92, 0.98))]))
    assert "depends on your latency and cost budget" in out


def test_verdict_classifier_when_clearly_better():
    out = "\n".join(recommend(BASE, [_sys(0.70, (0.65, 0.75))]))
    assert "train the classifier" in out and "significantly more accurate" in out


def test_verdict_tie_when_paired_ci_includes_zero():
    out = "\n".join(recommend(BASE, [_sys(0.89, (0.84, 0.94), diff=(-0.01, 0.09))]))
    assert "within noise" in out


def test_overlapping_cis_can_still_be_significant():
    # The real 70B result: per-system CIs overlap, paired difference does not include 0
    llm = _sys(0.917, (0.884, 0.948), diff=(0.01, 0.08))
    base = {**BASE, "macro_f1": 0.872, "macro_f1_ci95": (0.835, 0.908)}
    assert "depends on your latency" in "\n".join(recommend(base, [llm]))


def test_paired_diff_ci():
    noisy = LABELS[:-8] + ["automotive"] * 8
    lo, hi = paired_bootstrap_f1_diff_ci(LABELS, LABELS, noisy)
    assert 0 < lo <= hi  # perfect system is significantly better than the noisy one
    assert paired_bootstrap_f1_diff_ci(LABELS, noisy, noisy) == (0.0, 0.0)


def test_picks_best_llm_and_handles_all_failed():
    out = "\n".join(recommend(BASE, [_sys(0.6, (0.5, 0.7), model="small"), _sys(0.8, (0.75, 0.85), model="big")]))
    assert "**big**" in out
    assert "no quality comparison" in recommend(BASE, [_sys(float("nan"), (math.nan, math.nan))])[0]


def test_incomplete_run_is_excluded_from_ranking():
    # Mirrors a real run: credits ran out, the few scored rows looked "perfect"
    partial = _sys(0.99, (0.98, 1.0), model="partial")
    partial.update(api_error_rate=0.78, n_scored=65)
    out = "\n".join(recommend(BASE, [partial, _sys(0.80, (0.75, 0.85), model="full")]))
    assert "**full**" in out
    assert "Excluded **partial**" in out and "depends on" not in out


def test_parse_models(monkeypatch):
    monkeypatch.delenv("EVAL_MODELS", raising=False)
    monkeypatch.setenv("EVAL_MODEL", "solo")
    assert parse_models(None) == ["solo"]
    monkeypatch.setenv("EVAL_MODELS", "a/b, c/d ,")
    assert parse_models(None) == ["a/b", "c/d"]
    assert parse_models("x") == ["x"]


# --- --baseline-only: rebuilding saved LLM runs -----------------------------------------

import json  # noqa: E402

import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

from llm_classifier_eval.analyze import load_saved_llm_results  # noqa: E402


def _save_run(tmp_path, test_df, llm_preds, errors=None, f1=None):
    """Write eval_report.json + misclassifications.csv the way analyze.py does."""
    key = "m:few_shot_cot"
    if f1 is None:
        f1 = f1_score(test_df["label"], llm_preds, labels=LABELS[:4], average="macro", zero_division=0)
    report = {
        "generated_at": "2026-01-01T00:00:00+00:00",
        "test_per_class": 1,
        "test_size": len(test_df),
        "llm_models": ["m"],
        "llm": [{"model": "LLM (m) - few_shot_cot", "llm_model": "m", "strategy": "few_shot_cot",
                 "key": key, "macro_f1": f1, "api_error_rate": 0.0, "n_total": len(test_df)}],
    }
    (tmp_path / "eval_report.json").write_text(json.dumps(report))
    mis = test_df[["text", "label"]].copy()
    mis["baseline_pred"] = test_df["label"]
    mis[f"{key}_pred"] = llm_preds
    mis[f"{key}_error"] = errors or [None] * len(test_df)
    wrong = mis[["baseline_pred", f"{key}_pred"]].ne(mis["label"], axis=0).any(axis=1)
    mis[wrong].to_csv(tmp_path / "misclassifications.csv", index_label="test_idx")


def test_rebuilds_predictions_exactly(tmp_path, test_df):
    llm = ["hardware_support", "hardware_support", "automotive", "medical_info"]  # 1 wrong
    _save_run(tmp_path, test_df, llm, errors=[None, "boom", None, None])
    runs, saved = load_saved_llm_results(tmp_path, test_df)
    assert runs[0]["predictions"] == llm  # unlisted tickets are rebuilt as correct
    assert runs[0]["error_details"] == [None, "boom", None, None]
    assert saved["generated_at"].startswith("2026-01-01")


def test_rejects_a_different_test_set(tmp_path, test_df):
    _save_run(tmp_path, test_df, test_df["label"].tolist())
    other = test_df.copy()
    with pytest.raises(ValueError, match="test tickets"):
        load_saved_llm_results(tmp_path, other.iloc[:3])
    llm = ["os_software"] + test_df["label"].tolist()[1:]
    _save_run(tmp_path, test_df, llm)
    other.loc[0, "text"] = "a different ticket"
    with pytest.raises(ValueError, match="does not match"):
        load_saved_llm_results(tmp_path, other)


def test_rejects_rebuild_that_does_not_reproduce_saved_f1(tmp_path, test_df):
    _save_run(tmp_path, test_df, test_df["label"].tolist(), f1=0.5)  # report and CSV disagree
    with pytest.raises(ValueError, match="saved 0.5"):
        load_saved_llm_results(tmp_path, test_df)


def test_missing_files(tmp_path, test_df):
    with pytest.raises(ValueError, match="previous full run"):
        load_saved_llm_results(tmp_path, test_df)
