import math

from llm_classifier_eval.analyze import bootstrap_f1_ci, parse_models, recommend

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


def _sys(f1, ci, p50=200.0, **kw):
    return {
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


def test_verdict_llm_when_clearly_better():
    out = "\n".join(recommend(BASE, [_sys(0.95, (0.92, 0.98))]))
    assert "use the LLM" in out


def test_verdict_classifier_when_clearly_better():
    out = "\n".join(recommend(BASE, [_sys(0.70, (0.65, 0.75))]))
    assert "train the classifier" in out and "clearly more accurate" in out


def test_verdict_tie_when_cis_overlap():
    out = "\n".join(recommend(BASE, [_sys(0.89, (0.84, 0.94))]))
    assert "within noise" in out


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
    assert "Excluded **partial**" in out and "use the LLM" not in out


def test_parse_models(monkeypatch):
    monkeypatch.delenv("EVAL_MODELS", raising=False)
    monkeypatch.setenv("EVAL_MODEL", "solo")
    assert parse_models(None) == ["solo"]
    monkeypatch.setenv("EVAL_MODELS", "a/b, c/d ,")
    assert parse_models(None) == ["a/b", "c/d"]
    assert parse_models("x") == ["x"]
