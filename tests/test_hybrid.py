import numpy as np
import pytest

from llm_classifier_eval.hybrid import combine, score_rate, thresholds_for_rates
from llm_classifier_eval.llm_runner import API_ERROR, SCHEMA_FAILURE


def test_thresholds_are_training_quantiles():
    conf = np.linspace(0.3, 1.0, 101)
    t = thresholds_for_rates(conf, rates=(0.0, 0.1, 0.5))
    assert t[0.0] == -np.inf  # 0% routes nothing
    assert t[0.1] < t[0.5]
    assert (conf < t[0.1]).mean() == pytest.approx(0.1, abs=0.01)


def test_combine_uses_llm_only_when_routed_and_valid():
    base = ["automotive", "automotive", "automotive", "automotive"]
    llm = ["medical_info", "medical_info", API_ERROR, SCHEMA_FAILURE]
    routed = [False, True, True, True]
    preds, fallbacks = combine(base, llm, routed)
    # not routed -> classifier; routed + valid -> LLM; routed + failed -> classifier
    assert preds == ["automotive", "medical_info", "automotive", "automotive"]
    assert fallbacks == 2


def test_score_rate_latency_and_routing():
    y = np.array(["automotive", "medical_info", "os_software", "hardware_support"])
    base = ["automotive", "automotive", "os_software", "hardware_support"]  # 1 error
    conf = np.array([0.9, 0.4, 0.95, 0.8])  # the error is the least confident
    llm = {"preds": [None, "medical_info", None, None], "latency": [None, 1000.0, None, None]}
    lat = np.full(4, 0.2)
    r = score_rate(0.25, 0.5, y, base, lat, conf, llm, per_call_tokens=(400, 30))
    assert r["n_routed"] == 1 and r["actual_route_rate"] == 0.25
    assert r["accuracy"] == 1.0  # the routed ticket was fixed
    assert r["routed_acc_classifier"] == 0.0 and r["routed_acc_llm"] == 1.0
    assert r["p50_latency_ms"] == pytest.approx(0.2)  # most tickets never touch the LLM
    assert r["mean_latency_ms"] == pytest.approx((0.2 * 4 + 1000) / 4)
    assert r["prompt_tokens_per_1k"] == 400 * 0.25 * 1000


def test_zero_rate_is_classifier_alone():
    y = np.array(["automotive", "medical_info"])
    base = ["automotive", "automotive"]
    llm = {"preds": [None, None], "latency": [None, None]}
    r = score_rate(0.0, -np.inf, y, base, np.full(2, 0.2), np.array([0.9, 0.1]), llm, (0, 0))
    assert r["n_routed"] == 0 and r["accuracy"] == 0.5
    assert r["routed_acc_llm"] is None


def test_paired_diff_vs_llm_on_every_ticket():
    y = np.array(["automotive", "medical_info", "os_software", "hardware_support"] * 5)
    base = list(y)
    base[1] = "automotive"  # classifier misses one ticket, with low confidence
    conf = np.full(20, 0.9)
    conf[1] = 0.3
    llm = {"preds": [None] * 20, "latency": [None] * 20}
    llm["preds"][1], llm["latency"][1] = "medical_info", 900.0
    ref = list(y)  # the LLM on every ticket got everything right
    r = score_rate(0.1, 0.5, y, base, np.full(20, 0.2), conf, llm, (0, 0), ref_preds=ref)
    assert r["accuracy"] == 1.0
    assert r["f1_diff_vs_llm_all_ci95"] == (0.0, 0.0)  # identical predictions -> no difference
    assert score_rate(0.1, 0.5, y, base, np.full(20, 0.2), conf, llm, (0, 0))["f1_diff_vs_llm_all_ci95"] is None
