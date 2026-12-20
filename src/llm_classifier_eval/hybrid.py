"""Hybrid router: the trained classifier answers, and only its least-confident tickets go to an LLM.

How it avoids tuning on the test set:
  1. Confidence thresholds come from 5-fold out-of-fold predictions on the TRAINING data.
     "Route 20%" means "route tickets below the 20th percentile of training confidence".
  2. The test set is used once: route the least-confident tickets at the largest rate to
     the LLM, then score every rate. Tickets routed at a lower rate are a subset of those,
     so one LLM pass covers the whole sweep.

Outputs (in --out-dir, default artifacts/):
  hybrid_report.json   all metrics for every routing rate
  hybrid_summary.md    readable sweep table
"""

import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from llm_classifier_eval.analyze import (
    LABELS,
    bootstrap_f1_ci,
    paired_bootstrap_f1_diff_ci,
)
from llm_classifier_eval.baseline import make_pipeline
from llm_classifier_eval.dataset import load_and_split_data
from llm_classifier_eval.llm_runner import evaluate_llm, make_client

ROUTE_RATES = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40)
DEFAULT_HYBRID_MODEL = "meta-llama/llama-3.3-70b-instruct"


def oof_confidences(train_df, seed: int = 42) -> np.ndarray:
    """Max class probability for each training ticket, from a model that never saw it."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    proba = cross_val_predict(
        make_pipeline(), train_df["text"], train_df["label"], cv=cv, method="predict_proba"
    )
    return proba.max(axis=1)


def thresholds_for_rates(oof_conf: np.ndarray, rates=ROUTE_RATES) -> dict[float, float]:
    """Route a ticket when its confidence is below the threshold for the chosen rate."""
    return {r: (-np.inf if r == 0 else float(np.quantile(oof_conf, r))) for r in rates}


def combine(base_preds, llm_preds, routed) -> tuple[list[str], int]:
    """Use the LLM answer for routed tickets, and fall back to the classifier when the LLM
    failed (API error or schema failure). Returns (predictions, n_fallbacks)."""
    out, fallbacks = [], 0
    for b, l, r in zip(base_preds, llm_preds, routed):
        if r and l in LABELS:
            out.append(l)
        else:
            out.append(b)
            fallbacks += bool(r)
    return out, fallbacks


def classify_with_timing(pipe, texts) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Per-ticket inference (text -> probabilities), as a router would serve it."""
    preds, conf, lat = [], [], []
    classes = pipe.classes_
    for text in texts:
        t0 = time.perf_counter()
        proba = pipe.predict_proba([text])[0]
        lat.append((time.perf_counter() - t0) * 1000)
        k = int(np.argmax(proba))
        preds.append(str(classes[k]))
        conf.append(float(proba[k]))
    return preds, np.array(conf), np.array(lat)


def score_rate(rate, thr, y_true, base_preds, base_lat, conf, llm, per_call_tokens):
    routed = conf < thr
    preds, fallbacks = combine(base_preds, llm["preds"], routed)
    llm_lat = np.array([x if x is not None else 0.0 for x in llm["latency"]])
    lat = base_lat + np.where(routed, llm_lat, 0.0)
    n_routed = int(routed.sum())
    n = len(y_true)
    return {
        "target_route_rate": rate,
        "confidence_threshold": None if np.isinf(thr) else thr,
        "actual_route_rate": n_routed / n,
        "n_routed": n_routed,
        "llm_fallbacks": fallbacks,
        "macro_f1": float(f1_score(y_true, preds, labels=LABELS, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, preds)),
        "macro_f1_ci95": bootstrap_f1_ci(y_true, preds),
        "f1_diff_vs_baseline_ci95": paired_bootstrap_f1_diff_ci(y_true, preds, base_preds),
        # Accuracy on the routed tickets only: why routing helps
        "routed_acc_classifier": float(accuracy_score(y_true[routed], np.array(base_preds)[routed]))
        if n_routed
        else None,
        "routed_acc_llm": float(accuracy_score(y_true[routed], np.array(preds)[routed]))
        if n_routed
        else None,
        "p50_latency_ms": float(np.percentile(lat, 50)),
        "p95_latency_ms": float(np.percentile(lat, 95)),
        "mean_latency_ms": float(lat.mean()),
        "prompt_tokens_per_1k": per_call_tokens[0] * n_routed / n * 1000,
        "completion_tokens_per_1k": per_call_tokens[1] * n_routed / n * 1000,
    }


def load_reference(model: str, test_size: int) -> dict | None:
    """The LLM-on-every-ticket result from analyze.py, if it was run on the same test set."""
    path = Path("artifacts/eval_report.json")
    if not path.exists():
        return None
    report = json.loads(path.read_text())
    if report.get("test_size") != test_size:
        return None
    for r in report.get("llm", []):
        if r.get("llm_model") == model and r.get("strategy") == "few_shot_cot":
            return {k: r[k] for k in ("model", "macro_f1", "macro_f1_ci95", "p50_latency_ms", "p95_latency_ms")}
    return None


def write_summary(rep: dict, path: Path) -> None:
    def usd(r):
        if rep["price_in_per_m"] is None:
            return "n/a"
        c = (r["prompt_tokens_per_1k"] * rep["price_in_per_m"] + r["completion_tokens_per_1k"] * rep["price_out_per_m"]) / 1e6
        return f"${c:.3f}"

    md = [
        "# Hybrid Router: Classifier First, LLM for Low-Confidence Tickets",
        "",
        f"- Generated: {rep['generated_at']}",
        f"- Test set: {rep['test_size']} tickets ({rep['test_per_class']} per class, seed 42)",
        f"- LLM: `{rep['llm_model']}` ({rep['strategy']}), called on {rep['llm_calls']} tickets "
        f"(the {rep['max_rate']:.0%} routing set); {rep['llm_api_error_rate']:.1%} API errors, "
        f"{rep['llm_schema_failure_rate']:.1%} schema failures, with fallback to the classifier",
        "- Thresholds: 5-fold out-of-fold confidence on the training set (no test-set tuning)",
        "",
        "## Routing sweep",
        "",
        "| Route rate (target → actual) | Macro F1 | F1 95% CI | ΔF1 vs classifier (paired 95% CI) | Classifier acc. on routed | Hybrid acc. on routed | p50 ms | p95 ms | Mean ms | LLM cost / 1k tickets |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rep["sweep"]:
        lo, hi = r["macro_f1_ci95"]
        dlo, dhi = r["f1_diff_vs_baseline_ci95"]
        delta = r["macro_f1"] - rep["sweep"][0]["macro_f1"]
        ra = lambda x: "n/a" if x is None else f"{x:.1%}"  # noqa: E731
        md.append(
            f"| {r['target_route_rate']:.0%} → {r['actual_route_rate']:.1%} | {r['macro_f1']:.3f} "
            f"| [{lo:.3f}, {hi:.3f}] | {delta:+.3f} [{dlo:+.3f}, {dhi:+.3f}] "
            f"| {ra(r['routed_acc_classifier'])} | {ra(r['routed_acc_llm'])} "
            f"| {r['p50_latency_ms']:.2f} | {r['p95_latency_ms']:.0f} | {r['mean_latency_ms']:.0f} | {usd(r)} |"
        )
    ref = rep.get("reference_llm_all")
    if ref:
        md += [
            "",
            f"Reference, from `analyze.py` on the same test set: **{ref['model']}** on every ticket "
            f"scores macro F1 {ref['macro_f1']:.3f} [{ref['macro_f1_ci95'][0]:.3f}, "
            f"{ref['macro_f1_ci95'][1]:.3f}], p50 {ref['p50_latency_ms']:.0f} ms.",
        ]
    md += [
        "",
        "## Notes",
        "",
        "- The 0% row is the classifier alone. Each ticket's latency is the classifier time "
        "(text to probabilities) plus the LLM round trip if it was routed.",
        "- LLM cost uses the average tokens per call in this run"
        + (
            f" at ${rep['price_in_per_m']}/M input and ${rep['price_out_per_m']}/M output tokens."
            if rep["price_in_per_m"] is not None
            else "; pass --price-in/--price-out to see dollars."
        ),
        "- The routing rate is a budget knob. Every row is an out-of-sample estimate because "
        "thresholds come from training data only, but picking the best row after looking at "
        "this table would be tuning on the test set.",
        "",
    ]
    path.write_text("\n".join(md))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--test-per-class", type=int, default=75)
    parser.add_argument("--model", default=os.getenv("HYBRID_MODEL", DEFAULT_HYBRID_MODEL))
    parser.add_argument("--strategy", default="few_shot_cot", choices=["zero_shot", "few_shot_cot"])
    parser.add_argument("--sleep-sec", type=float, default=float(os.getenv("SLEEP_SEC", "0.5")))
    parser.add_argument("--price-in", type=float, help="LLM $ per million input tokens")
    parser.add_argument("--price-out", type=float, help="LLM $ per million output tokens")
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts"))
    args = parser.parse_args()

    train_df, test_df = load_and_split_data(test_per_class=args.test_per_class)
    y_true = test_df["label"].to_numpy()

    print("Computing out-of-fold confidence on the training set...")
    thresholds = thresholds_for_rates(oof_confidences(train_df))
    max_rate = max(ROUTE_RATES)

    print("Training classifier and timing per-ticket inference...")
    pipe = make_pipeline().fit(train_df["text"], train_df["label"])
    base_preds, conf, base_lat = classify_with_timing(pipe, test_df["text"])

    # One LLM pass over the largest routing set; smaller rates are subsets of it
    to_llm = np.flatnonzero(conf < thresholds[max_rate])
    print(f"Routing {len(to_llm)}/{len(test_df)} tickets to {args.model} ({args.strategy})...")
    client, _ = make_client()
    res = evaluate_llm(
        test_df.iloc[to_llm].reset_index(drop=True), client, args.model, args.strategy, sleep_sec=args.sleep_sec
    )
    llm = {"preds": [None] * len(test_df), "latency": [None] * len(test_df)}
    for j, i in enumerate(to_llm):
        llm["preds"][i] = res["predictions"][j]
        llm["latency"][i] = res["row_latencies_ms"][j]
    n_answered = max(1, sum(x is not None for x in res["row_latencies_ms"]))
    per_call_tokens = (res["prompt_tokens"] / n_answered, res["completion_tokens"] / n_answered)

    sweep = [
        score_rate(r, thresholds[r], y_true, base_preds, base_lat, conf, llm, per_call_tokens)
        for r in ROUTE_RATES
    ]

    rep = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "test_per_class": args.test_per_class,
        "test_size": len(test_df),
        "llm_model": args.model,
        "strategy": args.strategy,
        "max_rate": max_rate,
        "llm_calls": len(to_llm),
        "llm_api_error_rate": res["api_error_rate"],
        "llm_schema_failure_rate": res["schema_failure_rate"],
        "price_in_per_m": args.price_in,
        "price_out_per_m": args.price_out,
        "thresholds": {str(k): (None if np.isinf(v) else v) for k, v in thresholds.items()},
        "reference_llm_all": load_reference(args.model, len(test_df)),
        "sweep": sweep,
    }

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "hybrid_report.json").write_text(json.dumps(rep, indent=2, default=str))
    write_summary(rep, out / "hybrid_summary.md")
    print((out / "hybrid_summary.md").read_text())


if __name__ == "__main__":
    main()
