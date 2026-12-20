"""Run baseline + LLM evaluations and write the comparison report.

Outputs (in artifacts/):
  eval_report.json        all metrics, machine-readable
  eval_summary.md         human-readable comparison and recommendation
  misclassifications.csv  every ticket any system got wrong (or failed on)
"""

import argparse
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from llm_classifier_eval.baseline import run_baseline
from llm_classifier_eval.dataset import CATEGORY_MAP, load_and_split_data
from llm_classifier_eval.llm_runner import API_ERROR, evaluate_llm, make_client

ARTIFACTS = Path("artifacts")
LABELS = list(CATEGORY_MAP.values())

# Below this F1 gap the systems are treated as tied unless CIs clearly separate
MIN_MEANINGFUL_F1_GAP = 0.03


def bootstrap_f1_ci(y_true, y_pred, n_boot: int = 1000, seed: int = 42) -> tuple[float, float]:
    """95% bootstrap CI for macro F1. Small test sets make point estimates noisy."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if len(y_true) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        scores.append(
            f1_score(y_true[idx], y_pred[idx], labels=LABELS, average="macro", zero_division=0)
        )
    return float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))


def add_ci(res: dict, test_df: pd.DataFrame) -> None:
    keep = [i for i, p in enumerate(res["predictions"]) if p != API_ERROR]
    y_true = test_df["label"].iloc[keep].tolist()
    y_pred = [res["predictions"][i] for i in keep]
    res["macro_f1_ci95"] = bootstrap_f1_ci(y_true, y_pred)


def recommend(baseline: dict, llms: list[dict]) -> list[str]:
    """Plain-language verdict: train a classifier, or call an LLM?"""
    if not llms:
        return ["LLM runs were skipped; only the baseline was measured."]

    usable = [r for r in llms if not math.isnan(r["macro_f1"])]
    if not usable:
        return ["Every LLM request failed at the API layer; no quality comparison is possible."]
    best = max(usable, key=lambda r: r["macro_f1"])
    gap = best["macro_f1"] - baseline["macro_f1"]
    b_lo, b_hi = baseline["macro_f1_ci95"]
    l_lo, l_hi = best["macro_f1_ci95"]
    ci_overlap = not (l_lo > b_hi or b_lo > l_hi)
    speedup = best["p50_latency_ms"] / baseline["p50_latency_ms"]

    lines = [
        f"- Best LLM setup: **{best['model']}** (macro F1 {best['macro_f1']:.3f}) "
        f"vs baseline {baseline['macro_f1']:.3f} (gap {gap:+.3f}).",
        f"- Latency: the LLM's p50 is about **{speedup:,.0f}x** the baseline's "
        f"({best['p50_latency_ms']:.0f} ms vs {baseline['p50_latency_ms']:.2f} ms).",
        f"- LLM reliability: {best['api_error_rate']:.1%} API errors, "
        f"{best['schema_failure_rate']:.1%} schema failures.",
    ]
    if best["n_scored"] < best["n_total"]:
        lines.append(
            f"- Caution: only {best['n_scored']}/{best['n_total']} tickets were scored for the "
            "LLM because of API errors, so its F1 covers a smaller sample."
        )

    if gap > MIN_MEANINGFUL_F1_GAP and not ci_overlap:
        verdict = (
            "**Verdict: use the LLM.** It is clearly more accurate, and the 95% CIs do not overlap. "
            "That has to be worth its per-request cost, its latency and its dependency on a vendor."
        )
    elif gap < -MIN_MEANINGFUL_F1_GAP and not ci_overlap:
        verdict = (
            "**Verdict: train the classifier.** It is clearly more accurate, orders of magnitude "
            "faster, and costs nothing per prediction."
        )
    else:
        verdict = (
            "**Verdict: train the classifier.** The accuracy difference is within noise "
            "(the 95% CIs overlap), so the trained model wins on latency, cost and determinism. "
            "Prefer an LLM only when labeled training data is unavailable or the label set "
            "changes often."
        )
    lines.append("")
    lines.append(verdict)
    return lines


def write_summary(report: dict, path: Path) -> None:
    rows = [report["baseline"], *report["llm"]]

    def fmt_ci(r):
        lo, hi = r["macro_f1_ci95"]
        return f"[{lo:.3f}, {hi:.3f}]"

    md = [
        "# Classifier Evaluation: Trained Baseline vs LLM",
        "",
        f"- Generated: {report['generated_at']}",
        f"- Test set: {report['test_size']} tickets ({report['test_per_class']} per class, seed 42)",
        f"- Training set (baseline only): {report['train_size']} labeled tickets",
        f"- LLM model: `{report['llm_model'] or 'n/a'}`",
        "",
        "## Results",
        "",
        "| System | Macro F1 | F1 95% CI | Precision | Recall | p50 ms | p95 ms | API err | Schema fail | Scored |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        md.append(
            f"| {r['model']} | {r['macro_f1']:.3f} | {fmt_ci(r)} | {r['macro_precision']:.3f} "
            f"| {r['macro_recall']:.3f} | {r['p50_latency_ms']:.2f} | {r['p95_latency_ms']:.2f} "
            f"| {r.get('api_error_rate', 0):.1%} | {r.get('schema_failure_rate', 0):.1%} "
            f"| {r['n_scored']}/{r['n_total']} |"
        )
    if report["llm"]:
        md += ["", "Token usage (LLM):", ""]
        for r in report["llm"]:
            md.append(
                f"- {r['strategy']}: {r['prompt_tokens']:,} prompt + "
                f"{r['completion_tokens']:,} completion tokens"
            )
    md += [
        "",
        "## Recommendation",
        "",
        *report["recommendation"],
        "",
        "## Notes",
        "",
        "- API errors (429/402/5xx) are left out of LLM scoring and latency. They measure the "
        "provider, not the model. Schema failures are scored as wrong answers.",
        "- Baseline latency is in-process CPU inference. LLM latency includes the network round trip.",
        f"- With only {report['test_per_class']} tickets per class the CIs are wide, so read small gaps as ties.",
        "",
        "## Baseline per-class report",
        "",
        "```",
        report["baseline"]["classification_report"].rstrip(),
        "```",
        "",
    ]
    path.write_text("\n".join(md))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-per-class", type=int, default=15)
    parser.add_argument("--sleep-sec", type=float, default=float(os.getenv("SLEEP_SEC", "0.5")))
    parser.add_argument("--skip-llm", action="store_true", help="Baseline only (no API calls)")
    args = parser.parse_args()

    train_df, test_df = load_and_split_data(test_per_class=args.test_per_class)

    baseline = run_baseline(train_df, test_df)
    add_ci(baseline, test_df)

    llm_results, model_name = [], None
    if not args.skip_llm:
        client, model_name = make_client()
        for strategy in ("zero_shot", "few_shot_cot"):
            res = evaluate_llm(test_df, client, model_name, strategy, sleep_sec=args.sleep_sec)
            add_ci(res, test_df)
            llm_results.append(res)

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "test_per_class": args.test_per_class,
        "test_size": len(test_df),
        "train_size": len(train_df),
        "llm_model": model_name,
        "baseline": baseline,
        "llm": llm_results,
    }
    report["recommendation"] = recommend(baseline, llm_results)

    ARTIFACTS.mkdir(exist_ok=True)

    # JSON report without bulky per-row lists
    def slim(r):
        return {k: v for k, v in r.items() if k not in ("predictions", "error_details")}

    json_report = {**report, "baseline": slim(baseline), "llm": [slim(r) for r in llm_results]}
    (ARTIFACTS / "eval_report.json").write_text(json.dumps(json_report, indent=2, default=str))

    write_summary(report, ARTIFACTS / "eval_summary.md")

    # Misclassifications: one row per ticket that at least one system got wrong
    mis = test_df[["text", "label"]].copy()
    mis["baseline_pred"] = baseline["predictions"]
    for r in llm_results:
        mis[f"{r['strategy']}_pred"] = r["predictions"]
        mis[f"{r['strategy']}_error"] = r["error_details"]
    pred_cols = [c for c in mis.columns if c.endswith("_pred")]
    wrong = mis[pred_cols].ne(mis["label"], axis=0).any(axis=1)
    mis[wrong].to_csv(ARTIFACTS / "misclassifications.csv", index_label="test_idx")

    print("\n" + "\n".join(report["recommendation"]))
    print(f"\nWrote {ARTIFACTS}/eval_report.json, eval_summary.md, misclassifications.csv")


if __name__ == "__main__":
    main()
