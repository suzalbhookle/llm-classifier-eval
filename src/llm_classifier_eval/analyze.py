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
from llm_classifier_eval.llm_runner import (
    DEFAULT_MODEL,
    UNSCORED,
    MissingAPIKeyError,
    evaluate_llm,
    make_client,
)

ARTIFACTS = Path("artifacts")
LABELS = list(CATEGORY_MAP.values())

# Below this F1 gap the systems are treated as tied even if the difference is significant
MIN_MEANINGFUL_F1_GAP = 0.03

# A run with more API errors than this scored too few tickets to be compared fairly
MAX_API_ERROR_RATE = 0.05


# Per-row lists and objects that must never reach eval_report.json. json.dumps runs with
# default=str, which would silently write a fitted Pipeline as its text repr.
_NOT_IN_JSON = ("predictions", "error_details", "row_latencies_ms", "pipeline")


def slim(r: dict) -> dict:
    """A result dict without per-row lists or fitted models, for the JSON report."""
    return {k: v for k, v in r.items() if k not in _NOT_IN_JSON}


def is_complete(res: dict) -> bool:
    """Scored on (almost) every ticket: few API errors, and not stopped early."""
    return (
        not math.isnan(res["macro_f1"])
        and res["api_error_rate"] <= MAX_API_ERROR_RATE
        and res.get("n_not_run", 0) == 0
    )


def bootstrap_f1_ci(
    y_true, y_pred, n_boot: int = 1000, seed: int = 42, labels=None
) -> tuple[float, float]:
    """95% bootstrap CI for macro F1 over labels (default: the demo labels).
    Small test sets make point estimates noisy."""
    labels = LABELS if labels is None else list(labels)
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if len(y_true) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        scores.append(
            f1_score(y_true[idx], y_pred[idx], labels=labels, average="macro", zero_division=0)
        )
    return float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))


def paired_bootstrap_f1_diff_ci(
    y_true, y_a, y_b, n_boot: int = 1000, seed: int = 42, labels=None
) -> tuple[float, float]:
    """95% CI for macro F1(a) - F1(b), both scored on the same tickets.

    Resampling the same rows for both systems cancels ticket difficulty, so this is
    much tighter (and correct) compared with checking whether two separate CIs overlap.
    labels defaults to the demo labels.
    """
    labels = LABELS if labels is None else list(labels)
    y_true, y_a, y_b = np.asarray(y_true), np.asarray(y_a), np.asarray(y_b)
    if len(y_true) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        f = lambda y: f1_score(  # noqa: E731
            y_true[idx], y[idx], labels=labels, average="macro", zero_division=0
        )
        diffs.append(f(y_a) - f(y_b))
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def add_paired_diff(res: dict, baseline: dict, test_df: pd.DataFrame, labels=None) -> None:
    """Paired CI of res vs baseline, on the rows res actually scored."""
    keep = [i for i, p in enumerate(res["predictions"]) if p not in UNSCORED]
    res["f1_diff_vs_baseline_ci95"] = paired_bootstrap_f1_diff_ci(
        test_df["label"].iloc[keep].tolist(),
        [res["predictions"][i] for i in keep],
        [baseline["predictions"][i] for i in keep],
        labels=labels,
    )


def add_ci(res: dict, test_df: pd.DataFrame, labels=None) -> None:
    keep = [i for i, p in enumerate(res["predictions"]) if p not in UNSCORED]
    y_true = test_df["label"].iloc[keep].tolist()
    y_pred = [res["predictions"][i] for i in keep]
    res["macro_f1_ci95"] = bootstrap_f1_ci(y_true, y_pred, labels=labels)


def recommend(baseline: dict, llms: list[dict]) -> list[str]:
    """Plain-language verdict: train a classifier, or call an LLM?"""
    if not llms:
        return ["LLM runs were skipped; only the baseline was measured."]

    usable = [r for r in llms if is_complete(r)]
    excluded = [
        f"- Excluded **{r['model']}**: {r['api_error_rate']:.1%} API errors"
        + (f", stopped early with {r['n_not_run']} tickets not run" if r.get("n_not_run") else "")
        + f", only {r['n_scored']}/{r['n_total']} tickets scored, so its F1 is not comparable."
        for r in llms
        if not is_complete(r)
    ]
    if not usable:
        return [
            "No LLM run completed with few enough API errors (and without stopping early); "
            "no quality comparison is possible.",
            *excluded,
        ]
    best = max(usable, key=lambda r: r["macro_f1"])
    gap = best["macro_f1"] - baseline["macro_f1"]
    d_lo, d_hi = best["f1_diff_vs_baseline_ci95"]
    significant = d_lo > 0 or d_hi < 0
    speedup = best["p50_latency_ms"] / baseline["p50_latency_ms"]

    lines = [
        f"- Best LLM setup: **{best['model']}** (macro F1 {best['macro_f1']:.3f}) "
        f"vs baseline {baseline['macro_f1']:.3f} (gap {gap:+.3f}, paired 95% CI "
        f"[{d_lo:+.3f}, {d_hi:+.3f}]).",
        f"- Latency: the LLM's p50 is about **{speedup:,.0f}x** the baseline's "
        f"({best['p50_latency_ms']:.0f} ms vs {baseline['p50_latency_ms']:.2f} ms).",
        f"- LLM reliability: {best['api_error_rate']:.1%} API errors, "
        f"{best['schema_failure_rate']:.1%} schema failures.",
        *excluded,
    ]
    if best["n_scored"] < best["n_total"]:
        lines.append(
            f"- Caution: only {best['n_scored']}/{best['n_total']} tickets were scored for the "
            "LLM because of API errors, so its F1 covers a smaller sample."
        )

    if gap > MIN_MEANINGFUL_F1_GAP and significant:
        verdict = (
            f"**Verdict: it depends on your latency and cost budget.** The LLM is significantly "
            f"more accurate (+{gap:.3f} F1; the paired 95% CI excludes zero), but about "
            f"{speedup:,.0f}x slower and paid per request. Use it where accuracy matters more "
            "than speed and cost (low volume, high cost of misrouting). Train the classifier "
            "for high-volume or real-time routing."
        )
    elif gap < -MIN_MEANINGFUL_F1_GAP and significant:
        verdict = (
            "**Verdict: train the classifier.** It is significantly more accurate, orders of "
            "magnitude faster, and costs nothing per prediction."
        )
    else:
        verdict = (
            "**Verdict: train the classifier.** The accuracy difference is within noise "
            "(the paired 95% CI includes zero, or the gap is under "
            f"{MIN_MEANINGFUL_F1_GAP}), so the trained model wins on latency, cost and "
            "determinism. Prefer an LLM only when labeled training data is unavailable or "
            "the label set changes often."
        )
    lines.append("")
    lines.append(verdict)
    return lines


def write_summary(report: dict, path: Path) -> None:
    rows = [report["baseline"], *report["llm"]]

    def fmt_ci(r):
        lo, hi = r["macro_f1_ci95"]
        return f"[{lo:.3f}, {hi:.3f}]"

    def fmt_diff(r):
        if "f1_diff_vs_baseline_ci95" not in r:
            return "n/a"
        lo, hi = r["f1_diff_vs_baseline_ci95"]
        return f"{r['macro_f1'] - report['baseline']['macro_f1']:+.3f} [{lo:+.3f}, {hi:+.3f}]"

    models = ", ".join(f"`{m}`" for m in report["llm_models"]) or "n/a"
    md = [
        "# Classifier Evaluation: Trained Baseline vs LLM",
        "",
        f"- Generated: {report['generated_at']}",
        *(
            [
                f"- LLM results reused from the run at {report['llm_generated_at']} "
                "(`--baseline-only`: no API calls; baseline re-run, significance re-tested)"
            ]
            if report.get("llm_generated_at")
            else []
        ),
        f"- Test set: {report['test_size']} tickets ({report['test_per_class']} per class, seed 42)",
        f"- Training set (baseline only): {report['train_size']} labeled tickets",
        f"- LLM models: {models}",
        "",
        "## Results",
        "",
        "| System | Macro F1 | F1 95% CI | ΔF1 vs baseline (paired 95% CI) | Precision | Recall | p50 ms | p95 ms | API err | Schema fail | Scored |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        name = r["model"] if "api_error_rate" not in r or is_complete(r) else f"⚠️ {r['model']} (incomplete)"
        md.append(
            f"| {name} | {r['macro_f1']:.3f} | {fmt_ci(r)} | {fmt_diff(r)} | {r['macro_precision']:.3f} "
            f"| {r['macro_recall']:.3f} | {r['p50_latency_ms']:.2f} | {r['p95_latency_ms']:.2f} "
            f"| {r.get('api_error_rate', 0):.1%} | {r.get('schema_failure_rate', 0):.1%} "
            f"| {r['n_scored']}/{r['n_total']} |"
        )
    full = report.get("baseline_full_test")
    if full:
        md += [
            "",
            f"The baseline was also scored on the **full test split** ({full['n_total']} tickets): "
            f"macro F1 {full['macro_f1']:.3f}, 95% CI {fmt_ci(full)}.",
        ]
    if report["llm"]:
        md += ["", "Token usage (LLM):", ""]
        for r in report["llm"]:
            md.append(
                f"- {r['key']}: {r['prompt_tokens']:,} prompt + "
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
        "- Baseline latency is in-process CPU inference from raw text (TF-IDF + predict). "
        "LLM latency includes the network round trip.",
        "- Significance uses a paired bootstrap of the F1 difference on the same tickets. "
        "Overlapping per-system CIs alone do not mean the systems are tied.",
        "",
        "## Baseline per-class report",
        "",
        "```",
        report["baseline"]["classification_report"].rstrip(),
        "```",
        "",
    ]
    path.write_text("\n".join(md))


def load_saved_llm_results(out_dir: Path, test_df: pd.DataFrame) -> tuple[list[dict], dict]:
    """Rebuild the saved LLM runs, including per-ticket predictions, without any API calls.

    misclassifications.csv lists every ticket that at least one system got wrong, so a
    ticket missing from it was answered correctly by every system: its prediction is its
    label. Raises ValueError unless the saved run used exactly this test set.
    Returns (llm runs, saved report).
    """
    rep_path, mis_path = out_dir / "eval_report.json", out_dir / "misclassifications.csv"
    if not (rep_path.exists() and mis_path.exists()):
        raise ValueError(f"need {rep_path} and {mis_path} from a previous full run")
    saved = json.loads(rep_path.read_text())
    if saved.get("test_size") != len(test_df):
        raise ValueError(
            f"saved run has {saved.get('test_size')} test tickets, this test set has {len(test_df)}"
        )
    mis = pd.read_csv(mis_path, index_col="test_idx", keep_default_na=False, na_values=[""])
    if not mis.index.isin(test_df.index).all() or not (
        mis["text"] == test_df["text"].loc[mis.index]
    ).all():
        raise ValueError("misclassifications.csv does not match this test set")

    runs = []
    for r in saved.get("llm", []):
        col = f"{r['key']}_pred"
        if col not in mis.columns:
            raise ValueError(f"no per-ticket predictions for {r['key']} in {mis_path}")
        preds = test_df["label"].astype(str).tolist()
        errors: list[str | None] = [None] * len(test_df)
        for i, p in mis[col].items():
            preds[i] = p
        err_col = f"{r['key']}_error"
        if err_col in mis.columns:
            for i, e in mis[err_col].items():
                errors[i] = None if pd.isna(e) else e
        # The rebuild must reproduce the saved score exactly, or the files are inconsistent
        scored = [k for k, p in enumerate(preds) if p not in UNSCORED]
        f1 = f1_score(
            test_df["label"].iloc[scored], [preds[k] for k in scored],
            labels=LABELS, average="macro", zero_division=0,
        ) if scored else float("nan")
        if not (math.isclose(f1, r["macro_f1"], abs_tol=1e-9) or (math.isnan(f1) and math.isnan(r["macro_f1"]))):
            raise ValueError(f"rebuilt {r['key']} predictions give F1 {f1:.6f}, saved {r['macro_f1']:.6f}")
        runs.append({**r, "predictions": preds, "error_details": errors})
    return runs, saved


def parse_models(arg: str | None) -> list[str]:
    raw = arg or os.getenv("EVAL_MODELS") or os.getenv("EVAL_MODEL") or DEFAULT_MODEL
    return [m.strip() for m in raw.split(",") if m.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--test-per-class",
        type=int,
        help="Tickets per class (default 15; with --baseline-only, the saved run's value)",
    )
    parser.add_argument("--sleep-sec", type=float, default=float(os.getenv("SLEEP_SEC", "0.5")))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--skip-llm", action="store_true", help="Baseline only; the report has no LLM results"
    )
    mode.add_argument(
        "--baseline-only",
        action="store_true",
        help="Re-run the baseline and reuse the saved LLM results in --out-dir (no API calls)",
    )
    parser.add_argument(
        "--models",
        help="Comma-separated model IDs (default: $EVAL_MODELS, then $EVAL_MODEL)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ARTIFACTS,
        help="Where to write outputs; point smoke tests elsewhere to keep artifacts/ intact",
    )
    args = parser.parse_args()
    out = args.out_dir
    if args.baseline_only and args.models:
        parser.error("--models cannot be used with --baseline-only (LLM results are reused)")

    saved = None
    if args.baseline_only and args.test_per_class is None:
        rep_path = out / "eval_report.json"
        if not rep_path.exists():
            parser.error(f"--baseline-only needs a previous full run in {out}")
        args.test_per_class = json.loads(rep_path.read_text())["test_per_class"]
    if args.test_per_class is None:
        args.test_per_class = 15

    # Fail fast on a missing API key, before loading data and training
    client = None
    if not (args.skip_llm or args.baseline_only):
        try:
            client, _ = make_client()
        except MissingAPIKeyError as e:
            print(f"ERROR: {e}")
            raise SystemExit(1) from None

    train_df, test_df = load_and_split_data(test_per_class=args.test_per_class)

    baseline = run_baseline(train_df, test_df)
    add_ci(baseline, test_df)

    # The classifier is free to run, so also score it on the whole test split
    _, full_test_df = load_and_split_data(test_per_class=None)
    baseline_full = run_baseline(train_df, full_test_df)
    baseline_full["model"] += " (full test split)"
    add_ci(baseline_full, full_test_df)

    llm_results, models = [], []
    if args.baseline_only:
        try:
            llm_results, saved = load_saved_llm_results(out, test_df)
        except ValueError as e:
            parser.error(str(e))
        models = saved.get("llm_models", [])
        print(f"Reusing {len(llm_results)} saved LLM runs from {saved['generated_at']} (no API calls)")
        for res in llm_results:
            # Predictions are reused; significance is re-tested against the new baseline run
            add_ci(res, test_df)
            add_paired_diff(res, baseline, test_df)
    elif client is not None:
        models = parse_models(args.models)
        for model in models:
            for strategy in ("zero_shot", "few_shot_cot"):
                res = evaluate_llm(test_df, client, model, strategy, sleep_sec=args.sleep_sec)
                add_ci(res, test_df)
                add_paired_diff(res, baseline, test_df)
                llm_results.append(res)

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "test_per_class": args.test_per_class,
        "test_size": len(test_df),
        "train_size": len(train_df),
        "llm_models": models,
        # When the LLM rows were reused, when they were actually produced
        "llm_generated_at": (saved.get("llm_generated_at") or saved["generated_at"]) if saved else None,
        "baseline": baseline,
        "baseline_full_test": baseline_full,
        "llm": llm_results,
    }
    report["recommendation"] = recommend(baseline, llm_results)

    out.mkdir(parents=True, exist_ok=True)

    json_report = {
        **report,
        "baseline": slim(baseline),
        "baseline_full_test": slim(baseline_full),
        "llm": [slim(r) for r in llm_results],
    }
    (out / "eval_report.json").write_text(json.dumps(json_report, indent=2, default=str))

    write_summary(report, out / "eval_summary.md")

    # Misclassifications: one row per ticket that at least one system got wrong
    mis = test_df[["text", "label"]].copy()
    mis["baseline_pred"] = baseline["predictions"]
    for r in llm_results:
        mis[f"{r['key']}_pred"] = r["predictions"]
        mis[f"{r['key']}_error"] = r["error_details"]
    pred_cols = [c for c in mis.columns if c.endswith("_pred")]
    wrong = mis[pred_cols].ne(mis["label"], axis=0).any(axis=1)
    mis[wrong].to_csv(out / "misclassifications.csv", index_label="test_idx")

    print("\n" + "\n".join(report["recommendation"]))
    print(f"\nWrote {out}/eval_report.json, eval_summary.md, misclassifications.csv")


if __name__ == "__main__":
    main()
