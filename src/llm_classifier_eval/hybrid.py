"""Hybrid router: the trained classifier answers, and only its least-confident tickets go to an LLM.

How it avoids tuning on the test set:
  1. Confidence thresholds come from 5-fold out-of-fold predictions on the TRAINING data.
     "Route 20%" means "route tickets below the 20th percentile of training confidence".
  2. The test set is used once: route the least-confident tickets at the largest rate to
     the LLM, then score every rate. Tickets routed at a lower rate are a subset of those,
     so one LLM pass covers the whole sweep. The full sweep is reported; no row is picked.

Outputs (in --out-dir, default artifacts/):
  hybrid_report.json       all metrics for every routing rate
  hybrid_summary.md        readable sweep table
  hybrid_predictions.csv   per-ticket classifier/LLM answers, so --rescore needs no API calls
  hybrid_tradeoff.png      macro F1 vs LLM cost and vs p95 latency
"""

import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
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
    """Per-ticket inference from raw text (TF-IDF + probabilities), as a router would serve it."""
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


def cost_per_1k(prompt_per_1k, completion_per_1k, price_in, price_out):
    if price_in is None or price_out is None:
        return None
    return (prompt_per_1k * price_in + completion_per_1k * price_out) / 1e6


def score_rate(rate, thr, y_true, base_preds, base_lat, conf, llm, per_call_tokens, ref_preds=None):
    routed = conf < thr
    preds, fallbacks = combine(base_preds, llm["preds"], routed)
    llm_lat = np.array([x if x is not None and not pd.isna(x) else 0.0 for x in llm["latency"]])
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
        # Paired against the LLM answering every ticket (a separate run of the same model)
        "f1_diff_vs_llm_all_ci95": paired_bootstrap_f1_diff_ci(y_true, preds, ref_preds)
        if ref_preds is not None
        else None,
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


def load_reference(model: str, test_df: pd.DataFrame, price_in, price_out) -> dict | None:
    """The LLM-on-every-ticket result from analyze.py, with per-ticket predictions.

    analyze.py stores only the tickets some system got wrong, so every ticket missing from
    misclassifications.csv was answered correctly by every system, including this LLM.
    Returns None unless the run used the same test set (checked ticket by ticket).
    """
    rep_path, mis_path = Path("artifacts/eval_report.json"), Path("artifacts/misclassifications.csv")
    if not (rep_path.exists() and mis_path.exists()):
        return None
    report = json.loads(rep_path.read_text())
    if report.get("test_size") != len(test_df):
        return None
    run = next(
        (r for r in report.get("llm", []) if r.get("llm_model") == model and r.get("strategy") == "few_shot_cot"),
        None,
    )
    if run is None:
        return None
    mis = pd.read_csv(mis_path, index_col="test_idx")
    col = f"{run['key']}_pred"
    if col not in mis.columns or not (mis["text"] == test_df["text"].loc[mis.index]).all():
        return None
    preds = test_df["label"].astype(str).tolist()
    for i, p in mis[col].items():
        preds[i] = p
    n = run["n_total"]
    return {
        "model": run["model"],
        "macro_f1": run["macro_f1"],
        "macro_f1_ci95": run["macro_f1_ci95"],
        "p50_latency_ms": run["p50_latency_ms"],
        "p95_latency_ms": run["p95_latency_ms"],
        "cost_per_1k": cost_per_1k(
            run["prompt_tokens"] / n * 1000, run["completion_tokens"] / n * 1000, price_in, price_out
        ),
        "predictions": preds,
    }


# --- Outputs ------------------------------------------------------------------------------


def _ci(pair, signed=False):
    if pair is None:
        return "n/a"
    f = "{:+.3f}" if signed else "{:.3f}"
    return f"[{f.format(pair[0])}, {f.format(pair[1])}]"


def _acc_n(acc, n):
    return "n/a" if acc is None else f"{acc:.1%} (n={n})"


def write_summary(rep: dict, path: Path) -> None:
    ref = rep.get("reference_llm_all")
    base_f1 = rep["sweep"][0]["macro_f1"]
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
        "![Macro F1 vs LLM cost and p95 latency](hybrid_tradeoff.png)",
        "",
        "## Routing sweep",
        "",
        "| Route rate (target → actual) | Macro F1 [95% CI] | ΔF1 vs classifier (paired 95% CI) "
        "| ΔF1 vs LLM on every ticket (paired 95% CI) | Classifier acc. on routed | Hybrid acc. on routed "
        "| p50 ms | p95 ms | Mean ms | LLM cost / 1k tickets |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rep["sweep"]:
        ref_delta = (
            f"{r['macro_f1'] - ref['macro_f1']:+.3f} {_ci(r['f1_diff_vs_llm_all_ci95'], True)}" if ref else "n/a"
        )
        cost = "n/a" if r["cost_per_1k"] is None else f"${r['cost_per_1k']:.3f}"
        md.append(
            f"| {r['target_route_rate']:.0%} → {r['actual_route_rate']:.1%} "
            f"| {r['macro_f1']:.3f} {_ci(r['macro_f1_ci95'])} "
            f"| {r['macro_f1'] - base_f1:+.3f} {_ci(r['f1_diff_vs_baseline_ci95'], True)} | {ref_delta} "
            f"| {_acc_n(r['routed_acc_classifier'], r['n_routed'])} | {_acc_n(r['routed_acc_llm'], r['n_routed'])} "
            f"| {r['p50_latency_ms']:.2f} | {r['p95_latency_ms']:.1f} | {r['mean_latency_ms']:.1f} | {cost} |"
        )
    if ref:
        cost = "n/a" if ref["cost_per_1k"] is None else f"${ref['cost_per_1k']:.3f}"
        md += [
            "",
            f"Reference, from `analyze.py` on the same tickets: **{ref['model']}** on every ticket: "
            f"macro F1 {ref['macro_f1']:.3f} {_ci(ref['macro_f1_ci95'])}, p50 {ref['p50_latency_ms']:.0f} ms, "
            f"p95 {ref['p95_latency_ms']:.0f} ms, LLM cost {cost} / 1k tickets.",
        ]
    md += [
        "",
        "## Notes",
        "",
        "- The 0% row is the classifier alone. Each ticket's latency is the classifier time from "
        "raw text (TF-IDF + probabilities) plus the LLM round trip if it was routed.",
        "- \"vs LLM on every ticket\" pairs the hybrid with the reference run ticket by ticket. "
        "The two used separate LLM calls, so run-to-run LLM variation is part of the difference.",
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


def plot_tradeoff(rep: dict, path: Path) -> None:
    """Two panels sharing one F1 axis: F1 vs LLM cost, F1 vs p95 latency."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Reference palette slots 1-3 (validated all-pairs for scatter); text in text inks
    hybrid_c, clf_c, llm_c = "#257de0", "#f47230", "#00b894"
    ink, ink2, grid = "#191919", "#666666", "#e6e6e6"

    sweep, ref = rep["sweep"], rep.get("reference_llm_all")
    f1 = np.array([r["macro_f1"] for r in sweep])
    err = np.array([[r["macro_f1"] - r["macro_f1_ci95"][0], r["macro_f1_ci95"][1] - r["macro_f1"]] for r in sweep]).T
    xs = {
        "cost": [r["cost_per_1k"] or 0.0 for r in sweep],
        "p95": [r["p95_latency_ms"] for r in sweep],
    }

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    panels = [
        # (x key, axis label, scale, reference x, which routing points get a label)
        ("cost", "LLM cost per 1,000 tickets (USD)", "linear", ref and ref["cost_per_1k"], {1, 3, 5, len(sweep) - 1}),
        ("p95", "p95 latency per ticket (ms, log scale)", "log", ref and ref["p95_latency_ms"], {1, 2, len(sweep) - 1}),
    ]
    eb = dict(elinewidth=1.2, capsize=0, mec="white", mew=2)
    for ax, (key, xlabel, scale, ref_x, label_idx) in zip(axes, panels):
        x = np.array(xs[key])
        ax.errorbar(x, f1, yerr=err, color=hybrid_c, ecolor="#a8cbf3", lw=2, marker="o", ms=8,
                    zorder=3, label="Hybrid router (labels: % of tickets routed)", **eb)
        for i, (xi, yi, r) in enumerate(zip(x, f1, sweep)):
            if i not in label_idx:
                continue
            above = i % 2 == 1
            ax.annotate(f"{r['actual_route_rate']:.0%}", (xi, yi), textcoords="offset points",
                        xytext=(0, 10 if above else -16), ha="center", fontsize=8, color=ink2)
        ax.errorbar([x[0]], [f1[0]], yerr=err[:, :1], color=clf_c, ecolor="#f9b893", marker="o", ms=10,
                    ls="none", zorder=4, label="Classifier alone", **eb)
        if ref and ref_x:
            ref_err = [[ref["macro_f1"] - ref["macro_f1_ci95"][0]], [ref["macro_f1_ci95"][1] - ref["macro_f1"]]]
            ax.errorbar([ref_x], [ref["macro_f1"]], yerr=ref_err, color=llm_c, ecolor="#80dcc9", marker="D",
                        ms=9, ls="none", zorder=4, label="70B on every ticket", **eb)
        ax.set_xscale(scale)
        ax.set_xlabel(xlabel, color=ink2, fontsize=9)
        ax.grid(True, color=grid, lw=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(grid)
        ax.tick_params(colors=ink2, labelsize=8)
    axes[0].set_ylabel("Macro F1 (95% CI)", color=ink2, fontsize=9)
    leg = axes[0].legend(loc="lower right", fontsize=8.5, frameon=False)
    for t in leg.get_texts():
        t.set_color(ink)
    fig.suptitle(
        f"Hybrid router on {rep['test_size']} test tickets: more routing buys accuracy with cost and tail latency",
        fontsize=11, color=ink, x=0.02, ha="left",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


# --- Main ---------------------------------------------------------------------------------


def collect(args, test_df) -> tuple[dict, pd.DataFrame]:
    """Train, time the classifier, and call the LLM on the largest routing set."""
    train_df = load_and_split_data(test_per_class=args.test_per_class)[0]
    print("Computing out-of-fold confidence on the training set...")
    thresholds = thresholds_for_rates(oof_confidences(train_df))

    print("Training classifier and timing per-ticket inference...")
    pipe = make_pipeline().fit(train_df["text"], train_df["label"])
    base_preds, conf, base_lat = classify_with_timing(pipe, test_df["text"])

    to_llm = np.flatnonzero(conf < thresholds[max(ROUTE_RATES)])
    print(f"Routing {len(to_llm)}/{len(test_df)} tickets to {args.model} ({args.strategy})...")
    client, _ = make_client()
    res = evaluate_llm(
        test_df.iloc[to_llm].reset_index(drop=True), client, args.model, args.strategy, sleep_sec=args.sleep_sec
    )
    preds = pd.DataFrame(
        {
            "label": test_df["label"],
            "classifier_pred": base_preds,
            "classifier_confidence": conf,
            "classifier_latency_ms": base_lat,
            "llm_pred": None,
            "llm_latency_ms": np.nan,
        }
    )
    preds.loc[to_llm, "llm_pred"] = res["predictions"]
    preds.loc[to_llm, "llm_latency_ms"] = [np.nan if x is None else x for x in res["row_latencies_ms"]]
    n_answered = max(1, sum(x is not None for x in res["row_latencies_ms"]))
    meta = {
        "llm_model": args.model,
        "strategy": args.strategy,
        "llm_calls": len(to_llm),
        "llm_api_error_rate": res["api_error_rate"],
        "llm_schema_failure_rate": res["schema_failure_rate"],
        "per_call_tokens": [res["prompt_tokens"] / n_answered, res["completion_tokens"] / n_answered],
        "thresholds": {str(k): (None if np.isinf(v) else v) for k, v in thresholds.items()},
    }
    return meta, preds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--test-per-class", type=int, default=75)
    parser.add_argument("--model", default=os.getenv("HYBRID_MODEL", DEFAULT_HYBRID_MODEL))
    parser.add_argument("--strategy", default="few_shot_cot", choices=["zero_shot", "few_shot_cot"])
    parser.add_argument("--sleep-sec", type=float, default=float(os.getenv("SLEEP_SEC", "0.5")))
    parser.add_argument("--price-in", type=float, help="LLM $ per million input tokens")
    parser.add_argument("--price-out", type=float, help="LLM $ per million output tokens")
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts"))
    parser.add_argument(
        "--rescore",
        action="store_true",
        help="Re-score from saved hybrid_predictions.csv and hybrid_report.json (no API calls)",
    )
    args = parser.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    _, test_df = load_and_split_data(test_per_class=args.test_per_class)

    if args.rescore:
        prev = json.loads((out / "hybrid_report.json").read_text())
        meta = {k: prev[k] for k in ("llm_model", "strategy", "llm_calls", "llm_api_error_rate",
                                     "llm_schema_failure_rate", "per_call_tokens", "thresholds")}
        preds = pd.read_csv(out / "hybrid_predictions.csv", index_col="test_idx")
        if not (preds["label"].to_numpy() == test_df["label"].to_numpy()).all():
            raise SystemExit("hybrid_predictions.csv does not match this test set")
        print(f"Re-scoring saved predictions for {meta['llm_model']} (no API calls)")
    else:
        meta, preds = collect(args, test_df)
        preds.to_csv(out / "hybrid_predictions.csv", index_label="test_idx")

    thresholds = {float(k): (-np.inf if v is None else v) for k, v in meta["thresholds"].items()}
    llm = {"preds": preds["llm_pred"].tolist(), "latency": preds["llm_latency_ms"].tolist()}
    ref = load_reference(meta["llm_model"], test_df, args.price_in, args.price_out)
    y_true = test_df["label"].to_numpy()

    sweep = []
    for r in ROUTE_RATES:
        row = score_rate(
            r, thresholds[r], y_true, preds["classifier_pred"].tolist(),
            preds["classifier_latency_ms"].to_numpy(), preds["classifier_confidence"].to_numpy(),
            llm, meta["per_call_tokens"], ref["predictions"] if ref else None,
        )
        row["cost_per_1k"] = cost_per_1k(
            row["prompt_tokens_per_1k"], row["completion_tokens_per_1k"], args.price_in, args.price_out
        )
        sweep.append(row)

    rep = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "test_per_class": args.test_per_class,
        "test_size": len(test_df),
        **meta,
        "max_rate": max(ROUTE_RATES),
        "price_in_per_m": args.price_in,
        "price_out_per_m": args.price_out,
        "reference_llm_all": {k: v for k, v in ref.items() if k != "predictions"} if ref else None,
        "sweep": sweep,
    }
    (out / "hybrid_report.json").write_text(json.dumps(rep, indent=2, default=str))
    write_summary(rep, out / "hybrid_summary.md")
    plot_tradeoff(rep, out / "hybrid_tradeoff.png")
    print((out / "hybrid_summary.md").read_text())


if __name__ == "__main__":
    main()
