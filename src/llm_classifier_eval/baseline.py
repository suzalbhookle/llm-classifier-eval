import time

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, precision_recall_fscore_support
from sklearn.pipeline import Pipeline

from llm_classifier_eval.dataset import CATEGORY_MAP, load_and_split_data

TIMING_PASSES = 3


def make_pipeline() -> Pipeline:
    """The baseline model, unfitted. Shared with the hybrid router so both use the same model."""
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(max_features=5000, stop_words="english", ngram_range=(1, 2))),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )


def run_baseline(train_df, test_df, labels=None):
    """Train TF-IDF + Logistic Regression on train_df and score it on test_df.

    Both frames need "text" and "label" columns. labels is the label set used for the
    macro metrics and the report (default: the demo newsgroup labels). The fitted
    sklearn Pipeline is returned under "pipeline"; it is not JSON-serialisable, so
    analyze.slim() drops it from eval_report.json.
    """

    print("Training TF-IDF + Logistic Regression baseline...")

    pipe = make_pipeline()
    vectorizer, clf = pipe.named_steps["tfidf"], pipe.named_steps["clf"]
    X_train = vectorizer.fit_transform(train_df["text"])
    clf.fit(X_train, train_df["label"])

    # One ticket at a time from RAW TEXT (vectorize + predict), like the LLM, which
    # also receives raw text. Timing predict alone would leave out ~0.3 ms of TF-IDF.
    def classify(text):
        return clf.predict(vectorizer.transform([text]))[0]

    # Untimed warm-up: the first calls in a fresh process run cold (caches, lazy init)
    for text in test_df["text"].iloc[:50]:
        classify(text)

    # Sub-millisecond timings pick up noise from other processes, so time every ticket
    # TIMING_PASSES times and keep its median before taking p50/p95
    preds = [classify(text) for text in test_df["text"]]
    passes = []
    for _ in range(TIMING_PASSES):
        lat = []
        for text in test_df["text"]:
            t0 = time.perf_counter()
            classify(text)
            lat.append((time.perf_counter() - t0) * 1000)
        passes.append(lat)
    latencies_ms = np.median(np.array(passes), axis=0)

    # Calculate macro metrics
    labels = list(CATEGORY_MAP.values()) if labels is None else list(labels)
    if not labels:
        raise ValueError("labels must not be empty")
    precision, recall, f1, _ = precision_recall_fscore_support(
        test_df["label"], preds, labels=labels, average="macro", zero_division=0
    )

    results = {
        "model": "TF-IDF + Logistic Regression",
        "n_total": len(test_df),
        "n_scored": len(test_df),
        "macro_f1": float(f1),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "p50_latency_ms": float(np.percentile(latencies_ms, 50)),
        "p95_latency_ms": float(np.percentile(latencies_ms, 95)),
        "predictions": [str(p) for p in preds],
        "classification_report": classification_report(
            test_df["label"], preds, labels=labels, zero_division=0
        ),
        "pipeline": pipe,
    }

    return results


if __name__ == "__main__":
    train, test = load_and_split_data()
    results = run_baseline(train, test)

    print(f"\n--- {results['model']} ---")
    print(f"Macro F1 Score: {results['macro_f1']:.4f}")
    print(f"p50 Latency:    {results['p50_latency_ms']:.2f} ms")
    print(f"p95 Latency:    {results['p95_latency_ms']:.2f} ms")
    print("\nDetailed Report:")
    print(results["classification_report"])
