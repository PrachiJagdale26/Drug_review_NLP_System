"""
models/benchmark.py
===================
Runs the four-model benchmark experiment and produces a comparison table.

Usage (from project root):
    python -m models.benchmark \\
        --train data/drugsComTrain_raw.csv \\
        --test  data/drugsComTest_raw.csv  \\
        --models all

The script:
  1. Loads + pre-processes data
  2. Trains each selected model
  3. Evaluates on the held-out test set
  4. Prints a formatted comparison table
  5. Saves results to models/saved/benchmark_results.json
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd
from tqdm import tqdm

# ── project imports ───────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.preprocessing import clean_review, load_and_filter
from models.baseline_models import TFIDFLogisticRegression, Word2VecBiLSTM
from models.bert_model import BERTClassifier, BioBERTClassifier, ClinicalBERTClassifier


# ══════════════════════════════════════════════════════════════════════════════
# Helpers
# ══════════════════════════════════════════════════════════════════════════════

MODEL_REGISTRY = {
    "tfidf_lr":        TFIDFLogisticRegression,
    "bilstm":          Word2VecBiLSTM,
    "bert":            BERTClassifier,
    "biobert":         BioBERTClassifier,
    "clinicalbert":    ClinicalBERTClassifier,
}

MODEL_DISPLAY = {
    "tfidf_lr":     "TF-IDF + Logistic Regression",
    "bilstm":       "Word2Vec + BiLSTM",
    "bert":         "BERT",
    "biobert":      "BioBERT",
    "clinicalbert": "ClinicalBERT",
}


def print_table(results: list[dict]):
    """Print a markdown-style comparison table to stdout."""
    header = f"{'Model':<35} {'Accuracy':>10} {'F1 (macro)':>12} {'F1 (weighted)':>14} {'Time (s)':>10}"
    print("\n" + "=" * len(header))
    print("BENCHMARK RESULTS")
    print("=" * len(header))
    print(header)
    print("-" * len(header))
    for r in results:
        print(
            f"{r['model']:<35} {r['accuracy']:>10.4f} {r['f1_macro']:>12.4f} "
            f"{r['f1_weighted']:>14.4f} {r['train_time_s']:>10.1f}"
        )
    print("=" * len(header))


# ══════════════════════════════════════════════════════════════════════════════
# Main runner
# ══════════════════════════════════════════════════════════════════════════════

def run_benchmark(train_path: str, test_path: str,
                  model_keys: list[str] = None,
                  save_models: bool = True) -> list[dict]:
    """
    Parameters
    ----------
    train_path : str   Path to drugsComTrain_raw.csv
    test_path  : str   Path to drugsComTest_raw.csv
    model_keys : list  Subset of MODEL_REGISTRY keys to run (None = all)
    save_models: bool  Whether to persist trained models to disk

    Returns
    -------
    list[dict]  One dict per model with accuracy, f1, timing, report.
    """
    if model_keys is None:
        model_keys = list(MODEL_REGISTRY.keys())

    # ── Load & preprocess ────────────────────────────────────────────────────
    print("[Benchmark] Loading data …")
    train_df, test_df = load_and_filter(train_path, test_path)

    print("[Benchmark] Cleaning reviews …")
    train_df["clean_review"] = train_df["review"].apply(clean_review)
    test_df["clean_review"]  = test_df["review"].apply(clean_review)

    X_train = train_df["clean_review"].tolist()
    y_train = train_df["condition"].tolist()
    X_test  = test_df["clean_review"].tolist()
    y_test  = test_df["condition"].tolist()

    print(f"[Benchmark] Train size: {len(X_train)}, Test size: {len(X_test)}")
    print(f"[Benchmark] Classes: {sorted(set(y_train))}\n")

    results = []

    for key in model_keys:
        if key not in MODEL_REGISTRY:
            print(f"[Benchmark] Unknown model '{key}', skipping.")
            continue

        display_name = MODEL_DISPLAY[key]
        print(f"\n{'─'*60}")
        print(f"[Benchmark] Training: {display_name}")
        print(f"{'─'*60}")

        model_cls = MODEL_REGISTRY[key]
        model     = model_cls()

        t0 = time.time()
        model.fit(X_train, y_train)
        train_time = time.time() - t0

        print(f"[Benchmark] Evaluating: {display_name}")
        metrics = model.evaluate(X_test, y_test)

        result = {
            "model":        display_name,
            "key":          key,
            "accuracy":     metrics["accuracy"],
            "f1_macro":     metrics["f1_macro"],
            "f1_weighted":  metrics["f1_weighted"],
            "train_time_s": round(train_time, 1),
            "report":       metrics["report"],
        }
        results.append(result)
        print(f"  Accuracy: {metrics['accuracy']:.4f}  |  F1 (macro): {metrics['f1_macro']:.4f}")

        if save_models:
            save_dir = f"models/saved/{key}"
            os.makedirs(save_dir, exist_ok=True)
            try:
                if hasattr(model, "save"):
                    model.save(save_dir if key in ("bert", "biobert", "clinicalbert")
                               else f"{save_dir}/{key}.pkl" if key == "tfidf_lr"
                               else f"{save_dir}/{key}.pt")
            except Exception as e:
                print(f"  [Warning] Could not save {key}: {e}")

    print_table(results)

    # Save results JSON (without the verbose classification_report)
    os.makedirs("models/saved", exist_ok=True)
    summary = [{k: v for k, v in r.items() if k != "report"} for r in results]
    with open("models/saved/benchmark_results.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\n[Benchmark] Results saved → models/saved/benchmark_results.json")

    return results


# ══════════════════════════════════════════════════════════════════════════════
# CLI entry point
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the 4-model NLP benchmark")
    parser.add_argument("--train",  required=True,  help="Path to drugsComTrain_raw.csv")
    parser.add_argument("--test",   required=True,  help="Path to drugsComTest_raw.csv")
    parser.add_argument("--models", default="all",
                        help="Comma-separated model keys or 'all'. "
                             f"Available: {', '.join(MODEL_REGISTRY.keys())}")
    parser.add_argument("--no-save", action="store_true",
                        help="Skip saving trained models")
    args = parser.parse_args()

    keys = None if args.models == "all" else args.models.split(",")
    run_benchmark(args.train, args.test,
                  model_keys=keys,
                  save_models=not args.no_save)