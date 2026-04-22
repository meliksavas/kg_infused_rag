"""
Phase 5 — Evaluation & Comparison
Loads result JSONs from all 4 methods and computes:
  - Accuracy, F1, Exact Match, Retrieval Recall
  - Per-method comparison table
  - Domain-based breakdown
  - Difficulty breakdown (2-hop / 3-hop / comparison)
  - Error analysis
  - Writes phase5_report.md

Usage:
    # Run all 4 methods first, then:
    python compare_results.py

    # Or run all methods automatically:
    python evaluation/evaluate.py --run-all --questions data/questions.json
"""

import argparse
import json
import re
import string
import subprocess
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

RESULT_FILES = {
    "No-Retrieval":   "results/results_no_retrieval.json",
    "Vanilla RAG":    "results/results_vanilla_rag.json",
    "Vanilla QE":     "results/results_vanilla_qe.json",
    "KG-Infused RAG": "results/eval_results.json",
}

EVAL_SCRIPTS = {
    "No-Retrieval":   ("pipeline/baseline_no_retrieval.py", "results/results_no_retrieval.json"),
    "Vanilla RAG":    ("pipeline/baseline_vanilla_rag.py",  "results/results_vanilla_rag.json"),
    "Vanilla QE":     ("pipeline/baseline_vanilla_qe.py",   "results/results_vanilla_qe.json"),
    "KG-Infused RAG": ("pipeline/pipeline.py",              "results/eval_results.json"),
}


# ── Metric helpers ────────────────────────────────────────────────────────────

def normalize(text: str) -> str:
    text = text.lower().strip()
    text = text.translate(str.maketrans("", "", string.punctuation))
    return " ".join(text.split())


def token_f1(pred: str, gold: str) -> float:
    pred_tokens = normalize(pred).split()
    gold_tokens = normalize(gold).split()
    if not pred_tokens or not gold_tokens:
        return 0.0
    common = set(pred_tokens) & set(gold_tokens)
    if not common:
        return 0.0
    precision = len(common) / len(pred_tokens)
    recall    = len(common) / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def exact_match(pred: str, gold: str) -> bool:
    return normalize(gold) in normalize(pred) or normalize(pred) in normalize(gold)


def retrieval_recall(result: dict) -> float:
    """1 if gold answer found in any retrieved passage name, else 0."""
    gold     = normalize(result.get("gold_answer", ""))
    passages = result.get("passages", [])
    if not passages or not gold:
        return 0.0
    for p in passages:
        if gold in normalize(p) or normalize(p) in gold:
            return 1.0
    return 0.0


def compute_metrics(results: list[dict]) -> dict:
    if not results:
        return {"acc": 0, "f1": 0, "em": 0, "ret_recall": 0, "n": 0}
    accs, f1s, ems, recs = [], [], [], []
    for r in results:
        gold = r.get("gold_answer", "")
        pred = r.get("predicted", "")
        accs.append(1.0 if exact_match(pred, gold) else 0.0)
        f1s.append(token_f1(pred, gold))
        ems.append(1.0 if normalize(pred) == normalize(gold) else 0.0)
        recs.append(retrieval_recall(r))

    def avg(lst): return round(sum(lst) / len(lst) * 100, 1) if lst else 0

    return {
        "acc":        avg(accs),
        "f1":         avg(f1s),
        "em":         avg(ems),
        "ret_recall": avg(recs),
        "n":          len(results),
        "avg":        round((avg(accs) + avg(f1s) + avg(ems)) / 3, 1),
    }


# ── Load results ──────────────────────────────────────────────────────────────

def load_all(questions_path: str | None = None) -> dict[str, list[dict]]:
    all_results = {}
    for method, filepath in RESULT_FILES.items():
        if not Path(filepath).exists():
            print(f"  [MISSING] {filepath} — run {EVAL_SCRIPTS[method][0]} first")
            continue
        with open(filepath, encoding="utf-8") as f:
            data = json.load(f)
        all_results[method] = data.get("results", [])
        print(f"  [OK] {filepath}: {len(all_results[method])} results")
    return all_results


# ── Breakdown helpers ─────────────────────────────────────────────────────────

def breakdown_by(results: list[dict], key: str) -> dict[str, dict]:
    groups = defaultdict(list)
    for r in results:
        groups[r.get(key, "unknown")].append(r)
    return {k: compute_metrics(v) for k, v in groups.items()}


# ── Error analysis ────────────────────────────────────────────────────────────

ERROR_CATEGORIES = {
    "correct":          lambda pred, gold: exact_match(pred, gold),
    "partial_match":    lambda pred, gold: token_f1(pred, gold) > 0.3 and not exact_match(pred, gold),
    "wrong_answer":     lambda pred, gold: token_f1(pred, gold) <= 0.3 and normalize(pred) != "i don't know" and "don't know" not in normalize(pred),
    "refused":          lambda pred, gold: "don't know" in normalize(pred) or "i don't know" in normalize(pred),
}


def categorize_errors(results: list[dict]) -> dict[str, int]:
    counts = defaultdict(int)
    for r in results:
        gold = r.get("gold_answer", "")
        pred = r.get("predicted", "")
        for cat, fn in ERROR_CATEGORIES.items():
            if fn(pred, gold):
                counts[cat] += 1
                break
        else:
            counts["other"] += 1
    return dict(counts)


# ── Write report ──────────────────────────────────────────────────────────────

def write_report(all_results: dict[str, list[dict]]):
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    with open("phase5_report.md", "w", encoding="utf-8") as f:
        def w(s=""): f.write(s + "\n")

        w("# Phase 5 Report -- Experiments & Evaluation")
        w(f"**Generated:** {now}")
        w()

        # ── Experiment 1: Method Comparison ──────────────────────────────────
        w("---")
        w("## Experiment 1 — Method Comparison")
        w()
        w("| Method | Acc (%) | F1 (%) | EM (%) | Ret.Recall (%) | Avg |")
        w("|--------|---------|--------|--------|----------------|-----|")
        method_metrics = {}
        for method, results in all_results.items():
            m = compute_metrics(results)
            method_metrics[method] = m
            w(f"| {method} | {m['acc']} | {m['f1']} | {m['em']} | {m['ret_recall']} | **{m['avg']}** |")
        w()

        # Best method
        if method_metrics:
            best = max(method_metrics.items(), key=lambda x: x[1]["avg"])
            w(f"> **Best method:** {best[0]} with avg score {best[1]['avg']}%")
        w()

        # ── Experiment 2: Domain Breakdown ────────────────────────────────────
        w("---")
        w("## Experiment 2 — Domain-Based Analysis")
        w()
        for method, results in all_results.items():
            by_domain = breakdown_by(results, "domain")
            if not by_domain:
                continue
            w(f"### {method}")
            w("| Domain | Acc (%) | F1 (%) | EM (%) | N |")
            w("|--------|---------|--------|--------|---|")
            for domain, m in sorted(by_domain.items()):
                w(f"| {domain} | {m['acc']} | {m['f1']} | {m['em']} | {m['n']} |")
            w()

        # ── Difficulty Breakdown ──────────────────────────────────────────────
        w("---")
        w("## Question Type Analysis (2-hop / 3-hop / comparison)")
        w()
        for method, results in all_results.items():
            by_diff = breakdown_by(results, "difficulty")
            if not by_diff:
                continue
            w(f"### {method}")
            w("| Difficulty | Acc (%) | F1 (%) | EM (%) | N |")
            w("|------------|---------|--------|--------|---|")
            for diff in ["2-hop", "3-hop", "comparison"]:
                m = by_diff.get(diff, {"acc": "-", "f1": "-", "em": "-", "n": 0})
                w(f"| {diff} | {m['acc']} | {m['f1']} | {m['em']} | {m['n']} |")
            w()

        # ── Error Analysis ────────────────────────────────────────────────────
        w("---")
        w("## Error Analysis")
        w()
        w("| Error Category | " + " | ".join(all_results.keys()) + " |")
        w("|----------------|" + "|".join(["---"] * len(all_results)) + "|")
        all_cats = list(ERROR_CATEGORIES.keys()) + ["other"]
        error_data = {m: categorize_errors(r) for m, r in all_results.items()}
        for cat in all_cats:
            row = f"| {cat} |"
            for method in all_results:
                row += f" {error_data[method].get(cat, 0)} |"
            w(row)
        w()

        # ── Analysis Questions ────────────────────────────────────────────────
        w("---")
        w("## Analysis Questions")
        w()

        # Q1: Best domain
        kg_results = all_results.get("KG-Infused RAG", [])
        if kg_results:
            by_domain = breakdown_by(kg_results, "domain")
            best_domain = max(by_domain.items(), key=lambda x: x[1]["acc"]) if by_domain else ("?", {})
            w(f"**Q1 — Which domain has the highest performance?**")
            w(f"> KG-Infused RAG performs best on **{best_domain[0]}** "
              f"(Acc={best_domain[1].get('acc','?')}%)")
            w()

        # Q2: 2-hop vs 3-hop
        if kg_results:
            by_diff = breakdown_by(kg_results, "difficulty")
            hop2 = by_diff.get("2-hop", {})
            hop3 = by_diff.get("3-hop", {})
            w(f"**Q2 — 2-hop vs 3-hop performance gap?**")
            w(f"> 2-hop Acc={hop2.get('acc','?')}% | 3-hop Acc={hop3.get('acc','?')}%")
            w()

        # Q3: KG contribution
        nor  = method_metrics.get("No-Retrieval",   {}).get("avg", 0)
        vrag = method_metrics.get("Vanilla RAG",    {}).get("avg", 0)
        vqe  = method_metrics.get("Vanilla QE",     {}).get("avg", 0)
        kgr  = method_metrics.get("KG-Infused RAG", {}).get("avg", 0)
        w(f"**Q3 — KG contribution vs baselines?**")
        w(f"> KG-Infused RAG ({kgr}%) vs Vanilla QE ({vqe}%): "
          f"KG adds **{round(kgr - vqe, 1)}%** improvement")
        w(f"> Vanilla QE ({vqe}%) vs Vanilla RAG ({vrag}%): "
          f"QE alone adds **{round(vqe - vrag, 1)}%**")
        w()

        # ── ASCII comparison chart ────────────────────────────────────────────
        w("---")
        w("## Performance Chart (Accuracy)")
        w("```")
        max_acc = max((m["acc"] for m in method_metrics.values()), default=1) or 1
        for method, m in method_metrics.items():
            bar = "█" * int(m["acc"] / max_acc * 40)
            w(f"{method:20s} | {bar:<40s} | {m['acc']}%")
        w("```")
        w()
        w("---")
        w("*Report generated by compare_results.py -- CSE 474 & 5074 KG-Infused RAG Project*")

    print("Report written -> phase5_report.md")


# ── Main ──────────────────────────────────────────────────────────────────────

def run_all_methods(questions_path: str):
    for method, (script, output) in EVAL_SCRIPTS.items():
        if Path(output).exists():
            print(f"  [SKIP] {method} — {output} already exists")
            continue
        print(f"  [RUN] {method}...")
        subprocess.run(
            [sys.executable, script, "--eval", questions_path, "--output", output],
            check=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 5 Evaluation")
    parser.add_argument("--run-all",   action="store_true",
                        help="Run all 4 methods before comparing")
    parser.add_argument("--questions", type=str, default="data/questions.json",
                        help="Path to questions.json (used with --run-all)")
    args = parser.parse_args()

    if args.run_all:
        print("Running all methods...")
        run_all_methods(args.questions)

    print("\nLoading results...")
    all_results = load_all(args.questions)

    if not all_results:
        print("No result files found. Run each baseline script first or use --run-all.")
        sys.exit(1)

    print("\nComputing metrics...")
    write_report(all_results)

    # Quick summary to console
    print("\n" + "=" * 55)
    print(f"{'Method':<22} {'Acc':>6} {'F1':>6} {'EM':>6} {'Avg':>6}")
    print("=" * 55)
    for method, results in all_results.items():
        m = compute_metrics(results)
        print(f"{method:<22} {m['acc']:>5}% {m['f1']:>5}% {m['em']:>5}% {m['avg']:>5}%")
    print("=" * 55)