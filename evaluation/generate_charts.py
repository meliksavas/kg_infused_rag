"""
Generate PNG charts and stats_report.md from evaluation result JSONs.

Usage (run from project root):
    python evaluation/generate_charts.py

Outputs:
    report/charts/chart_method_comparison.png
    report/charts/chart_difficulty_breakdown.png
    report/charts/chart_error_categories.png
    report/charts/chart_retrieval_recall.png
    report/stats_report.md
"""

import json
import math
import os
import string
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CHART_DIR = "report/charts"
os.makedirs(CHART_DIR, exist_ok=True)

# ── colours ───────────────────────────────────────────────────────────────────
COLORS = {
    "No-Retrieval":   "#95A5A6",
    "Vanilla RAG":    "#3498DB",
    "Vanilla QE":     "#F39C12",
    "KG-Infused RAG": "#27AE60",
}
METHODS = list(COLORS.keys())


# ── helpers ───────────────────────────────────────────────────────────────────

def normalize(text: str) -> str:
    text = text.lower().strip()
    text = text.translate(str.maketrans("", "", string.punctuation))
    return " ".join(text.split())

def is_correct(pred, gold):
    return normalize(gold) in normalize(pred) or normalize(pred) in normalize(gold)

def token_f1(pred, gold):
    pt = normalize(pred).split(); gt = normalize(gold).split()
    if not pt or not gt: return 0.0
    common = set(pt) & set(gt)
    if not common: return 0.0
    p = len(common)/len(pt); r = len(common)/len(gt)
    return 2*p*r/(p+r)

def conf95(p, n):
    if n == 0: return 0
    return 1.96 * math.sqrt(p*(1-p)/n)


# ── load results ──────────────────────────────────────────────────────────────

FILES = {
    "No-Retrieval":   "results/results_no_retrieval.json",
    "Vanilla RAG":    "results/results_vanilla_rag.json",
    "Vanilla QE":     "results/results_vanilla_qe.json",
    "KG-Infused RAG": "results/eval_results.json",
}

all_results = {}
for method, fname in FILES.items():
    if Path(fname).exists():
        with open(fname, encoding="utf-8") as f:
            all_results[method] = json.load(f)["results"]

def metrics(results):
    if not results: return dict(acc=0,f1=0,em=0,ret=0,n=0,acc_raw=0,f1_raw=0)
    accs,f1s,ems,rets = [],[],[],[]
    for r in results:
        g,p = r.get("gold_answer",""), r.get("predicted","")
        accs.append(1.0 if is_correct(p,g) else 0.0)
        f1s.append(token_f1(p,g))
        ems.append(1.0 if normalize(p)==normalize(g) else 0.0)
        rets.append(1.0 if any(normalize(g) in normalize(ps) or normalize(ps) in normalize(g)
                               for ps in r.get("passages",[])) else 0.0)
    n = len(results)
    def pct(lst): return round(sum(lst)/n*100,1)
    return dict(acc=pct(accs),f1=pct(f1s),em=pct(ems),ret=pct(rets),n=n,
                acc_raw=sum(accs)/n, f1_raw=sum(f1s)/n)

method_metrics = {m: metrics(r) for m,r in all_results.items()}


# ── Chart 1: Method Comparison ────────────────────────────────────────────────

fig, ax = plt.subplots(figsize=(11, 6))
metric_labels = ["Accuracy", "F1", "Exact Match", "Retrieval Recall"]
metric_keys   = ["acc", "f1", "em", "ret"]
x = np.arange(len(metric_labels))
w = 0.2

for i, method in enumerate(METHODS):
    m = method_metrics.get(method, {})
    vals = [m.get(k, 0) for k in metric_keys]
    errs = [conf95(m.get(k,0)/100, m.get("n",1))*100 for k in metric_keys]
    bars = ax.bar(x + (i-1.5)*w, vals, w, label=method,
                  color=COLORS[method], edgecolor="none",
                  yerr=errs, capsize=3, error_kw={"linewidth":1})
    for bar, val in zip(bars, vals):
        if val > 0:
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+1.2,
                    f"{val}%", ha="center", va="bottom", fontsize=7, fontweight="bold")

ax.set_xticks(x); ax.set_xticklabels(metric_labels, fontsize=11)
ax.set_ylabel("Score (%)", fontsize=11)
ax.set_ylim(0, 75)
ax.set_title("Method Comparison — KG-Infused RAG vs Baselines\n(error bars = 95% Wilson CI)", fontsize=12)
ax.legend(loc="upper right", fontsize=9)
ax.grid(axis="y", alpha=0.3)
ax.spines[["top","right"]].set_visible(False)
plt.tight_layout()
plt.savefig(f"{CHART_DIR}/chart_method_comparison.png", dpi=150)
plt.close()
print("Saved chart_method_comparison.png")


# ── Chart 2: Difficulty Breakdown ─────────────────────────────────────────────

difficulties = ["2-hop", "3-hop", "comparison"]
diff_metrics  = {}
for diff in difficulties:
    for method, results in all_results.items():
        sub = [r for r in results if r.get("difficulty") == diff]
        diff_metrics.setdefault(method, {})[diff] = metrics(sub)

fig, axes = plt.subplots(1, 3, figsize=(13, 5), sharey=False)
for ax, diff in zip(axes, difficulties):
    vals  = [diff_metrics.get(m, {}).get(diff, {}).get("acc", 0) for m in METHODS]
    cols  = [COLORS[m] for m in METHODS]
    bars  = ax.bar(range(len(METHODS)), vals, color=cols, width=0.6, edgecolor="none")
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5,
                f"{val}%", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.set_xticks(range(len(METHODS)))
    ax.set_xticklabels([m.replace(" ","\n") for m in METHODS], fontsize=8)
    ax.set_title(f"{diff} Questions", fontsize=11)
    ax.set_ylabel("Accuracy (%)" if diff=="2-hop" else "", fontsize=10)
    ax.set_ylim(0, 110)
    ax.grid(axis="y", alpha=0.3)
    ax.spines[["top","right"]].set_visible(False)

fig.suptitle("Accuracy by Question Difficulty", fontsize=13, y=1.01)
plt.tight_layout()
plt.savefig(f"{CHART_DIR}/chart_difficulty_breakdown.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved chart_difficulty_breakdown.png")


# ── Chart 3: Error Category Distribution ─────────────────────────────────────

def error_cat(pred, gold):
    if is_correct(pred, gold):         return "Correct"
    if token_f1(pred, gold) > 0.3:    return "Partial Match"
    if "don't know" in pred.lower():  return "Refused"
    return "Wrong Answer"

cats       = ["Correct", "Partial Match", "Wrong Answer", "Refused"]
cat_colors = ["#27AE60", "#F39C12", "#E74C3C", "#95A5A6"]

fig, ax = plt.subplots(figsize=(11, 5))
x = np.arange(len(cats))
w = 0.2
for i, method in enumerate(METHODS):
    results = all_results.get(method, [])
    counts  = defaultdict(int)
    for r in results:
        counts[error_cat(r.get("predicted",""), r.get("gold_answer",""))] += 1
    n = len(results) or 1
    vals = [round(counts[c]/n*100, 1) for c in cats]
    bars = ax.bar(x + (i-1.5)*w, vals, w, label=method,
                  color=COLORS[method], edgecolor="none")
    for bar, val in zip(bars, vals):
        if val >= 3:
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5,
                    f"{val}%", ha="center", va="bottom", fontsize=7)

ax.set_xticks(x); ax.set_xticklabels(cats, fontsize=11)
ax.set_ylabel("Percentage of Questions (%)", fontsize=11)
ax.set_ylim(0, 110)
ax.set_title("Error Category Distribution by Method", fontsize=12)
ax.legend(loc="upper right", fontsize=9)
ax.grid(axis="y", alpha=0.3)
ax.spines[["top","right"]].set_visible(False)
plt.tight_layout()
plt.savefig(f"{CHART_DIR}/chart_error_categories.png", dpi=150)
plt.close()
print("Saved chart_error_categories.png")


# ── Chart 4: Retrieval Recall ─────────────────────────────────────────────────

fig, ax = plt.subplots(figsize=(8, 5))
ret_vals = [method_metrics.get(m, {}).get("ret", 0) for m in METHODS]
ret_errs = [conf95(method_metrics.get(m,{}).get("ret",0)/100,
                   method_metrics.get(m,{}).get("n",1))*100 for m in METHODS]
cols = [COLORS[m] for m in METHODS]
bars = ax.bar(METHODS, ret_vals, color=cols, yerr=ret_errs, capsize=5,
              error_kw={"linewidth":1.5}, width=0.5, edgecolor="none")
for bar, val in zip(bars, ret_vals):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+1,
            f"{val}%", ha="center", va="bottom", fontsize=10, fontweight="bold")
ax.set_ylabel("Retrieval Recall (%)", fontsize=11)
ax.set_ylim(0, 40)
ax.set_title("Retrieval Recall — Gold Answer Found in Passages\n(error bars = 95% Wilson CI)", fontsize=12)
ax.grid(axis="y", alpha=0.3)
ax.spines[["top","right"]].set_visible(False)
plt.tight_layout()
plt.savefig(f"{CHART_DIR}/chart_retrieval_recall.png", dpi=150)
plt.close()
print("Saved chart_retrieval_recall.png")


# ── McNemar's Test ────────────────────────────────────────────────────────────

def mcnemar(r1, r2):
    b = sum(1 for a,b in zip(r1,r2) if a and not b)
    c = sum(1 for a,b in zip(r1,r2) if not a and b)
    if b + c == 0: return 1.0
    chi2 = (abs(b - c) - 1)**2 / (b + c)
    return round(math.exp(-chi2 / 2), 4)

def binary_outcomes(results):
    return [1 if is_correct(r.get("predicted",""), r.get("gold_answer","")) else 0
            for r in results]

kg_out = binary_outcomes(all_results.get("KG-Infused RAG", []))


# ── Write stats_report.md ─────────────────────────────────────────────────────

with open("report/stats_report.md", "w", encoding="utf-8") as f:
    def w(s=""): f.write(s+"\n")

    w("# Statistical Analysis Report")
    w()
    w("## Method Comparison")
    w()
    w("| Method | N | Acc (%) | 95% CI | F1 (%) | EM (%) | Ret.Recall (%) |")
    w("|--------|---|---------|--------|--------|--------|----------------|")
    for method in METHODS:
        m  = method_metrics.get(method, {})
        n  = m.get("n", 0)
        acc = m.get("acc", 0)
        ci  = round(conf95(acc/100, n)*100, 1)
        w(f"| {method} | {n} | {acc} | ±{ci} | {m.get('f1',0)} | {m.get('em',0)} | {m.get('ret',0)} |")
    w()

    w("## McNemar's Test — KG-Infused RAG vs Each Baseline")
    w()
    w("| Comparison | b (KG✓, BL✗) | c (KG✗, BL✓) | p-value | Significant? |")
    w("|------------|--------------|--------------|---------|--------------|")
    for method in ["No-Retrieval", "Vanilla RAG", "Vanilla QE"]:
        bl_out = binary_outcomes(all_results.get(method, []))
        if len(kg_out) != len(bl_out) or not kg_out:
            w(f"| KG vs {method} | N/A | N/A | N/A | — |")
            continue
        b = sum(1 for a,bv in zip(kg_out,bl_out) if a and not bv)
        c = sum(1 for a,bv in zip(kg_out,bl_out) if not a and bv)
        p = mcnemar(kg_out, bl_out)
        sig = "Yes (p<0.05)" if p < 0.05 else "No"
        w(f"| KG vs {method} | {b} | {c} | {p} | {sig} |")
    w()

    w("## Difficulty Breakdown")
    w()
    w("| Difficulty | N | KG-RAG Acc | No-Ret | Vanilla RAG | Vanilla QE |")
    w("|------------|---|-----------|--------|-------------|------------|")
    for diff in ["2-hop", "3-hop", "comparison"]:
        row = f"| {diff} |"
        for method in ["KG-Infused RAG", "No-Retrieval", "Vanilla RAG", "Vanilla QE"]:
            sub = [r for r in all_results.get(method,[]) if r.get("difficulty")==diff]
            m   = metrics(sub)
            row += f" {m['n']} |" if method == "KG-Infused RAG" else ""
            row += f" {m['acc']} |"
        w(row)

print("Stats report written -> report/stats_report.md")
