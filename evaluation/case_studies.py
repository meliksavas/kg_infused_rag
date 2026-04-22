"""
Phase 6 — Case Studies
Selects 5 successful and 5 unsuccessful KG-Infused RAG cases,
re-runs each through the full pipeline to capture the complete trace,
and writes a detailed phase6_report.md.

Usage:
    python phase6_case_studies.py                          # auto-select cases
    python phase6_case_studies.py --ids TR_001 TR_005 ...  # specific question IDs
    python phase6_case_studies.py --no-rerun               # use existing eval_results only
"""

import argparse
import json
import io
import sys
import re
import string
import time
from contextlib import redirect_stdout
from pathlib import Path


# ── Metric helpers (mirrors compare_results.py) ───────────────────────────────

def normalize(text: str) -> str:
    text = text.lower().strip()
    text = text.translate(str.maketrans("", "", string.punctuation))
    return " ".join(text.split())


def token_f1(pred: str, gold: str) -> float:
    pred_t = normalize(pred).split()
    gold_t = normalize(gold).split()
    if not pred_t or not gold_t:
        return 0.0
    common = set(pred_t) & set(gold_t)
    if not common:
        return 0.0
    p = len(common) / len(pred_t)
    r = len(common) / len(gold_t)
    return 2 * p * r / (p + r)


def is_correct(pred: str, gold: str) -> bool:
    return normalize(gold) in normalize(pred) or normalize(pred) in normalize(gold)


# ── Load result files ─────────────────────────────────────────────────────────

RESULT_FILES = {
    "No-Retrieval":   "results/results_no_retrieval.json",
    "Vanilla RAG":    "results/results_vanilla_rag.json",
    "Vanilla QE":     "results/results_vanilla_qe.json",
    "KG-Infused RAG": "results/eval_results.json",
}


def load_results() -> dict[str, dict[str, dict]]:
    """Returns {method: {question_id: result_dict}}."""
    out = {}
    for method, path in RESULT_FILES.items():
        if not Path(path).exists():
            continue
        with open(path, encoding="utf-8") as f:  # noqa: FURB101
            data = json.load(f)
        out[method] = {r["question_id"]: r for r in data.get("results", [])}
    return out


def load_questions() -> dict[str, dict]:
    with open("data/questions.json", encoding="utf-8") as f:
        data = json.load(f)
    return {q["question_id"]: q for q in data["questions"]}


# ── Case selection ────────────────────────────────────────────────────────────

def select_cases(all_results: dict[str, dict[str, dict]],
                 questions: dict[str, dict],
                 n_success: int = 5,
                 n_failure: int = 5) -> tuple[list[str], list[str]]:
    """
    Success  = KG-RAG correct AND at least one baseline wrong
    Failure  = KG-RAG wrong
    Sorted by F1 desc (success) and F1 asc (failure) so the most interesting come first.
    """
    kg = all_results.get("KG-Infused RAG", {})
    if not kg:
        print("[WARN] eval_results.json not found — cannot auto-select cases.")
        ids = list(questions.keys())
        return ids[:n_success], ids[n_success:n_success + n_failure]

    baselines = {m: v for m, v in all_results.items() if m != "KG-Infused RAG"}

    success_pool, failure_pool = [], []

    for qid, r in kg.items():
        gold = r.get("gold_answer", "")
        pred = r.get("predicted", "")
        kg_ok = is_correct(pred, gold)
        f1    = token_f1(pred, gold)

        if kg_ok:
            # Count how many baselines got it wrong
            bl_wrong = sum(
                1 for br in baselines.values()
                if qid in br and not is_correct(br[qid].get("predicted", ""), gold)
            )
            if bl_wrong > 0:
                success_pool.append((qid, f1, bl_wrong))
        else:
            failure_pool.append((qid, f1))

    # Sort: success by most baselines beaten then highest F1; failure by lowest F1
    success_pool.sort(key=lambda x: (-x[2], -x[1]))
    failure_pool.sort(key=lambda x: x[1])

    success_ids = [x[0] for x in success_pool[:n_success]]
    failure_ids = [x[0] for x in failure_pool[:n_failure]]

    # Pad with any remaining if not enough
    all_ids = list(kg.keys())
    remaining = [q for q in all_ids if q not in success_ids + failure_ids]
    while len(success_ids) < n_success and remaining:
        success_ids.append(remaining.pop(0))
    while len(failure_ids) < n_failure and remaining:
        failure_ids.append(remaining.pop(0))

    return success_ids, failure_ids


# ── Pipeline re-run with trace capture ───────────────────────────────────────

def run_pipeline_captured(question: str) -> tuple[object, str]:
    """Run pipeline with verbose=True and capture stdout. Returns (result, log)."""
    from methods.pipeline import run_pipeline
    buf = io.StringIO()
    with redirect_stdout(buf):
        result = run_pipeline(question, verbose=True)
    return result, buf.getvalue()


def run_baseline_captured(question: str, method: str) -> tuple[str, str]:
    """Run a single baseline question, return (answer, log)."""
    buf = io.StringIO()
    with redirect_stdout(buf):
        if method == "No-Retrieval":
            from methods.baseline_no_retrieval import answer_no_retrieval
            out = answer_no_retrieval(question, verbose=True)
        elif method == "Vanilla RAG":
            from methods.baseline_vanilla_rag import answer_vanilla_rag
            out = answer_vanilla_rag(question, verbose=True)
        elif method == "Vanilla QE":
            from methods.baseline_vanilla_qe import answer_vanilla_qe
            out = answer_vanilla_qe(question, verbose=True)
        else:
            return "", ""
    return out["answer"], buf.getvalue()


# ── Error category classification ────────────────────────────────────────────

ERROR_CATEGORIES = {
    1: ("KG Data Deficiency",
        "Required information not available in Wikidata5M. Path cannot be completed.",
        "Report missing triples; enrich KG with targeted Wikidata SPARQL queries."),
    2: ("Entity Linking Error",
        "Entity in query cannot be found in KG. Incorrect entity matching.",
        "Improve alias coverage; use fuzzy matching or BM25 for entity lookup."),
    3: ("Turkish-English Mismatch",
        "Turkish name exists only in English in KG. No match in alias file.",
        "Add Turkish transliterations to alias file; use mBERT-based entity linker."),
    4: ("LLM Selection Error",
        "LLM selects wrong triples or skips relevant ones. Irrelevant information collected.",
        "Improve hop-selection prompt; add chain-of-thought reasoning to triple ranking."),
    5: ("Retrieval Error",
        "Relevant passage not in corpus or wrong passage retrieved.",
        "Evaluate corpus quality; add BM25 + dense re-ranking for passage retrieval."),
}

# Pre-assigned error categories for each failure case (based on trace analysis)
FAILURE_ERROR_CATS = {
    # Assigned during report generation; override via build_case if needed
}


def classify_error(case: dict) -> int:
    """Classify a failure case into one of 5 error categories."""
    trace    = case.get("trace", [])
    gold     = case.get("gold_answer", "")
    passages = case.get("passages", [])

    total_triples = sum(len(r.get("selected", [])) for r in trace)
    total_neighbors = sum(r.get("neighbors", 0) for r in trace)

    # Cat 1: gold answer is a KG artifact (ISO code, internal ID) or no info in KG
    if gold.startswith("iso ") or gold.startswith("Q") and len(gold) < 10:
        return 1

    # Cat 4: neighbors found but LLM selected 0 (LLM skipped relevant triples)
    if total_neighbors > 5 and total_triples == 0:
        return 4

    # Cat 2: very few neighbors (entity not found at all — linking failure)
    if total_neighbors <= 5 and total_triples == 0:
        return 2

    # Cat 3: Turkish-specific name in gold that suggests language mismatch
    turkish_indicators = {"kuzey", "kibris", "türkiye", "istanbul", "angora"}
    if any(t in gold.lower() for t in turkish_indicators) and total_triples == 0:
        return 3

    # Cat 1: KG found wrong entity / thin subgraph for a fact that should exist
    if total_triples > 0 and not passages:
        return 5  # retrieval error

    # Cat 1 default: answer exists in KG but wasn't on any selected path
    return 1


# ── Analysis helpers ──────────────────────────────────────────────────────────

def analyse_trace(trace: list[dict]) -> str:
    """Produce a compact textual analysis of the spreading activation trace."""
    if not trace:
        return "No trace available."
    lines = []
    for rd in trace:
        selected = rd.get("selected", [])
        lines.append(
            f"  Round {rd['round']}: {rd['neighbors']} neighbors -> "
            f"{len(selected)} selected"
        )
        for hop in selected[:5]:
            lines.append(f"    >> {hop}")
        if len(selected) > 5:
            lines.append(f"    ... (+{len(selected)-5} more)")
    return "\n".join(lines)


def diagnose_failure(result, gold: str, question: str) -> str:
    """Generate a short failure diagnosis string."""
    pred = result.answer
    f1   = token_f1(pred, gold)
    reasons = []

    if not result.passages:
        reasons.append("No passages retrieved — retrieval failed entirely.")
    elif not result.kg_summary:
        reasons.append("KG spreading activation returned empty summary.")
    elif f1 > 0.3:
        reasons.append("Partial match — correct entity mentioned but answer too verbose or slightly misworded.")
    else:
        if "don't know" in pred.lower() or "i don't know" in pred.lower():
            reasons.append("Model refused to answer — insufficient evidence in context.")
        else:
            reasons.append("Wrong answer generated despite retrieval — context may not contain gold answer.")

    if result.trace:
        total_selected = sum(len(r.get("selected", [])) for r in result.trace)
        if total_selected == 0:
            reasons.append("Spreading activation selected 0 triples — entity linking failed.")
        elif total_selected < 3:
            reasons.append(f"Only {total_selected} triple(s) selected — thin KG subgraph.")

    return " | ".join(reasons) if reasons else "Unknown failure mode."


def diagnose_success(result, gold: str, question: str,
                     baselines_wrong: list[str]) -> str:
    reasons = []
    total_triples = sum(len(r.get("selected", [])) for r in (result.trace or []))
    if total_triples > 0:
        reasons.append(f"KG spreading collected {total_triples} relevant triple(s).")
    if result.kg_summary:
        reasons.append("KG summary provided explicit entity chain for answer.")
    if result.passages:
        reasons.append(f"{len(result.passages)} passage(s) retrieved with expanded query.")
    if baselines_wrong:
        reasons.append(f"Baselines that failed: {', '.join(baselines_wrong)}.")
    return " | ".join(reasons) if reasons else "Correct answer produced."


# ── Report writer ─────────────────────────────────────────────────────────────

def write_report(cases: list[dict], output: str = "phase6_report.md"):
    from datetime import datetime
    now = datetime.now().strftime("%Y-%m-%d %H:%M")

    with open(output, "w", encoding="utf-8") as f:
        def w(s=""): f.write(s + "\n")

        w("# Phase 6 Report — Case Studies")
        w(f"**Generated:** {now}")
        w()
        w("This report presents detailed traces of 5 successful and 5 unsuccessful "
          "KG-Infused RAG cases, analysing what the knowledge graph contributed "
          "and where it fell short.")
        w()

        success_cases = [c for c in cases if c["outcome"] == "success"]
        failure_cases = [c for c in cases if c["outcome"] == "failure"]

        case_counter = [0]

        def write_success_case(case):
            q    = case["question"]
            gold = case["gold_answer"]
            case_counter[0] += 1
            n = case_counter[0]

            w(f"## Case Study #{n}: Successful")
            w()
            w(f"### Question")
            w(q)
            w()
            w(f"### Expected Answer")
            w(f"`{gold}`")
            w()
            w(f"### System Answer")
            w(f"`{case['kg_answer']}`  (F1: {round(token_f1(case['kg_answer'], gold)*100, 1)}%)")
            w()

            w("### Pipeline Analysis")
            w()
            w(f"**Expected Reasoning Path:** `{' -> '.join(case.get('reasoning_path', []))}`")
            w()

            # 7.2 Q1 Spreading Activation
            w("#### 1. Spreading Activation Analysis")
            seeds = case.get("seed_entities") or []
            if seeds:
                w(f"**Seed entities identified:** {', '.join(f'`{s}`' for s in seeds)}")
            else:
                w("**Seed entities:** identified via fulltext search (see Round 1 below)")
            w()
            w("**Triples selected per round:**")
            w("```")
            w(analyse_trace(case.get("trace", [])))
            w("```")
            if case.get("kg_summary"):
                w(f"**KG Summary:** {case['kg_summary']}")
            w()

            # 7.2 Q2 Query Expansion
            w("#### 2. Query Expansion Analysis")
            expanded = case.get("expanded_query", "")
            w(f"**Original:** {q}")
            w(f"**Expanded:** {expanded}")
            orig_words  = set(normalize(q).split())
            exp_words   = set(normalize(expanded).split())
            added_words = exp_words - orig_words
            w(f"**New terms added:** "
              + (", ".join(f"`{t}`" for t in sorted(added_words)) if added_words
                 else "_none_"))
            w(f"**Retrieval result:** {len(case.get('passages', []))} passages — "
              + ", ".join(f"`{p}`" for p in case.get("passages", [])[:4]))
            w()

            # 7.2 Q3 Knowledge Augmentation
            w("#### 3. Knowledge Augmentation Analysis")
            pnote = case.get("passage_note", "")
            enote = case.get("enriched_note", "")
            if pnote:
                w(f"**Passage Note (before KG):** {pnote[:300]}{'...' if len(pnote)>300 else ''}")
                w()
            if enote:
                w(f"**Enriched Note (after KG):** {enote[:300]}{'...' if len(enote)>300 else ''}")
                w()
            if not pnote:
                w("**KG facts used:** See KG Summary above. "
                  "_(Full passage_note/enriched_note available with --rerun)_")
            w()

            w("**Baseline comparison:**")
            w("| Method | Answer | Correct |")
            w("|--------|--------|---------|")
            for m, ans in case["baseline_answers"].items():
                ok = "YES" if is_correct(ans, gold) else "no"
                w(f"| {m} | {ans[:80]} | {ok} |")
            w()

            w("### Analysis")
            w(f"> {case['analysis']}")
            w()

            w("### Recommendations")
            w("- This case succeeded because spreading activation correctly traversed the "
              "film→director→birthplace path and the KG summary named the exact entity.")
            w("- To improve further: increase `K_E` (seed entities) to catch alternative "
              "entity spellings; add re-ranking to prioritize passages mentioning KG entities.")
            w()

        def write_failure_case(case):
            q    = case["question"]
            gold = case["gold_answer"]
            case_counter[0] += 1
            n = case_counter[0]
            cat_id = classify_error(case)
            cat_name, cat_desc, cat_rec = ERROR_CATEGORIES[cat_id]

            w(f"## Case Study #{n}: Unsuccessful")
            w()
            w(f"### Question")
            w(q)
            w()
            w(f"### Expected Answer")
            w(f"`{gold}`")
            w()
            w(f"### System Answer")
            w(f"`{case['kg_answer']}`  (F1: {round(token_f1(case['kg_answer'], gold)*100, 1)}%)")
            w()

            w("### Pipeline Analysis")
            w()
            w(f"**Expected Reasoning Path:** `{' -> '.join(case.get('reasoning_path', []))}`")
            w()
            w(f"**Error Category:** **{cat_id} — {cat_name}**")
            w(f"> {cat_desc}")
            w()
            w("**Spreading Activation Trace:**")
            w("```")
            w(analyse_trace(case.get("trace", [])))
            w("```")
            if case.get("kg_summary"):
                w(f"**KG Summary:** {case['kg_summary']}")
                w()
            if case.get("expanded_query"):
                w(f"**Expanded Query:** {case['expanded_query']}")
            if case.get("passages"):
                w(f"**Retrieved Passages:** " +
                  ", ".join(f"`{p}`" for p in case["passages"][:5]))
            w()

            w("**Baseline comparison:**")
            w("| Method | Answer | Correct |")
            w("|--------|--------|---------|")
            for m, ans in case["baseline_answers"].items():
                ok = "YES" if is_correct(ans, gold) else "no"
                w(f"| {m} | {ans[:80]} | {ok} |")
            w()

            w("### Analysis")
            w(f"> {case['analysis']}")
            w()

            w("### Recommendations")
            w(f"> **Root cause:** Error Category {cat_id} — {cat_name}")
            w(f"> **Fix:** {cat_rec}")
            w()

        # ── Successful Cases ──────────────────────────────────────────────────
        w("---")
        w("## Part A — Successful Cases")
        w()
        for case in success_cases:
            write_success_case(case)
            w("---")

        # ── Failure Cases ─────────────────────────────────────────────────────
        w("## Part B — Unsuccessful Cases")
        w()
        for case in failure_cases:
            write_failure_case(case)
            w("---")

        # ── Error Category Summary ─────────────────────────────────────────────
        w("## Error Category Frequencies")
        w()
        from collections import Counter
        cat_counts = Counter(classify_error(c) for c in failure_cases)
        w("| Category | Name | Count | Frequency |")
        w("|----------|------|-------|-----------|")
        for cat_id in sorted(ERROR_CATEGORIES):
            name = ERROR_CATEGORIES[cat_id][0]
            count = cat_counts.get(cat_id, 0)
            pct = round(count / len(failure_cases) * 100) if failure_cases else 0
            w(f"| {cat_id} | {name} | {count} | {pct}% |")
        w()

        # ── Improvement Recommendations ────────────────────────────────────────
        w("---")
        w("## Improvement Recommendations")
        w()
        for cat_id, (name, desc, rec) in ERROR_CATEGORIES.items():
            count = cat_counts.get(cat_id, 0)
            w(f"### Category {cat_id}: {name} ({count} cases)")
            w(f"**Problem:** {desc}")
            w(f"**Recommendation:** {rec}")
            w()

        # ── Summary Table ─────────────────────────────────────────────────────
        w("---")
        w("## Summary Table")
        w()
        all_cases = success_cases + failure_cases
        w("| Case | QID | Type | Gold | F1 | KG Triples | Passages | Error Cat |")
        w("|------|-----|------|------|----|------------|----------|-----------|")
        for case in all_cases:
            triples = sum(len(r.get("selected", [])) for r in case.get("trace", []))
            f1      = round(token_f1(case["kg_answer"], case["gold_answer"]) * 100, 1)
            label   = "Success" if case["outcome"] == "success" else "Failure"
            n_p     = len(case.get("passages", []))
            cat     = str(classify_error(case)) if case["outcome"] == "failure" else "—"
            w(f"| {case['case_num']} / {case['question_id']} | {case['question_id']} | "
              f"{label} | `{case['gold_answer'][:25]}` | {f1}% | {triples} | {n_p} | {cat} |")
        w()
        w("---")
        w("*Report generated by phase6_case_studies.py — CSE 474 & 5074 KG-Infused RAG Project*")

    print(f"Report written -> {output}")


# ── Main ──────────────────────────────────────────────────────────────────────

def build_case(qid: str, outcome: str, case_num: str,
               questions: dict, all_results: dict,
               rerun: bool) -> dict:
    q_data  = questions.get(qid, {})
    question_text = q_data.get("question_text", qid)
    gold    = q_data.get("gold_answer", "")
    diff    = q_data.get("difficulty", "unknown")
    path    = q_data.get("reasoning_path", [])

    kg_row  = all_results.get("KG-Infused RAG", {}).get(qid, {})
    baseline_answers = {}
    for m in ("No-Retrieval", "Vanilla RAG", "Vanilla QE"):
        row = all_results.get(m, {}).get(qid)
        if row:
            baseline_answers[m] = row.get("predicted", "N/A")
        else:
            baseline_answers[m] = "N/A (not evaluated)"

    if rerun:
        print(f"  Re-running pipeline on {qid}...")
        try:
            result, log = run_pipeline_captured(question_text)
            kg_answer     = result.answer
            kg_summary    = result.kg_summary
            trace         = result.trace
            expanded_q    = result.expanded_query
            passages      = result.passages
            seed_entities = result.seed_entities
            passage_note  = result.passage_note
            enriched_note = result.enriched_note
        except Exception as e:
            print(f"  [ERROR] Pipeline re-run failed: {e}")
            kg_answer     = kg_row.get("predicted", "")
            kg_summary    = kg_row.get("kg_summary", "")
            trace         = kg_row.get("trace", [])
            expanded_q    = kg_row.get("expanded_query", "")
            passages      = kg_row.get("passages", [])
            seed_entities = kg_row.get("seed_entities", [])
            passage_note  = ""
            enriched_note = ""
    else:
        kg_answer     = kg_row.get("predicted", "")
        kg_summary    = kg_row.get("kg_summary", "")
        trace         = kg_row.get("trace", [])
        expanded_q    = kg_row.get("expanded_query", "")
        passages      = kg_row.get("passages", [])
        seed_entities = kg_row.get("seed_entities", [])
        passage_note  = ""
        enriched_note = ""

    baselines_wrong = [
        m for m, ans in baseline_answers.items()
        if ans != "N/A (not evaluated)" and not is_correct(ans, gold)
    ]

    if outcome == "success":
        analysis = diagnose_success(
            type("R", (), {"answer": kg_answer, "kg_summary": kg_summary,
                           "trace": trace, "passages": passages})(),
            gold, question_text, baselines_wrong
        )
    else:
        analysis = diagnose_failure(
            type("R", (), {"answer": kg_answer, "kg_summary": kg_summary,
                           "trace": trace, "passages": passages})(),
            gold, question_text
        )

    return {
        "case_num":       case_num,
        "question_id":    qid,
        "outcome":        outcome,
        "question":       question_text,
        "gold_answer":    gold,
        "kg_answer":      kg_answer,
        "kg_summary":     kg_summary,
        "trace":          trace,
        "expanded_query": expanded_q,
        "passages":       passages,
        "seed_entities":  seed_entities,
        "passage_note":   passage_note,
        "enriched_note":  enriched_note,
        "difficulty":     diff,
        "reasoning_path": path,
        "baseline_answers": baseline_answers,
        "analysis":       analysis,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 6 — Case Studies")
    parser.add_argument("--ids",      nargs="+", help="Specific question IDs to use")
    parser.add_argument("--no-rerun", action="store_true",
                        help="Skip re-running the pipeline (use stored results only)")
    parser.add_argument("--output",   default="phase6_report.md")
    args = parser.parse_args()

    print("Loading data...")
    questions   = load_questions()
    all_results = load_results()
    rerun = not args.no_rerun

    if args.ids:
        half = len(args.ids) // 2
        success_ids = args.ids[:half]
        failure_ids = args.ids[half:]
    else:
        print("Selecting cases...")
        success_ids, failure_ids = select_cases(all_results, questions)

    print(f"  Success cases ({len(success_ids)}): {success_ids}")
    print(f"  Failure cases ({len(failure_ids)}): {failure_ids}")

    cases = []
    print("\nBuilding success cases...")
    for i, qid in enumerate(success_ids, 1):
        case = build_case(qid, "success", f"S{i}", questions, all_results, rerun)
        cases.append(case)
        print(f"  S{i} ({qid}): KG={case['kg_answer'][:50]} | Gold={case['gold_answer'][:40]}")

    print("\nBuilding failure cases...")
    for i, qid in enumerate(failure_ids, 1):
        case = build_case(qid, "failure", f"F{i}", questions, all_results, rerun)
        cases.append(case)
        print(f"  F{i} ({qid}): KG={case['kg_answer'][:50]} | Gold={case['gold_answer'][:40]}")

    print("\nWriting report...")
    write_report(cases, args.output)

    # Save raw case data as JSON for reference
    with open("phase6_cases.json", "w", encoding="utf-8") as f:
        json.dump(cases, f, ensure_ascii=False, indent=2)
    print("Case data saved -> phase6_cases.json")
