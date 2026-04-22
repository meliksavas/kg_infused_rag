"""
KG-Infused RAG Pipeline
Ties together Modules 1, 2, and 3.

Usage:
    python pipeline.py                          # interactive mode
    python pipeline.py --question "..."         # single question
    python pipeline.py --eval questions.json    # evaluate full dataset

Pipeline flow:
    Query
      |
      v
  [Module 1] Spreading Activation
      --> seed entities (fulltext search)
      --> iterative neighbor expansion (LLM filters relevant triples)
      --> KG subgraph summary
      |
      v
  [Module 2] Query Expansion + Retrieval
      --> expanded query (LLM + KG summary)
      --> dual-query passage retrieval (Neo4j fulltext)
      |
      v
  [Module 3] Answer Generation
      --> passage note (LLM)
      --> KG-augmented note (LLM)
      --> final answer (LLM)
"""

import argparse
import json
import time
import os
from dataclasses import dataclass, asdict
from dotenv import load_dotenv

from module1_spreading_activation import spreading_activation
from module2_query_expansion import expand_query, dual_query_retrieval
from module3_answer_generation import (
    construct_passage_note,
    augment_with_kg,
    generate_answer,
)

load_dotenv()

K_E         = int(os.getenv("K_E",         "3"))
MAX_ROUNDS  = int(os.getenv("MAX_ROUNDS",  "6"))
K_P         = int(os.getenv("K_P",         "6"))


@dataclass
class PipelineResult:
    question:       str
    seed_entities:  list
    kg_summary:     str
    trace:          list
    expanded_query: str
    passages:       list
    passage_note:   str
    enriched_note:  str
    answer:         str
    elapsed_sec:    float


def run_pipeline(question: str, verbose: bool = False) -> PipelineResult:
    t0 = time.time()

    # ── Module 1 ──────────────────────────────────────────────────────────────
    if verbose:
        print("\n" + "=" * 60)
        print("MODULE 1 — KG-Guided Spreading Activation")
        print("=" * 60)
    kg_summary, triples, trace = spreading_activation(
        question, k_e=K_E, max_rounds=MAX_ROUNDS, verbose=verbose
    )
    seed_names = list({t["head"] for t in triples[:K_E]}) if triples else []
    if verbose:
        print(f"\nStep 4 — KG Summary")
        print(f"  {kg_summary}")

    # ── Module 2 ──────────────────────────────────────────────────────────────
    if verbose:
        print("\n" + "=" * 60)
        print("MODULE 2 — KG-Based Query Expansion & Retrieval")
        print("=" * 60)
    expanded = expand_query(question, kg_summary)
    passages = dual_query_retrieval(question, expanded, k_p=K_P)
    if verbose:
        print(f"\nStep 5 — Query Expansion")
        print(f"  Original : {question}")
        print(f"  Expanded : {expanded}")
        print(f"\nStep 6a — Dual-Query Retrieval ({len(passages)} passages)")
        for p in passages:
            print(f"  [{p['qid']}] {p['name']} (score={p['score']:.3f})")

    # ── Module 3 ──────────────────────────────────────────────────────────────
    if verbose:
        print("\n" + "=" * 60)
        print("MODULE 3 — KG-Augmented Answer Generation")
        print("=" * 60)
    passage_note  = construct_passage_note(question, passages)
    enriched_note = augment_with_kg(passage_note, kg_summary)
    answer        = generate_answer(question, enriched_note)
    if verbose:
        print(f"\nStep 6b — Passage Note")
        print(f"  {passage_note}")
        print(f"\nStep 6c — KG-Enriched Note")
        print(f"  {enriched_note}")
        print(f"\nStep 6d — Final Answer")
        print(f"  {answer}")

    elapsed = round(time.time() - t0, 2)
    return PipelineResult(
        question       = question,
        seed_entities  = seed_names,
        kg_summary     = kg_summary,
        trace          = trace,
        expanded_query = expanded,
        passages       = [p["name"] for p in passages],
        passage_note   = passage_note,
        enriched_note  = enriched_note,
        answer         = answer,
        elapsed_sec    = elapsed,
    )


def evaluate(questions_path: str, output_path: str = "eval_results.json", limit: int = 0):
    with open(questions_path, encoding="utf-8") as f:
        data = json.load(f)

    questions = data["questions"]
    if limit:
        questions = questions[:limit]
    results = []
    correct = 0

    print(f"Evaluating {len(questions)} questions...")
    for i, q in enumerate(questions, 1):
        print(f"\n[{i}/{len(questions)}] {q['question_text'][:70]}")
        result = run_pipeline(q["question_text"], verbose=True)

        gold = q.get("gold_answer", "").lower().strip()
        pred = result.answer.lower().strip()
        em   = gold in pred or pred in gold  # loose exact match
        correct += int(em)

        results.append({
            "question_id":    q["question_id"],
            "question_text":  q["question_text"],
            "gold_answer":    q.get("gold_answer"),
            "predicted":      result.answer,
            "exact_match":    em,
            "difficulty":     q.get("difficulty"),
            "domain":         q.get("domain"),
            "elapsed_sec":    result.elapsed_sec,
            "seed_entities":  result.seed_entities,
            "expanded_query": result.expanded_query,
            "passages":       result.passages,
            "kg_summary":     result.kg_summary,
            "trace":          result.trace,
        })
        print(f"  Gold: {gold[:60]} | EM: {em}")

    accuracy = correct / len(questions) if questions else 0
    output = {
        "summary": {
            "total":    len(questions),
            "correct":  correct,
            "accuracy": round(accuracy, 4),
        },
        "results": results,
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"\nAccuracy: {correct}/{len(questions)} = {accuracy:.1%}")
    print(f"Results saved to {output_path}")


def interactive():
    print("KG-Infused RAG Pipeline -- Interactive Mode")
    print("Type 'quit' to exit.\n")
    while True:
        question = input("Question: ").strip()
        if question.lower() in ("quit", "exit", "q"):
            break
        if not question:
            continue
        result = run_pipeline(question, verbose=True)
        print(f"\nAnswer: {result.answer}\n")
        print("-" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="KG-Infused RAG Pipeline")
    parser.add_argument("--question", type=str, help="Single question to answer")
    parser.add_argument("--eval",     type=str, help="Path to questions.json for evaluation")
    parser.add_argument("--output",   type=str, default="eval_results.json")
    parser.add_argument("--verbose",  action="store_true", default=True)
    parser.add_argument("--limit",    type=int, default=0,
                        help="Only evaluate first N questions (0=all); for quick testing")
    args = parser.parse_args()

    if args.eval:
        evaluate(args.eval, args.output, limit=args.limit)
    elif args.question:
        result = run_pipeline(args.question, verbose=args.verbose)
        print(f"\nAnswer: {result.answer}")
    else:
        interactive()