"""
Baseline 3 — Vanilla Query Expansion (Vanilla QE)
LLM expands the query using only its own parametric knowledge (no KG).
Dual-query retrieval with original + expanded query.
Isolates KG's contribution vs. query expansion alone.

Usage:
    python baseline_vanilla_qe.py                        # interactive
    python baseline_vanilla_qe.py --question "..."       # single question
    python baseline_vanilla_qe.py --eval questions.json  # evaluate dataset
"""

import argparse
import json
import re
import time
import os
from dotenv import load_dotenv
from neo4j import GraphDatabase
import ollama

load_dotenv()

MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b-instruct")
DB    = "wikidata5m"
K_P   = int(os.getenv("K_P", "6"))

_driver = None

def _get_driver():
    global _driver
    if _driver is None:
        _driver = GraphDatabase.driver(
            os.getenv("NEO4J_URI", "bolt://localhost:7687"),
            auth=(os.getenv("NEO4J_USER", "neo4j"),
                  os.getenv("NEO4J_PASSWORD", "password")),
        )
    return _driver


def _sanitize(text: str) -> str:
    cleaned = re.sub(r'[\"\'\/\\\+\-\!\(\)\{\}\[\]\^\~\*\?\:\|]', ' ', text)
    return " ".join(cleaned.split())


def _llm(prompt: str) -> str:
    resp = ollama.chat(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0.2},
    )
    return resp["message"]["content"].strip()


def expand_query_no_kg(question: str) -> str:
    """Expand query using only LLM parametric knowledge — no KG context."""
    prompt = f"""You are a search query optimizer.
Rewrite the following question as an expanded search query that will help
retrieve relevant Wikipedia passages to answer it.

Rules:
- Use your own knowledge to add relevant entity names, synonyms, or context
- Keep it concise (1-2 sentences), suitable for document retrieval
- Do NOT use placeholders — use actual names if you know them

Original question: "{question}"

Write ONLY the expanded query, nothing else."""
    return _llm(prompt)


def retrieve_passages(query: str, k: int = K_P) -> list[dict]:
    terms = _sanitize(" ".join(query.split()[:10]))
    with _get_driver().session(database=DB) as s:
        results = list(s.run("""
            CALL db.index.fulltext.queryNodes("entity_search", $terms)
            YIELD node, score
            WHERE node.description IS NOT NULL AND size(node.description) > 50
            RETURN node.entityId AS qid,
                   node.name     AS name,
                   node.description AS passage,
                   score
            LIMIT $k
        """, terms=terms, k=k))
    return [{"qid": r["qid"], "name": r["name"],
             "passage": r["passage"], "score": r["score"]} for r in results]


def dual_retrieve(original: str, expanded: str, k_p: int = K_P) -> list[dict]:
    half = max(k_p // 2, 1)
    p1 = retrieve_passages(_sanitize(original),  k=half)
    p2 = retrieve_passages(_sanitize(expanded),  k=half)
    seen: dict[str, dict] = {}
    for p in p1 + p2:
        if p["qid"] not in seen or p["score"] > seen[p["qid"]]["score"]:
            seen[p["qid"]] = p
    return sorted(seen.values(), key=lambda x: -x["score"])[:k_p]


def answer_vanilla_qe(question: str, verbose: bool = False) -> dict:
    t0 = time.time()

    # Step 1 — Expand query with LLM (no KG)
    expanded = expand_query_no_kg(question)

    # Step 2 — Dual-query retrieval
    passages = dual_retrieve(question, expanded)

    if verbose:
        print(f"\n[VanillaQE] Question       : {question}")
        print(f"[VanillaQE] Expanded query : {expanded}")
        print(f"[VanillaQE] Retrieved {len(passages)} passages:")
        for p in passages:
            print(f"  [{p['qid']}] {p['name']} (score={p['score']:.3f})")

    # Step 3 — Generate answer
    context = "\n\n".join(
        f"[{i+1}] {p['name']}: {p['passage']}"
        for i, p in enumerate(passages)
    ) if passages else "No relevant passages found."

    prompt = f"""Answer the following question based on the provided passages.
Be concise and factual. If the answer is not in the passages, say "I don't know."

Question: {question}

Passages:
{context}

Answer:"""

    resp = ollama.chat(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0.1},
    )
    answer  = resp["message"]["content"].strip()
    elapsed = round(time.time() - t0, 2)

    if verbose:
        print(f"[VanillaQE] Answer         : {answer}")
        print(f"[VanillaQE] Time           : {elapsed}s")

    return {
        "answer":         answer,
        "expanded_query": expanded,
        "passages":       [p["name"] for p in passages],
        "elapsed_sec":    elapsed,
    }


def evaluate(questions_path: str, output_path: str = "results_vanilla_qe.json", limit: int = 0):
    with open(questions_path, encoding="utf-8") as f:
        data = json.load(f)

    questions = data["questions"]
    if limit:
        questions = questions[:limit]
    results   = []
    correct   = 0

    print(f"[VanillaQE] Evaluating {len(questions)} questions...")
    for i, q in enumerate(questions, 1):
        print(f"\n[{i}/{len(questions)}] {q['question_text'][:70]}")
        out = answer_vanilla_qe(q["question_text"], verbose=True)

        gold = q.get("gold_answer", "").lower().strip()
        pred = out["answer"].lower().strip()
        em   = gold in pred or pred in gold
        correct += int(em)

        results.append({
            "question_id":    q["question_id"],
            "question_text":  q["question_text"],
            "gold_answer":    q.get("gold_answer"),
            "predicted":      out["answer"],
            "exact_match":    em,
            "difficulty":     q.get("difficulty"),
            "domain":         q.get("domain"),
            "expanded_query": out["expanded_query"],
            "passages":       out["passages"],
            "elapsed_sec":    out["elapsed_sec"],
            "method":         "vanilla_qe",
        })
        print(f"  Gold: {gold[:60]} | EM: {em}")

    accuracy = correct / len(questions) if questions else 0
    output = {
        "method":  "vanilla_qe",
        "summary": {
            "total":    len(questions),
            "correct":  correct,
            "accuracy": round(accuracy, 4),
        },
        "results": results,
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"\n[VanillaQE] Accuracy: {correct}/{len(questions)} = {accuracy:.1%}")
    print(f"[VanillaQE] Results saved to {output_path}")


def interactive():
    print("Baseline: Vanilla QE — Interactive Mode")
    print("Type 'quit' to exit.\n")
    while True:
        question = input("Question: ").strip()
        if question.lower() in ("quit", "exit", "q"):
            break
        if not question:
            continue
        out = answer_vanilla_qe(question, verbose=True)
        print(f"\nAnswer: {out['answer']}\n")
        print("-" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Baseline: Vanilla QE")
    parser.add_argument("--question", type=str)
    parser.add_argument("--eval",     type=str)
    parser.add_argument("--output",   type=str, default="results_vanilla_qe.json")
    parser.add_argument("--limit",    type=int, default=0,
                        help="Only evaluate first N questions (0=all)")
    args = parser.parse_args()

    if args.eval:
        evaluate(args.eval, args.output, limit=args.limit)
    elif args.question:
        out = answer_vanilla_qe(args.question, verbose=True)
        print(f"\nAnswer: {out['answer']}")
    else:
        interactive()