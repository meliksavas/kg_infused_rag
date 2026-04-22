"""
Baseline 2 — Vanilla RAG
Passage retrieval using the original query only, no KG traversal, no query expansion.
Corpus: Wikidata5M entity descriptions (Wikipedia-derived passages, indexed in Neo4j).

Usage:
    python baseline_vanilla_rag.py                        # interactive
    python baseline_vanilla_rag.py --question "..."       # single question
    python baseline_vanilla_rag.py --eval questions.json  # evaluate dataset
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


def retrieve_passages(query: str, k: int = K_P) -> list[dict]:
    """Retrieve top-k Wikipedia passages from Neo4j fulltext index."""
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


def answer_vanilla_rag(question: str, verbose: bool = False) -> dict:
    t0 = time.time()

    # Step 1 — Retrieve
    passages = retrieve_passages(question)

    if verbose:
        print(f"\n[VanillaRAG] Question : {question}")
        print(f"[VanillaRAG] Retrieved {len(passages)} passages:")
        for p in passages:
            print(f"  [{p['qid']}] {p['name']} (score={p['score']:.3f})")
            print(f"    {p['passage'][:100]}...")

    # Step 2 — Generate answer from passages
    if not passages:
        context = "No relevant passages found."
    else:
        context = "\n\n".join(
            f"[{i+1}] {p['name']}: {p['passage']}"
            for i, p in enumerate(passages)
        )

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
        print(f"[VanillaRAG] Answer  : {answer}")
        print(f"[VanillaRAG] Time    : {elapsed}s")

    return {
        "answer":      answer,
        "passages":    [p["name"] for p in passages],
        "elapsed_sec": elapsed,
    }


def evaluate(questions_path: str, output_path: str = "results_vanilla_rag.json", limit: int = 0):
    with open(questions_path, encoding="utf-8") as f:
        data = json.load(f)

    questions = data["questions"]
    if limit:
        questions = questions[:limit]
    results   = []
    correct   = 0

    print(f"[VanillaRAG] Evaluating {len(questions)} questions...")
    for i, q in enumerate(questions, 1):
        print(f"\n[{i}/{len(questions)}] {q['question_text'][:70]}")
        out = answer_vanilla_rag(q["question_text"], verbose=True)

        gold = q.get("gold_answer", "").lower().strip()
        pred = out["answer"].lower().strip()
        em   = gold in pred or pred in gold
        correct += int(em)

        results.append({
            "question_id":   q["question_id"],
            "question_text": q["question_text"],
            "gold_answer":   q.get("gold_answer"),
            "predicted":     out["answer"],
            "exact_match":   em,
            "difficulty":    q.get("difficulty"),
            "domain":        q.get("domain"),
            "passages":      out["passages"],
            "elapsed_sec":   out["elapsed_sec"],
            "method":        "vanilla_rag",
        })
        print(f"  Gold: {gold[:60]} | EM: {em}")

    accuracy = correct / len(questions) if questions else 0
    output = {
        "method":  "vanilla_rag",
        "summary": {
            "total":    len(questions),
            "correct":  correct,
            "accuracy": round(accuracy, 4),
        },
        "results": results,
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"\n[VanillaRAG] Accuracy: {correct}/{len(questions)} = {accuracy:.1%}")
    print(f"[VanillaRAG] Results saved to {output_path}")


def interactive():
    print("Baseline: Vanilla RAG — Interactive Mode")
    print("Type 'quit' to exit.\n")
    while True:
        question = input("Question: ").strip()
        if question.lower() in ("quit", "exit", "q"):
            break
        if not question:
            continue
        out = answer_vanilla_rag(question, verbose=True)
        print(f"\nAnswer: {out['answer']}\n")
        print("-" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Baseline: Vanilla RAG")
    parser.add_argument("--question", type=str)
    parser.add_argument("--eval",     type=str)
    parser.add_argument("--output",   type=str, default="results_vanilla_rag.json")
    parser.add_argument("--limit",    type=int, default=0,
                        help="Only evaluate first N questions (0=all)")
    args = parser.parse_args()

    if args.eval:
        evaluate(args.eval, args.output, limit=args.limit)
    elif args.question:
        out = answer_vanilla_rag(args.question, verbose=True)
        print(f"\nAnswer: {out['answer']}")
    else:
        interactive()