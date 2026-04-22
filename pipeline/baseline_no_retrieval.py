"""
Baseline 1 — No Retrieval (NoR)
Directly asks the LLM the question with no KG or passage retrieval.
Tests the LLM's parametric (built-in) knowledge only.

Usage:
    python baseline_no_retrieval.py                        # interactive
    python baseline_no_retrieval.py --question "..."       # single question
    python baseline_no_retrieval.py --eval questions.json  # evaluate dataset
"""

import argparse
import json
import time
import os
from dotenv import load_dotenv
import ollama

load_dotenv()
MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b-instruct")


def answer_no_retrieval(question: str, verbose: bool = False) -> dict:
    t0 = time.time()

    prompt = f"""Answer the following question using only your own knowledge.
Be concise and factual. If you are not sure, give your best answer.

Question: {question}

Answer:"""

    if verbose:
        print(f"\n[NoR] Question : {question}")

    resp = ollama.chat(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0.1},
    )
    answer = resp["message"]["content"].strip()
    elapsed = round(time.time() - t0, 2)

    if verbose:
        print(f"[NoR] Answer   : {answer}")
        print(f"[NoR] Time     : {elapsed}s")

    return {"answer": answer, "elapsed_sec": elapsed}


def evaluate(questions_path: str, output_path: str = "results_no_retrieval.json", limit: int = 0):
    with open(questions_path, encoding="utf-8") as f:
        data = json.load(f)

    questions = data["questions"]
    if limit:
        questions = questions[:limit]
    results = []
    correct = 0

    print(f"[NoR] Evaluating {len(questions)} questions...")
    for i, q in enumerate(questions, 1):
        print(f"\n[{i}/{len(questions)}] {q['question_text'][:70]}")
        out = answer_no_retrieval(q["question_text"], verbose=True)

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
            "elapsed_sec":   out["elapsed_sec"],
            "method":        "no_retrieval",
        })
        print(f"  Gold: {gold[:60]} | EM: {em}")

    accuracy = correct / len(questions) if questions else 0
    output = {
        "method":  "no_retrieval",
        "summary": {
            "total":    len(questions),
            "correct":  correct,
            "accuracy": round(accuracy, 4),
        },
        "results": results,
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"\n[NoR] Accuracy: {correct}/{len(questions)} = {accuracy:.1%}")
    print(f"[NoR] Results saved to {output_path}")


def interactive():
    print("Baseline: No Retrieval — Interactive Mode")
    print("Type 'quit' to exit.\n")
    while True:
        question = input("Question: ").strip()
        if question.lower() in ("quit", "exit", "q"):
            break
        if not question:
            continue
        out = answer_no_retrieval(question, verbose=True)
        print(f"\nAnswer: {out['answer']}\n")
        print("-" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Baseline: No Retrieval")
    parser.add_argument("--question", type=str)
    parser.add_argument("--eval",     type=str)
    parser.add_argument("--output",   type=str, default="results_no_retrieval.json")
    parser.add_argument("--limit",    type=int, default=0,
                        help="Only evaluate first N questions (0=all)")
    args = parser.parse_args()

    if args.eval:
        evaluate(args.eval, args.output, limit=args.limit)
    elif args.question:
        out = answer_no_retrieval(args.question, verbose=True)
        print(f"\nAnswer: {out['answer']}")
    else:
        interactive()
