"""
Module 3 -- KG-Augmented Answer Generation

Steps:
  1. Passage note construction  -- summarize retrieved passages into a focused note
  2. KG-guided augmentation     -- merge passage note + KG subgraph summary
  3. Answer generation          -- generate final answer from the enriched note
"""

import os
from dotenv import load_dotenv
import ollama

load_dotenv()

MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b-instruct")


def _llm(prompt: str) -> str:
    resp = ollama.chat(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0.1},
    )
    return resp["message"]["content"].strip()


# ── Step 1: Passage Note Construction ────────────────────────────────────────

def construct_passage_note(query: str, passages: list[dict]) -> str:
    """
    Summarize retrieved passages into a query-focused note.
    Distills only information relevant to answering the question.
    """
    if not passages:
        return ""

    passage_text = "\n\n".join(
        f"[{i+1}] {p['name']}: {p['passage']}"
        for i, p in enumerate(passages)
    )

    prompt = f"""You are a research assistant. Read the following passages and write a
concise note (3-5 sentences) containing only information relevant to answering
this question: "{query}"

Passages:
{passage_text}

Write only the note, no preamble."""

    return _llm(prompt)


# ── Step 2: KG-Guided Augmentation ───────────────────────────────────────────

def augment_with_kg(passage_note: str, kg_summary: str) -> str:
    """
    Merge the passage note with the KG subgraph summary into an enriched note.
    KG facts fill gaps or add precision to the passage-based note.
    """
    if not kg_summary:
        return passage_note
    if not passage_note:
        return kg_summary

    prompt = f"""You are a knowledge integration assistant. Combine the following two
information sources into a single coherent fact note (5-7 sentences).
Avoid repetition. Prefer specific facts from the KG when both sources conflict.

Passage-based note:
{passage_note}

Knowledge graph facts:
{kg_summary}

Write only the combined note."""

    return _llm(prompt)


# ── Step 3: Answer Generation ─────────────────────────────────────────────────

def generate_answer(query: str, enriched_note: str) -> str:
    """
    Generate the final answer conditioned on the original query
    and the enriched fact note.
    """
    context = enriched_note if enriched_note else "No context available."

    prompt = f"""Answer the following question based on the provided context.
Be concise and factual. If the answer is not in the context, say "I don't know."

Question: {query}

Context:
{context}

Answer:"""

    return _llm(prompt)