"""
Module 2 -- KG-Based Query Expansion

Steps:
  1. Expand the original query using the KG summary from Module 1
  2. Dual-query retrieval: each query fetches k_p/2 passages
     (passages = entity descriptions retrieved from Neo4j fulltext index)
"""

import os
from dotenv import load_dotenv
from neo4j import GraphDatabase
import ollama

load_dotenv()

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

DB    = "wikidata5m"
MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b-instruct")


def _run(query, **params):
    with _get_driver().session(database=DB) as s:
        return list(s.run(query, **params))


def _llm(prompt: str) -> str:
    resp = ollama.chat(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0.2},
    )
    return resp["message"]["content"].strip()


# ── Step 1: Query Expansion ───────────────────────────────────────────────────

def expand_query(original_query: str, kg_summary: str) -> str:
    """
    Use the KG summary to enrich the original query.
    Returns an expanded query string.
    """
    if not kg_summary:
        return original_query

    prompt = f"""You are a search query optimizer. Given an original question and background
knowledge from a knowledge graph, create an expanded search query.

Rules:
- Extract specific entity names from the KG background and include them in the query
- The expanded query should complement the original (retrieve different but related passages)
- Keep it concise (1-2 sentences), suitable for document retrieval
- Do NOT use placeholders — use actual names from the KG background

Original question: "{original_query}"

KG background knowledge:
{kg_summary}

Write ONLY the expanded query, nothing else."""

    return _llm(prompt)


# ── Step 2: Passage Retrieval ─────────────────────────────────────────────────

def _sanitize_for_lucene(text: str) -> str:
    """Strip characters that break Lucene fulltext queries."""
    import re
    # Remove quotes, slashes, and other Lucene special chars
    cleaned = re.sub(r'[\"\'\/\\\+\-\!\(\)\{\}\[\]\^\~\*\?\:\|]', ' ', text)
    # Collapse whitespace
    return " ".join(cleaned.split())


def retrieve_passages(query: str, k: int = 5) -> list[dict]:
    """
    Retrieve k passages from the Neo4j fulltext index.
    Each passage is an entity description from Wikidata5M.
    """
    terms = _sanitize_for_lucene(" ".join(query.split()[:10]))

    results = _run("""
        CALL db.index.fulltext.queryNodes("entity_search", $terms)
        YIELD node, score
        WHERE node.description IS NOT NULL AND size(node.description) > 50
        RETURN node.entityId AS qid,
               node.name     AS name,
               node.description AS passage,
               score
        LIMIT $k
    """, terms=terms, k=k)

    return [
        {"qid": r["qid"], "name": r["name"],
         "passage": r["passage"], "score": r["score"]}
        for r in results
    ]


def dual_query_retrieval(original_query: str,
                         expanded_query: str,
                         k_p: int = 6) -> list[dict]:
    """
    Retrieve k_p/2 passages with the original query and
    k_p/2 passages with the expanded query. Merge and deduplicate.
    """
    half = max(k_p // 2, 1)

    original_passages = retrieve_passages(_sanitize_for_lucene(original_query), k=half)
    expanded_passages = retrieve_passages(_sanitize_for_lucene(expanded_query),  k=half)

    # Merge, deduplicate by qid, keep highest score
    seen: dict[str, dict] = {}
    for p in original_passages + expanded_passages:
        qid = p["qid"]
        if qid not in seen or p["score"] > seen[qid]["score"]:
            seen[qid] = p

    # Sort by score descending
    merged = sorted(seen.values(), key=lambda x: -x["score"])
    return merged[:k_p]