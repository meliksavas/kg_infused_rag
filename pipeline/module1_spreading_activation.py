"""
Module 1 -- KG-Guided Spreading Activation

Steps:
  1. Seed entity initialization  -- top k_e entities by fulltext similarity to query
  2. Iterative spreading         -- expand neighbors, LLM selects relevant triples
  3. Subgraph summarization      -- LLM converts collected triples to natural language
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
        options={"temperature": 0.1},
    )
    return resp["message"]["content"].strip()


# ── Step 1: Seed Entity Initialization ───────────────────────────────────────

def extract_entity_terms(query: str) -> list[str]:
    """Use LLM to extract and correct entity names from the query."""
    prompt = f"""Extract all named entities (people, places, organizations, teams) from this question.
Correct any obvious spelling mistakes. Return each entity on a separate line, nothing else.

Question: {query}"""
    raw = _llm(prompt)
    terms = [line.strip("- •*").strip() for line in raw.splitlines() if line.strip()]
    return terms if terms else [query]


def _search_entity(term: str, k: int) -> list:
    import re
    safe = re.sub(r'[\"\'\/\\\+\-\!\(\)\{\}\[\]\^\~\*\?\:\|]', ' ', term)
    safe = " ".join(safe.split())
    try:
        return _run("""
            CALL db.index.fulltext.queryNodes("entity_search", $t)
            YIELD node, score
            WHERE node.description IS NOT NULL
            RETURN node.entityId AS qid, node.name AS name,
                   node.description AS description, score
            LIMIT $k
        """, t=safe, k=k)
    except Exception:
        return []


def find_seed_entities(query: str, k_e: int = 3) -> list[dict]:
    """Return top k_e entities from Neo4j fulltext search on the query."""
    candidate_terms = extract_entity_terms(query)

    seen: dict[str, dict] = {}
    for term in candidate_terms:
        for r in _search_entity(term, k=k_e * 2):
            qid = r["qid"]
            if qid not in seen or r["score"] > seen[qid]["score"]:
                seen[qid] = dict(r)

    # Fallback: search on full query if nothing found
    if not seen:
        for r in _search_entity(query, k=k_e * 2):
            seen[r["qid"]] = dict(r)

    ranked = sorted(seen.values(), key=lambda x: -x["score"])
    return ranked[:k_e]


# ── Step 2: Iterative Spreading Activation ────────────────────────────────────

def get_neighbors(entity_qids: list[str],
                  max_triples_per_entity: int = 20) -> list[dict]:
    """Fetch 1-hop outgoing triples including tail descriptions."""
    triples = _run("""
        UNWIND $qids AS qid
        MATCH (e:Entity {entityId: qid})-[r]->(n)
        WHERE n.name IS NOT NULL
        RETURN e.entityId AS head_id, e.name AS head,
               r.rel_name AS relation, r.relationId AS pid,
               n.entityId AS tail_id, n.name AS tail,
               n.description AS tail_desc
        LIMIT $limit
    """, qids=entity_qids, limit=len(entity_qids) * max_triples_per_entity)
    return [dict(t) for t in triples]


def select_relevant_triples(query: str,
                             triples: list[dict],
                             max_select: int = 10) -> list[dict]:
    """Ask the LLM to select triples relevant to the query."""
    if not triples:
        return []

    triple_lines = "\n".join(
        f"[{i}] {t['head']} --[{t['relation']}]--> {t['tail']}"
        + (f"\n     desc: {str(t.get('tail_desc') or '')[:120]}" if t.get('tail_desc') else "")
        for i, t in enumerate(triples)
    )
    prompt = f"""Given the question: "{query}"

Below are possible hops in the knowledge graph. Each shows:
  [index] Entity --[relation]--> Neighbor
          desc: short description of the neighbor

Select the indices of hops that are most useful for answering the question.
Return ONLY a comma-separated list of index numbers (e.g. 0,3,7).
If none are relevant, return "none".

Possible hops:
{triple_lines}"""

    response = _llm(prompt)
    if response.strip().lower() == "none":
        return []

    selected = []
    for token in response.replace(" ", "").split(","):
        try:
            idx = int(token.strip())
            if 0 <= idx < len(triples):
                selected.append(triples[idx])
        except ValueError:
            continue
    return selected[:max_select]


def spreading_activation(query: str,
                         k_e: int = 3,
                         max_rounds: int = 6,
                         max_entities_per_round: int = 5,
                         max_triples_per_entity: int = 20,
                         verbose: bool = False) -> tuple[str, list[dict], list[dict]]:
    """
    Main spreading activation loop.

    Returns:
        kg_summary  -- natural language summary of the collected subgraph
        all_triples -- list of all selected triple dicts
        trace       -- per-round trace for inspection
    """
    extracted_terms = extract_entity_terms(query)
    seeds = find_seed_entities(query, k_e)

    trace = []

    if verbose:
        print(f"\nStep 1 — Seed Entity Detection")
        print(f"  Extracted terms : {extracted_terms}")
        print(f"  Seed entities   :")
        for s in seeds:
            print(f"    [{s['qid']}] {s['name']} (score={s['score']:.3f})")
            print(f"           {str(s['description'])[:100]}")

    if not seeds:
        return "", [], trace

    visited_qids = {s["qid"] for s in seeds}
    current_qids = [s["qid"] for s in seeds]
    all_selected_triples: list[dict] = []

    for round_num in range(1, max_rounds + 1):
        if not current_qids:
            break

        neighbors = get_neighbors(current_qids, max_triples_per_entity)

        if verbose:
            print(f"\nStep {1 + round_num} — Round {round_num} Activation")
            print(f"    Active entities : {[s['name'] for s in seeds if s['qid'] in current_qids] or current_qids}")
            print(f"    Neighbors found : {len(neighbors)}")
            for t in neighbors[:8]:
                desc = str(t.get('tail_desc') or '')[:80]
                print(f"      {t['head']} --[{t['relation']}]--> {t['tail']}")
                if desc:
                    print(f"        desc: {desc}")
            if len(neighbors) > 8:
                print(f"      ... (+{len(neighbors)-8} more)")

        if not neighbors:
            if verbose:
                print("    No neighbors found, stopping.")
            break

        selected = select_relevant_triples(query, neighbors)

        if verbose:
            print(f"    LLM selected    : {len(selected)} triples")
            for t in selected:
                print(f"      >> {t['head']} --[{t['relation']}]--> {t['tail']}")

        trace.append({
            "round":          round_num,
            "active_qids":    current_qids[:],
            "neighbors":      len(neighbors),
            "selected":       [f"{t['head']} --[{t['relation']}]--> {t['tail']}" for t in selected],
        })

        if not selected:
            if verbose:
                print("    LLM found nothing relevant, stopping.")
            break

        all_selected_triples.extend(selected)

        next_qids = []
        for t in selected:
            if t["tail_id"] not in visited_qids:
                visited_qids.add(t["tail_id"])
                next_qids.append(t["tail_id"])
            if len(next_qids) >= max_entities_per_round:
                break

        current_qids = next_qids

    # Deduplicate
    seen = set()
    unique_triples = []
    for t in all_selected_triples:
        key = (t["head_id"], t["pid"], t["tail_id"])
        if key not in seen:
            seen.add(key)
            unique_triples.append(t)

    kg_summary = summarize_subgraph(query, unique_triples)

    if verbose:
        print(f"\n  Total triples collected : {len(unique_triples)}")
        print(f"  KG Summary : {kg_summary[:200]}")

    return kg_summary, unique_triples, trace


# ── Step 3: Subgraph Summarization ───────────────────────────────────────────

def summarize_subgraph(query: str, triples: list[dict]) -> str:
    """Convert collected triples into a natural language summary with entity names filled in."""
    if not triples:
        return ""

    triple_lines = "\n".join(
        f"- {t['head']} --[{t['relation']}]--> {t['tail']}"
        for t in triples
    )
    prompt = f"""You are a knowledge assistant. Given the following knowledge graph triples,
write 2-4 factual sentences that answer or help answer this question: "{query}"

Rules:
- Always use the ACTUAL entity names from the triples (never use placeholders like [Name] or [City])
- Connect the facts in a logical chain following the reasoning path
- Be concise and factual

Triples:
{triple_lines}

Summary:"""

    return _llm(prompt)