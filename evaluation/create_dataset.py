"""
Phase 3 -- Multi-Hop Question Creation (Turkish Cinema)

1. Queries Neo4j for verified 2-hop, 3-hop, and comparison paths
2. Uses Ollama (qwen2.5:7b-instruct) to formulate natural language questions
3. Saves output to questions.json

Requirements:
  - Neo4j running with wikidata5m database
  - Ollama running with qwen2.5:7b-instruct pulled
"""

import os
import json
import time
from dotenv import load_dotenv
from neo4j import GraphDatabase
import ollama

load_dotenv()

driver = GraphDatabase.driver(
    os.getenv("NEO4J_URI", "bolt://localhost:7687"),
    auth=(os.getenv("NEO4J_USER", "neo4j"), os.getenv("NEO4J_PASSWORD", "password")),
)
DB = "wikidata5m"
MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b-instruct")
TURKEY_QID = "Q43"

questions = []
used_paths = set()  # avoid duplicate paths


def run(query, **params):
    with driver.session(database=DB) as s:
        return list(s.run(query, **params))


def ask_llm(prompt: str) -> str:
    resp = ollama.chat(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0.3},
    )
    return resp["message"]["content"].strip()


def make_qid(n: int) -> str:
    return f"TR_{n:03d}"


def path_key(*parts) -> str:
    return "||".join(str(p) for p in parts)


# ─────────────────────────────────────────────────────────────────────────────
# 2-HOP PATHS
# ─────────────────────────────────────────────────────────────────────────────

TWO_HOP_TEMPLATES = [
    # (query, path_desc, question_template_hint)
    (
        """
        MATCH (film)-[r1 {relationId:'P495'}]->(t:Entity {entityId:$qid})
        MATCH (film)-[r2 {relationId:'P57'}]->(director)
        MATCH (director)-[r3 {relationId:'P19'}]->(city)
        WHERE film.name IS NOT NULL AND director.name IS NOT NULL AND city.name IS NOT NULL
        RETURN film.name AS a, director.name AS b, city.name AS c,
               film.entityId AS a_id, director.entityId AS b_id, city.entityId AS c_id
        ORDER BY rand() LIMIT 15
        """,
        "Film → director → place of birth",
        "What is the birthplace of the director of {a}?",
    ),
    (
        """
        MATCH (film)-[r1 {relationId:'P495'}]->(t:Entity {entityId:$qid})
        MATCH (film)-[r2 {relationId:'P57'}]->(director)
        MATCH (director)-[r3 {relationId:'P166'}]->(award)
        WHERE film.name IS NOT NULL AND director.name IS NOT NULL AND award.name IS NOT NULL
        RETURN film.name AS a, director.name AS b, award.name AS c,
               film.entityId AS a_id, director.entityId AS b_id, award.entityId AS c_id
        ORDER BY rand() LIMIT 10
        """,
        "Film → director → award received",
        "What award did the director of {a} receive?",
    ),
    (
        """
        MATCH (film)-[r1 {relationId:'P495'}]->(t:Entity {entityId:$qid})
        MATCH (film)-[r2 {relationId:'P57'}]->(director)
        MATCH (director)-[r3 {relationId:'P27'}]->(country)
        WHERE film.name IS NOT NULL AND director.name IS NOT NULL AND country.name IS NOT NULL
          AND country.entityId <> $qid
        RETURN film.name AS a, director.name AS b, country.name AS c,
               film.entityId AS a_id, director.entityId AS b_id, country.entityId AS c_id
        ORDER BY rand() LIMIT 8
        """,
        "Film → director → country of citizenship",
        "What is the nationality of the director of {a}?",
    ),
    (
        """
        MATCH (film)-[r1 {relationId:'P495'}]->(t:Entity {entityId:$qid})
        MATCH (film)-[r2 {relationId:'P161'}]->(actor)
        MATCH (actor)-[r3 {relationId:'P19'}]->(city)
        WHERE film.name IS NOT NULL AND actor.name IS NOT NULL AND city.name IS NOT NULL
        RETURN film.name AS a, actor.name AS b, city.name AS c,
               film.entityId AS a_id, actor.entityId AS b_id, city.entityId AS c_id
        ORDER BY rand() LIMIT 10
        """,
        "Film → cast member → place of birth",
        "Where was a cast member of {a} born?",
    ),
    (
        """
        MATCH (film)-[r1 {relationId:'P495'}]->(t:Entity {entityId:$qid})
        MATCH (film)-[r2 {relationId:'P57'}]->(director)
        MATCH (director)-[r3 {relationId:'P69'}]->(university)
        WHERE film.name IS NOT NULL AND director.name IS NOT NULL AND university.name IS NOT NULL
        RETURN film.name AS a, director.name AS b, university.name AS c,
               film.entityId AS a_id, director.entityId AS b_id, university.entityId AS c_id
        ORDER BY rand() LIMIT 8
        """,
        "Film → director → educated at",
        "Which university did the director of {a} attend?",
    ),
]

# ─────────────────────────────────────────────────────────────────────────────
# 3-HOP PATHS
# ─────────────────────────────────────────────────────────────────────────────

THREE_HOP_TEMPLATES = [
    (
        """
        MATCH (film)-[r1 {relationId:'P495'}]->(t:Entity {entityId:$qid})
        MATCH (film)-[r2 {relationId:'P57'}]->(director)
        MATCH (director)-[r3 {relationId:'P19'}]->(city)
        MATCH (city)-[r4 {relationId:'P17'}]->(country)
        WHERE film.name IS NOT NULL AND director.name IS NOT NULL
          AND city.name IS NOT NULL AND country.name IS NOT NULL
        RETURN film.name AS a, director.name AS b, city.name AS c, country.name AS d,
               film.entityId AS a_id, director.entityId AS b_id,
               city.entityId AS c_id, country.entityId AS d_id
        ORDER BY rand() LIMIT 10
        """,
        "Film → director → birth city → country",
        "In which country was the director of {a} born?",
    ),
    (
        """
        MATCH (film)-[r1 {relationId:'P495'}]->(t:Entity {entityId:$qid})
        MATCH (film)-[r2 {relationId:'P57'}]->(director)
        MATCH (director)-[r3 {relationId:'P19'}]->(city)
        MATCH (city)-[r4 {relationId:'P131'}]->(region)
        WHERE film.name IS NOT NULL AND director.name IS NOT NULL
          AND city.name IS NOT NULL AND region.name IS NOT NULL
        RETURN film.name AS a, director.name AS b, city.name AS c, region.name AS d,
               film.entityId AS a_id, director.entityId AS b_id,
               city.entityId AS c_id, region.entityId AS d_id
        ORDER BY rand() LIMIT 8
        """,
        "Film → director → birth city → administrative region",
        "In which region is the birthplace of the director of {a} located?",
    ),
    (
        """
        MATCH (film)-[r1 {relationId:'P495'}]->(t:Entity {entityId:$qid})
        MATCH (film)-[r2 {relationId:'P161'}]->(actor)
        MATCH (actor)-[r3 {relationId:'P19'}]->(city)
        MATCH (city)-[r4 {relationId:'P17'}]->(country)
        WHERE film.name IS NOT NULL AND actor.name IS NOT NULL
          AND city.name IS NOT NULL AND country.name IS NOT NULL
        RETURN film.name AS a, actor.name AS b, city.name AS c, country.name AS d,
               film.entityId AS a_id, actor.entityId AS b_id,
               city.entityId AS c_id, country.entityId AS d_id
        ORDER BY rand() LIMIT 8
        """,
        "Film → cast member → birth city → country",
        "In which country was a cast member of {a} born?",
    ),
    (
        """
        MATCH (film)-[r1 {relationId:'P495'}]->(t:Entity {entityId:$qid})
        MATCH (film)-[r2 {relationId:'P57'}]->(director)
        MATCH (director)-[r3 {relationId:'P69'}]->(university)
        MATCH (university)-[r4 {relationId:'P17'}]->(country)
        WHERE film.name IS NOT NULL AND director.name IS NOT NULL
          AND university.name IS NOT NULL AND country.name IS NOT NULL
        RETURN film.name AS a, director.name AS b, university.name AS c, country.name AS d,
               film.entityId AS a_id, director.entityId AS b_id,
               university.entityId AS c_id, country.entityId AS d_id
        ORDER BY rand() LIMIT 5
        """,
        "Film → director → university → country",
        "In which country is the university where the director of {a} studied?",
    ),
]

# ─────────────────────────────────────────────────────────────────────────────
# COMPARISON PATHS
# ─────────────────────────────────────────────────────────────────────────────

COMPARISON_QUERY = """
    MATCH (f1)-[r1 {relationId:'P495'}]->(t:Entity {entityId:$qid})
    MATCH (f2)-[r2 {relationId:'P495'}]->(t)
    MATCH (f1)-[rd1 {relationId:'P57'}]->(d1)
    MATCH (f2)-[rd2 {relationId:'P57'}]->(d2)
    MATCH (d1)-[rb1 {relationId:'P569'}]->(birth1)
    MATCH (d2)-[rb2 {relationId:'P569'}]->(birth2)
    WHERE f1.entityId < f2.entityId
      AND d1.entityId <> d2.entityId
      AND f1.name IS NOT NULL AND f2.name IS NOT NULL
      AND d1.name IS NOT NULL AND d2.name IS NOT NULL
      AND birth1.name IS NOT NULL AND birth2.name IS NOT NULL
    RETURN f1.name AS film1, d1.name AS dir1, birth1.name AS birth1,
           f2.name AS film2, d2.name AS dir2, birth2.name AS birth2,
           f1.entityId AS f1_id, f2.entityId AS f2_id,
           d1.entityId AS d1_id, d2.entityId AS d2_id
    ORDER BY rand() LIMIT 10
"""


# ─────────────────────────────────────────────────────────────────────────────
# GENERATE QUESTIONS
# ─────────────────────────────────────────────────────────────────────────────

def generate_question_text(template_hint: str, path_data: dict) -> str:
    prompt = f"""You are creating a factual multi-hop question for a QA dataset about Turkish cinema.

Path: {path_data['reasoning_path']}
Template hint: {template_hint}

Write ONE concise English question that requires following this exact path to answer.
Return ONLY the question text, nothing else."""
    return ask_llm(prompt)


print("=" * 60)
print("Phase 3: Multi-Hop Question Generation")
print("=" * 60)


# ── 2-hop questions ──────────────────────────────────────────────────────────
print("\nGenerating 2-hop questions...")
for cypher, path_desc, hint in TWO_HOP_TEMPLATES:
    rows = run(cypher, qid=TURKEY_QID)
    for row in rows:
        key = path_key(row["a_id"], row["b_id"], row["c_id"])
        if key in used_paths:
            continue
        used_paths.add(key)

        reasoning = f"{row['a']} -> {path_desc.split('→')[1].strip()} -> {row['b']} -> {path_desc.split('→')[2].strip()} -> {row['c']}"
        path_data = {"reasoning_path": reasoning}
        q_text = generate_question_text(hint.format(a=row["a"]), path_data)

        questions.append({
            "question_id":    make_qid(len(questions) + 1),
            "question_text":  q_text,
            "reasoning_path": [row["a"], path_desc.split("→")[1].strip(),
                               row["b"], path_desc.split("→")[2].strip(), row["c"]],
            "entity_ids":     {"A": row["a_id"], "B": row["b_id"], "C": row["c_id"]},
            "gold_answer":    row["c"],
            "difficulty":     "2-hop",
            "domain":         "cinema",
        })
        print(f"  [{len(questions):02d}] {q_text[:80]}")

        if len([q for q in questions if q["difficulty"] == "2-hop"]) >= 30:
            break
    if len([q for q in questions if q["difficulty"] == "2-hop"]) >= 30:
        break

print(f"  2-hop total: {len([q for q in questions if q['difficulty'] == '2-hop'])}")


# ── 3-hop questions ──────────────────────────────────────────────────────────
print("\nGenerating 3-hop questions...")
for cypher, path_desc, hint in THREE_HOP_TEMPLATES:
    rows = run(cypher, qid=TURKEY_QID)
    for row in rows:
        key = path_key(row["a_id"], row["b_id"], row["c_id"], row["d_id"])
        if key in used_paths:
            continue
        used_paths.add(key)

        parts = [p.strip() for p in path_desc.split("→")]
        reasoning = f"{row['a']} -> {parts[1]} -> {row['b']} -> {parts[2]} -> {row['c']} -> {parts[3]} -> {row['d']}"
        path_data = {"reasoning_path": reasoning}
        q_text = generate_question_text(hint.format(a=row["a"]), path_data)

        questions.append({
            "question_id":    make_qid(len(questions) + 1),
            "question_text":  q_text,
            "reasoning_path": [row["a"], parts[1], row["b"], parts[2],
                               row["c"], parts[3], row["d"]],
            "entity_ids":     {"A": row["a_id"], "B": row["b_id"],
                               "C": row["c_id"], "D": row["d_id"]},
            "gold_answer":    row["d"],
            "difficulty":     "3-hop",
            "domain":         "cinema",
        })
        print(f"  [{len(questions):02d}] {q_text[:80]}")

        if len([q for q in questions if q["difficulty"] == "3-hop"]) >= 15:
            break
    if len([q for q in questions if q["difficulty"] == "3-hop"]) >= 15:
        break

print(f"  3-hop total: {len([q for q in questions if q['difficulty'] == '3-hop'])}")


# ── Comparison questions ─────────────────────────────────────────────────────
print("\nGenerating comparison questions...")
rows = run(COMPARISON_QUERY, qid=TURKEY_QID)
for row in rows:
    key = path_key(row["f1_id"], row["f2_id"])
    if key in used_paths:
        continue
    used_paths.add(key)

    prompt = f"""You are creating a comparison question for a Turkish cinema QA dataset.

Film 1: {row['film1']}, Director: {row['dir1']}, Director birth date entity: {row['birth1']}
Film 2: {row['film2']}, Director: {row['dir2']}, Director birth date entity: {row['birth2']}

Write ONE concise English comparison question asking which director was born earlier or later.
Return ONLY the question text, nothing else."""
    q_text = ask_llm(prompt)

    questions.append({
        "question_id":    make_qid(len(questions) + 1),
        "question_text":  q_text,
        "reasoning_path": [row["film1"], "director", row["dir1"], "birth date", row["birth1"],
                           "vs", row["film2"], "director", row["dir2"], "birth date", row["birth2"]],
        "entity_ids":     {"film1": row["f1_id"], "dir1": row["d1_id"],
                           "film2": row["f2_id"], "dir2": row["d2_id"]},
        "gold_answer":    f"Compare birth dates: {row['dir1']} ({row['birth1']}) vs {row['dir2']} ({row['birth2']})",
        "difficulty":     "comparison",
        "domain":         "cinema",
    })
    print(f"  [{len(questions):02d}] {q_text[:80]}")

    if len([q for q in questions if q["difficulty"] == "comparison"]) >= 5:
        break

print(f"  Comparison total: {len([q for q in questions if q['difficulty'] == 'comparison'])}")


# ── Save output ───────────────────────────────────────────────────────────────
output = {
    "metadata": {
        "domain":      "Turkish Cinema",
        "dataset":     "Wikidata5M",
        "total":       len(questions),
        "two_hop":     len([q for q in questions if q["difficulty"] == "2-hop"]),
        "three_hop":   len([q for q in questions if q["difficulty"] == "3-hop"]),
        "comparison":  len([q for q in questions if q["difficulty"] == "comparison"]),
    },
    "questions": questions,
}

with open("questions.json", "w", encoding="utf-8") as f:
    json.dump(output, f, ensure_ascii=False, indent=2)

driver.close()
print(f"\nDone -> questions.json ({len(questions)} questions)")
print(f"  2-hop: {output['metadata']['two_hop']}")
print(f"  3-hop: {output['metadata']['three_hop']}")
print(f"  comparison: {output['metadata']['comparison']}")