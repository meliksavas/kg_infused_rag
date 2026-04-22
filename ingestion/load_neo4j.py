"""
Alternative loader: streams Wikidata5M into a running Neo4j instance
via the Python driver using batched UNWIND queries.

Use this if neo4j-admin bulk import is not an option.

Config:
  Set NEO4J_URI / NEO4J_USER / NEO4J_PASSWORD as env vars, or edit below.

Run:
    pip install neo4j
    python load_neo4j.py
"""

import os
from pathlib import Path
from dotenv import load_dotenv
from neo4j import GraphDatabase

load_dotenv()

# ── Config ───────────────────────────────────────────────────────────────────
NEO4J_URI      = os.getenv("NEO4J_URI",      "bolt://localhost:7687")
NEO4J_USER     = os.getenv("NEO4J_USER",     "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "password")

DATA_DIR = Path("wikidata5m_raw_data")
ENTITY_ALIAS_FILE   = DATA_DIR / "wikidata5m_alias" / "wikidata5m_entity.txt"
RELATION_ALIAS_FILE = DATA_DIR / "wikidata5m_alias" / "wikidata5m_relation.txt"
TRIPLET_FILE        = DATA_DIR / "wikidata5m_all_triplet.txt"

ENTITY_BATCH_SIZE = 5_000
TRIPLE_BATCH_SIZE = 2_000


def load_relation_aliases() -> dict[str, str]:
    rel_name: dict[str, str] = {}
    with open(RELATION_ALIAS_FILE, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            pid  = parts[0].strip()
            name = parts[1].strip() if len(parts) > 1 else pid
            rel_name[pid] = name
    return rel_name


def create_indexes(session) -> None:
    print("Creating indexes...")
    session.run("CREATE CONSTRAINT entity_qid IF NOT EXISTS FOR (e:Entity) REQUIRE e.qid IS UNIQUE")
    print("  Index on Entity.qid ready.")


def load_entities(session) -> None:
    print("Loading entities...")
    batch: list[dict] = []
    total = 0

    def flush(b):
        session.run(
            """
            UNWIND $rows AS row
            MERGE (e:Entity {qid: row.qid})
            SET e.name = row.name
            """,
            rows=b,
        )

    with open(ENTITY_ALIAS_FILE, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            qid  = parts[0].strip()
            name = parts[1].strip() if len(parts) > 1 else qid
            batch.append({"qid": qid, "name": name})
            if len(batch) >= ENTITY_BATCH_SIZE:
                flush(batch)
                total += len(batch)
                batch = []
                if total % 500_000 == 0:
                    print(f"  {total:,} entities loaded...")
    if batch:
        flush(batch)
        total += len(batch)
    print(f"  {total:,} entities total.")


def load_triples(driver, rel_name: dict[str, str]) -> None:
    print("Loading triples (relationships)...")
    # Group triples by PID so we can use a fixed :TYPE per batch
    from collections import defaultdict
    pid_batches: dict[str, list[dict]] = defaultdict(list)
    total = 0
    flushed = 0

    def flush_pid(pid: str, rows: list[dict]) -> None:
        nonlocal flushed
        cypher = f"""
            UNWIND $rows AS row
            MATCH (h:Entity {{qid: row.head}})
            MATCH (t:Entity {{qid: row.tail}})
            MERGE (h)-[r:{pid} {{pid: $pid}}]->(t)
            SET r.rel_name = $rel_name
        """
        with driver.session() as s:
            s.run(cypher, rows=rows, pid=pid, rel_name=rel_name.get(pid, pid))
        flushed += len(rows)
        if flushed % 1_000_000 == 0:
            print(f"  {flushed:,} triples loaded...")

    with open(TRIPLET_FILE, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) != 3:
                continue
            head, pid, tail = parts[0].strip(), parts[1].strip(), parts[2].strip()
            pid_batches[pid].append({"head": head, "tail": tail})
            total += 1
            if len(pid_batches[pid]) >= TRIPLE_BATCH_SIZE:
                flush_pid(pid, pid_batches[pid])
                pid_batches[pid] = []

    for pid, rows in pid_batches.items():
        if rows:
            flush_pid(pid, rows)

    print(f"  {total:,} triples total.")


def main() -> None:
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    driver.verify_connectivity()
    print(f"Connected to Neo4j at {NEO4J_URI}")

    rel_name = load_relation_aliases()
    print(f"Loaded {len(rel_name):,} relation aliases.")

    with driver.session() as session:
        create_indexes(session)
        load_entities(session)

    load_triples(driver, rel_name)

    driver.close()
    print("\nDone! Knowledge graph loaded into Neo4j.")


if __name__ == "__main__":
    main()