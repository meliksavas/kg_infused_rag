"""
Adds entity descriptions from wikidata5m_text.txt as a `description`
property to existing Entity nodes in Neo4j, using batched UNWIND updates.

Run:
    python add_descriptions.py
"""

import os
from pathlib import Path
from dotenv import load_dotenv
from neo4j import GraphDatabase

load_dotenv()

driver = GraphDatabase.driver(
    os.getenv("NEO4J_URI", "bolt://localhost:7687"),
    auth=(os.getenv("NEO4J_USER", "neo4j"), os.getenv("NEO4J_PASSWORD", "password")),
)
DB = "wikidata5m"
TEXT_FILE = Path("wikidata5m_raw_data/wikidata5m_text.txt")
BATCH_SIZE = 3_000


def run(query, **params):
    with driver.session(database=DB) as s:
        return list(s.run(query, **params))


def update_fulltext_index():
    print("Updating fulltext index to include descriptions...")
    try:
        run("DROP INDEX entity_search IF EXISTS")
    except Exception:
        pass
    run("""
        CREATE FULLTEXT INDEX entity_search IF NOT EXISTS
        FOR (e:Entity) ON EACH [e.name, e.aliases, e.description]
    """)
    print("  Fulltext index ready.")


def add_descriptions():
    print("Loading and uploading descriptions...")
    batch = []
    total = 0
    skipped = 0

    def flush(b):
        with driver.session(database=DB) as s:
            s.run("""
                UNWIND $rows AS row
                MATCH (e:Entity {entityId: row.qid})
                SET e.description = row.desc
            """, rows=b)

    with open(TEXT_FILE, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t", 1)
            if len(parts) < 2:
                skipped += 1
                continue
            qid  = parts[0].strip()
            desc = parts[1].strip()
            if not desc:
                skipped += 1
                continue

            batch.append({"qid": qid, "desc": desc})

            if len(batch) >= BATCH_SIZE:
                flush(batch)
                total += len(batch)
                batch = []
                if total % 300_000 == 0:
                    print(f"  {total:,} entities updated...")

    if batch:
        flush(batch)
        total += len(batch)

    print(f"  Done: {total:,} entities updated, {skipped:,} skipped.")


def verify():
    print("Verifying...")
    res = run("MATCH (e:Entity) WHERE e.description IS NOT NULL RETURN count(e) AS cnt")
    print(f"  Entities with descriptions: {res[0]['cnt']:,}")

    res2 = run("""
        MATCH (e:Entity {entityId: 'Q43'})
        RETURN e.name AS name, e.description AS desc
    """)
    if res2:
        print(f"  Turkey description: {res2[0]['desc'][:120]}...")


add_descriptions()
update_fulltext_index()
verify()
driver.close()
print("Done.")