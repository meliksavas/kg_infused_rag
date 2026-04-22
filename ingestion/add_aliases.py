"""
Adds all aliases from wikidata5m_entity.txt as an `aliases` array property
to existing Entity nodes in Neo4j, using batched UNWIND updates.

Also creates a fulltext index covering both name and aliases.

Run:
    python add_aliases.py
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
ALIAS_FILE = Path("wikidata5m_raw_data/wikidata5m_alias/wikidata5m_entity.txt")
BATCH_SIZE = 3_000


def run(query, **params):
    with driver.session(database=DB) as s:
        return list(s.run(query, **params))


def create_indexes():
    print("Creating indexes...")
    run("CREATE INDEX entity_id_index IF NOT EXISTS FOR (e:Entity) ON (e.entityId)")
    run("CREATE INDEX entity_name_index IF NOT EXISTS FOR (e:Entity) ON (e.name)")
    # Drop old fulltext index if exists, then recreate with aliases
    try:
        run("DROP INDEX entity_search IF EXISTS")
    except Exception:
        pass
    run("""
        CREATE FULLTEXT INDEX entity_search IF NOT EXISTS
        FOR (e:Entity) ON EACH [e.name, e.aliases]
    """)
    print("  Indexes ready.")


def add_aliases():
    print("Loading and uploading aliases...")
    batch = []
    total = 0
    skipped = 0

    def flush(b):
        with driver.session(database=DB) as s:
            s.run("""
                UNWIND $rows AS row
                MATCH (e:Entity {entityId: row.qid})
                SET e.aliases = row.aliases
            """, rows=b)

    with open(ALIAS_FILE, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            qid = parts[0].strip()
            # All tab-separated values after QID are aliases; lowercase for matching
            aliases = [a.strip() for a in parts[1:] if a.strip()]
            if not aliases:
                skipped += 1
                continue

            batch.append({"qid": qid, "aliases": aliases})

            if len(batch) >= BATCH_SIZE:
                flush(batch)
                total += len(batch)
                batch = []
                if total % 300_000 == 0:
                    print(f"  {total:,} entities updated...")

    if batch:
        flush(batch)
        total += len(batch)

    print(f"  Done: {total:,} entities updated, {skipped:,} skipped (no aliases).")


def verify():
    print("Verifying...")
    res = run("""
        MATCH (e:Entity)
        WHERE e.aliases IS NOT NULL
        RETURN count(e) AS cnt
    """)
    print(f"  Entities with aliases: {res[0]['cnt']:,}")

    # Sample: show aliases for Turkey
    res2 = run("""
        MATCH (e:Entity {entityId: 'Q43'})
        RETURN e.name AS name, e.aliases[0..5] AS sample_aliases
    """)
    if res2:
        print(f"  Turkey aliases sample: {res2[0]['sample_aliases']}")


create_indexes()
add_aliases()
verify()
driver.close()
print("Done.")