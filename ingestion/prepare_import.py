"""
Converts Wikidata5M raw files into CSVs for neo4j-admin bulk import.

Output (in ./neo4j_import/):
  entities_header.csv   -- node header
  entities.csv          -- one row per entity
  rels_header.csv       -- relationship header
  rels.csv              -- one row per triple

Run:
    python prepare_import.py
"""

import csv
import re
from pathlib import Path

DATA_DIR = Path("wikidata5m_raw_data")
OUT_DIR  = Path("neo4j_import")
OUT_DIR.mkdir(exist_ok=True)

ENTITY_ALIAS_FILE   = DATA_DIR / "wikidata5m_alias" / "wikidata5m_entity.txt"
RELATION_ALIAS_FILE = DATA_DIR / "wikidata5m_alias" / "wikidata5m_relation.txt"
TRIPLET_FILE        = DATA_DIR / "wikidata5m_all_triplet.txt"


def to_rel_type(name: str) -> str:
    """Convert relation name to UPPER_SNAKE_CASE for Neo4j relationship type."""
    sanitized = re.sub(r"[^a-zA-Z0-9]+", "_", name).strip("_")
    return sanitized.upper() or "RELATION"


# ── 1. Load relation aliases  (P-ID → first alias) ──────────────────────────
print("Loading relation aliases...")
rel_name: dict[str, str] = {}
rel_type: dict[str, str] = {}
with open(RELATION_ALIAS_FILE, encoding="utf-8") as f:
    for line in f:
        parts = line.rstrip("\n").split("\t")
        pid   = parts[0].strip()
        name  = parts[1].strip() if len(parts) > 1 else pid
        rel_name[pid] = name
        rel_type[pid] = to_rel_type(name)
print(f"  {len(rel_name):,} relations loaded.")


# ── 2. Write entity nodes CSV ────────────────────────────────────────────────
# entityId:ID  |  entityId:STRING  |  name:STRING  |  :LABEL
print("Writing entity nodes...")
nodes_path   = OUT_DIR / "entities.csv"
nodes_header = OUT_DIR / "entities_header.csv"

with open(nodes_header, "w", encoding="utf-8", newline="") as hf:
    hf.write("entityId:ID,name:STRING,:LABEL\n")

written = 0
with (
    open(ENTITY_ALIAS_FILE, encoding="utf-8") as src,
    open(nodes_path, "w", encoding="utf-8", newline="") as dst,
):
    writer = csv.writer(dst, quoting=csv.QUOTE_MINIMAL)
    for line in src:
        parts = line.rstrip("\n").split("\t")
        qid   = parts[0].strip()
        name  = parts[1].strip() if len(parts) > 1 else qid
        writer.writerow([qid, name, "Entity"])
        written += 1
        if written % 500_000 == 0:
            print(f"  {written:,} entities written...")

print(f"  {written:,} entities total.")


# ── 3. Write relationship CSV ────────────────────────────────────────────────
# :START_ID | :END_ID | :TYPE (UPPER_SNAKE_CASE) | relationId:STRING | rel_name:STRING
print("Writing relationships...")
rels_path   = OUT_DIR / "rels.csv"
rels_header = OUT_DIR / "rels_header.csv"

with open(rels_header, "w", encoding="utf-8", newline="") as hf:
    hf.write(":START_ID,:END_ID,:TYPE,relationId:STRING,rel_name:STRING\n")

written = 0
with (
    open(TRIPLET_FILE, encoding="utf-8") as src,
    open(rels_path, "w", encoding="utf-8", newline="") as dst,
):
    writer = csv.writer(dst, quoting=csv.QUOTE_MINIMAL)
    for line in src:
        parts = line.rstrip("\n").split("\t")
        if len(parts) != 3:
            continue
        head, pid, tail = parts[0].strip(), parts[1].strip(), parts[2].strip()
        rtype = rel_type.get(pid, to_rel_type(pid))
        name  = rel_name.get(pid, pid)
        writer.writerow([head, tail, rtype, pid, name])
        written += 1
        if written % 2_000_000 == 0:
            print(f"  {written:,} triples written...")

print(f"  {written:,} triples total.")
print()
print("=" * 70)
print("CSV files written to ./neo4j_import/")
print("Next: run the neo4j-admin import command (see README.md).")
print("=" * 70)