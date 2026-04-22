"""
Phase 2 Analysis -- Domain Selection & Subset Creation
Uses domain-specific seed queries to properly differentiate domains.
"""

import os
from datetime import datetime
from dotenv import load_dotenv
from neo4j import GraphDatabase

load_dotenv()

driver = GraphDatabase.driver(
    os.getenv("NEO4J_URI", "bolt://localhost:7687"),
    auth=(os.getenv("NEO4J_USER", "neo4j"), os.getenv("NEO4J_PASSWORD", "password")),
)
DB = "wikidata5m"
TURKEY_QID = "Q43"


def run(query, **p):
    with driver.session(database=DB) as s:
        return list(s.run(query, **p))


# Domain-specific seed queries (each finds genuinely domain entities)
DOMAIN_SEED_QUERIES = {
    "Turkish Football": """
        MATCH (club)-[r1 {relationId:'P641'}]->(sport)
        MATCH (club)-[r2 {relationId:'P17'}]->(t:Entity {entityId:$qid})
        RETURN DISTINCT club.entityId AS qid, club.name AS name
        LIMIT 200
    """,
    "Turkish Cinema": """
        MATCH (film)-[r1 {relationId:'P495'}]->(t:Entity {entityId:$qid})
        MATCH (film)-[r2 {relationId:'P57'}]->()
        RETURN DISTINCT film.entityId AS qid, film.name AS name
        LIMIT 200
    """,
    "Turkish Companies": """
        MATCH (co)-[r1 {relationId:'P159'}]->(t:Entity {entityId:$qid})
        RETURN DISTINCT co.entityId AS qid, co.name AS name
        LIMIT 200
    """,
    "Turkish Music": """
        MATCH (artist)-[r1 {relationId:'P27'}]->(t:Entity {entityId:$qid})
        MATCH (artist)-[r2 {relationId:'P264'}]->()
        RETURN DISTINCT artist.entityId AS qid, artist.name AS name
        LIMIT 200
    """,
    "Turkish Academia": """
        MATCH (uni)-[r1 {relationId:'P17'}]->(t:Entity {entityId:$qid})
        MATCH (uni)-[r2 {relationId:'P856'}]->()
        RETURN DISTINCT uni.entityId AS qid, uni.name AS name
        LIMIT 200
    """,
}

DOMAIN_DESC = {
    "Turkish Football":  "Football clubs, players, coaches, stadiums",
    "Turkish Cinema":    "Films, directors, actors, awards",
    "Turkish Companies": "Holdings, airlines, banks, subsidiaries",
    "Turkish Music":     "Singers, groups, albums, record labels",
    "Turkish Academia":  "Universities, academics, research institutions",
}


def check_domain(name):
    print(f"\n  [{name}]")
    seeds = run(DOMAIN_SEED_QUERIES[name], qid=TURKEY_QID)
    seed_count = len(seeds)
    print(f"    Seeds: {seed_count}")

    if seed_count == 0:
        return {"name": name, "seed_count": 0, "avg_hop1": 0,
                "hop2_paths": 0, "rel_diversity": 0, "score": 0, "seeds": []}

    sample = [s["qid"] for s in seeds[:10]]

    # 1-hop stats
    hop1_totals, rel_set = [], set()
    for qid in sample:
        res = run("""
            MATCH (e:Entity {entityId:$q})-[r]->()
            RETURN count(r) AS cnt, collect(DISTINCT r.relationId) AS rels
        """, q=qid)
        if res:
            hop1_totals.append(res[0]["cnt"] or 0)
            rel_set.update(res[0]["rels"] or [])

    avg_hop1     = round(sum(hop1_totals) / len(hop1_totals), 1) if hop1_totals else 0
    rel_diversity = len(rel_set)
    print(f"    Avg 1-hop: {avg_hop1} | Rel types: {rel_diversity}")

    # 2-hop paths (sample 5 seeds)
    hop2_total = 0
    for qid in sample[:5]:
        res = run("""
            MATCH (a:Entity {entityId:$q})-[r1]->(b)-[r2]->(c)
            WHERE a <> c
            RETURN count(*) AS cnt
        """, q=qid)
        hop2_total += res[0]["cnt"] if res else 0
    hop2_paths = int(hop2_total / max(len(sample[:5]), 1) * seed_count)
    print(f"    2-hop paths (est.): {hop2_paths:,}")

    score = 0
    if seed_count    >= 10: score += 25
    if avg_hop1      >= 5:  score += 25
    if hop2_paths    >= 30: score += 25
    if rel_diversity >= 5:  score += 25
    print(f"    Score: {score}/100")

    return {
        "name": name, "seed_count": seed_count, "avg_hop1": avg_hop1,
        "hop2_paths": hop2_paths, "rel_diversity": rel_diversity,
        "score": score, "seeds": seeds,
    }


print("=" * 60)
print("Phase 2: Domain Verification")
print("=" * 60)

results = [check_domain(n) for n in DOMAIN_SEED_QUERIES]
results.sort(key=lambda x: (-x["score"], -x["seed_count"]))
best = results[0]
print(f"\nBest domain: {best['name']} (score={best['score']}/100, seeds={best['seed_count']})")


# ── Deep-dive on winner ───────────────────────────────────────────────────────
print(f"\nDeep analysis: {best['name']}...")
seed_qids = [s["qid"] for s in best["seeds"][:30]]

# Relation frequency across seeds
rel_freq = {}
for qid in seed_qids:
    res = run("""
        MATCH (e:Entity {entityId:$q})-[r]->(n)
        RETURN r.relationId AS pid, r.rel_name AS rel, count(*) AS cnt
    """, q=qid)
    for row in res:
        pid = row["pid"]
        if pid not in rel_freq:
            rel_freq[pid] = {"rel": row["rel"], "cnt": 0}
        rel_freq[pid]["cnt"] += row["cnt"]
top_rels = sorted(rel_freq.items(), key=lambda x: -x[1]["cnt"])[:15]

# Turkey-link relation per domain
TURKEY_LINK = {
    "Turkish Football":  "P17",
    "Turkish Cinema":    "P495",
    "Turkish Companies": "P159",
    "Turkish Music":     "P27",
    "Turkish Academia":  "P17",
}
turkey_link = TURKEY_LINK.get(best["name"], "P17")

# 2-hop samples
hop2 = run("""
    MATCH (a)-[r1 {relationId:$link}]->(t:Entity {entityId:$qid})
    MATCH (a)-[r2]->(b)-[r3]->(c)
    WHERE b.entityId <> $qid AND c.entityId <> $qid AND a <> c
      AND a.entityId IN $seeds
    RETURN a.name AS a, r2.rel_name AS r2, b.name AS b,
           r3.rel_name AS r3, c.name AS c
    LIMIT 30
""", qid=TURKEY_QID, seeds=seed_qids, link=turkey_link)

# 3-hop samples
hop3 = run("""
    MATCH (a)-[r1 {relationId:$link}]->(t:Entity {entityId:$qid})
    MATCH (a)-[r2]->(b)-[r3]->(c)-[r4]->(d)
    WHERE b.entityId <> $qid AND c.entityId <> $qid
      AND d.entityId <> $qid AND a <> d
      AND a.entityId IN $seeds
    RETURN a.name AS a, r2.rel_name AS r2, b.name AS b,
           r3.rel_name AS r3, c.name AS c,
           r4.rel_name AS r4, d.name AS d
    LIMIT 15
""", qid=TURKEY_QID, seeds=seed_qids, link=turkey_link)

print(f"  2-hop samples: {len(hop2)}, 3-hop samples: {len(hop3)}")


# ── Write report ──────────────────────────────────────────────────────────────
now = datetime.now().strftime("%Y-%m-%d %H:%M")
print("Writing report...")

with open("phase2_report.md", "w", encoding="utf-8") as f:
    def w(s=""): f.write(s + "\n")

    w("# Phase 2 Report -- Domain Selection & Subset Creation")
    w(f"**Generated:** {now} | **Dataset:** Wikidata5M")
    w()
    w("---")
    w("## 1. Domain Verification Results")
    w()
    w("| Domain | Seeds | Avg 1-hop | 2-hop Paths | Rel. Types | Score |")
    w("|--------|-------|-----------|-------------|------------|-------|")
    for d in results:
        ok = lambda v, t: "OK" if v >= t else "FAIL"
        w(f"| {d['name']} "
          f"| {d['seed_count']} ({ok(d['seed_count'],10)}) "
          f"| {d['avg_hop1']} ({ok(d['avg_hop1'],5)}) "
          f"| {d['hop2_paths']:,} ({ok(d['hop2_paths'],30)}) "
          f"| {d['rel_diversity']} ({ok(d['rel_diversity'],5)}) "
          f"| **{d['score']}/100** |")
    w()

    w("---")
    w(f"## 2. Selected Domain: {best['name']}")
    w()
    w(f"**Description:** {DOMAIN_DESC[best['name']]}")
    w()
    w(f"**Justification:** {best['name']} scored {best['score']}/100 and ranked 1st. "
      f"It has {best['seed_count']} seed entities, avg {best['avg_hop1']} 1-hop neighbors, "
      f"~{best['hop2_paths']:,} 2-hop paths, and {best['rel_diversity']} relation types -- "
      f"all criteria met.")
    w()

    w("### Main Entities in Domain (top 30)")
    w("| # | Entity ID | Name |")
    w("|---|-----------|------|")
    for i, s in enumerate(best["seeds"][:30], 1):
        w(f"| {i} | `{s['qid']}` | {s['name']} |")
    w()

    w("### Top Relation Types")
    w("| P-ID | Relation Name | Count in Domain |")
    w("|------|---------------|-----------------|")
    for pid, info in top_rels:
        w(f"| `{pid}` | {info['rel']} | {info['cnt']:,} |")
    w()

    w("---")
    w("## 3. Multi-Hop Path Samples")
    w()
    w("### 2-Hop Paths")
    w("| Entity A | Relation 1 | Entity B | Relation 2 | Entity C |")
    w("|----------|------------|----------|------------|----------|")
    for r in hop2[:20]:
        w(f"| {r['a']} | {r['r2']} | {r['b']} | {r['r3']} | {r['c']} |")
    w()

    if hop3:
        w("### 3-Hop Paths")
        w("| A | R1 | B | R2 | C | R3 | D |")
        w("|---|----|---|----|---|----|---|")
        for r in hop3[:10]:
            w(f"| {r['a']} | {r['r2']} | {r['b']} | {r['r3']} | {r['c']} | {r['r4']} | {r['d']} |")
        w()

    w("---")
    w("## 4. Domain Comparison Chart")
    w("```")
    max_s = max(d["seed_count"] for d in results) or 1
    for d in results:
        bar = "#" * int(d["seed_count"] / max_s * 30)
        w(f"{d['name']:22s} | {bar:<30s} | seeds={d['seed_count']} score={d['score']}")
    w("```")
    w()
    w("---")
    w("*Report generated by phase2_analysis.py -- CSE 474 & 5074 KG-Infused RAG Project*")

driver.close()
print("Done -> phase2_report.md")