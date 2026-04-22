"""
Phase 1 Analysis — Türkiye Entity Detection & Domain Analysis
Queries Neo4j (wikidata5m database) and writes a markdown report.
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

RELATION_PIDS = {
    "country":                "P17",
    "place of birth":         "P19",
    "headquarters location":  "P159",
    "member of sports team":  "P54",
    "director":               "P57",
    "educated at":            "P69",
}

DOMAIN_RELATIONS = {
    "Sports":   ["P54", "P641", "P118"],
    "Cinema":   ["P57", "P161", "P58"],
    "Business": ["P159", "P452", "P749"],
    "Academia": ["P69", "P108", "P184"],
    "Politics": ["P39", "P102", "P1308"],
    "Music":    ["P175", "P264", "P136"],
}

MAJOR_CITIES = {
    "İstanbul": "Q406",
    "Ankara":   "Q3640",
    "İzmir":    "Q35997",
    "Bursa":    "Q81033",
    "Antalya":  "Q12875",
    "Adana":    "Q131101",
    "Konya":    "Q103166",
    "Gaziantep":"Q170481",
    "Trabzon":  "Q160845",
    "Samsun":   "Q130278",
}


def run(query, **params):
    with driver.session(database=DB) as s:
        return list(s.run(query, **params))


# ── 1. Türkiye entity ────────────────────────────────────────────────────────
print("1. Türkiye entity...")
turkey = run("MATCH (e:Entity {entityId: $q}) RETURN e.name AS name", q=TURKEY_QID)
turkey_name = turkey[0]["name"] if turkey else "NOT FOUND"

direct_out = run("""
    MATCH (t:Entity {entityId: $q})-[r]->(n)
    RETURN r.rel_name AS rel, r.relationId AS pid, count(*) AS cnt
    ORDER BY cnt DESC LIMIT 20
""", q=TURKEY_QID)

direct_in = run("""
    MATCH (n)-[r]->(t:Entity {entityId: $q})
    RETURN r.rel_name AS rel, r.relationId AS pid, count(*) AS cnt
    ORDER BY cnt DESC LIMIT 20
""", q=TURKEY_QID)

total_out = sum(r["cnt"] for r in direct_out)
total_in  = sum(r["cnt"] for r in direct_in)
print(f"   {TURKEY_QID} = {turkey_name} | out={total_out} in={total_in}")


# ── 2. Cities ────────────────────────────────────────────────────────────────
print("2. Cities...")
city_stats = []
for city, qid in MAJOR_CITIES.items():
    res = run("""
        MATCH (c:Entity {entityId: $q})
        OPTIONAL MATCH (c)-[ro]->()
        OPTIONAL MATCH ()-[ri]->(c)
        RETURN c.name AS name,
               count(DISTINCT ro) AS out_deg,
               count(DISTINCT ri) AS in_deg
    """, q=qid)
    if res and res[0]["name"]:
        r = res[0]
        city_stats.append({
            "city": city, "qid": qid, "name": r["name"],
            "out": r["out_deg"] or 0, "in": r["in_deg"] or 0,
            "total": (r["out_deg"] or 0) + (r["in_deg"] or 0),
        })
        print(f"   {city}: out={r['out_deg']} in={r['in_deg']}")
city_stats.sort(key=lambda x: -x["total"])

# Top entities by country=Turkey
top_turkish = run("""
    MATCH (a)-[r {relationId: 'P17'}]->(t:Entity {entityId: $q})
    WITH a
    MATCH (a)-[ro]->()
    RETURN a.entityId AS qid, a.name AS name, count(ro) AS out_deg
    ORDER BY out_deg DESC LIMIT 30
""", q=TURKEY_QID)


# ── 3. Relation types ────────────────────────────────────────────────────────
print("3. Relation types...")
rel_stats = {}
for label, pid in RELATION_PIDS.items():
    r1 = run("MATCH ()-[r {relationId:$p}]->(t:Entity {entityId:$q}) RETURN count(*) AS c", p=pid, q=TURKEY_QID)
    r2 = run("MATCH (t:Entity {entityId:$q})-[r {relationId:$p}]->() RETURN count(*) AS c", p=pid, q=TURKEY_QID)
    r3 = run("MATCH ()-[r {relationId:$p}]->() RETURN count(*) AS c", p=pid)
    rel_stats[label] = {
        "pid": pid,
        "to_turkey":   r1[0]["c"] if r1 else 0,
        "from_turkey": r2[0]["c"] if r2 else 0,
        "global":      r3[0]["c"] if r3 else 0,
    }
    print(f"   {label}: to_turkey={rel_stats[label]['to_turkey']} global={rel_stats[label]['global']:,}")


# ── 4. Domain signals ────────────────────────────────────────────────────────
print("4. Domains...")
domain_counts = {}
for domain, pids in DOMAIN_RELATIONS.items():
    total = 0
    for pid in pids:
        res = run("""
            MATCH (a)-[cr {relationId:'P17'}]->(t:Entity {entityId:$q})
            MATCH (a)-[dr {relationId:$p}]->()
            RETURN count(*) AS c
        """, q=TURKEY_QID, p=pid)
        total += res[0]["c"] if res else 0
    domain_counts[domain] = total
    print(f"   {domain}: {total:,}")


# ── Write report ─────────────────────────────────────────────────────────────
print("\nWriting report...")
now = datetime.now().strftime("%Y-%m-%d %H:%M")

with open("phase1_report.md", "w", encoding="utf-8") as f:
    def w(s=""): f.write(s + "\n")

    w("# Phase 1 Report — Türkiye Entity & Domain Analysis")
    w(f"**Generated:** {now} | **Dataset:** Wikidata5M")
    w()
    w("---")
    w("## 1. Türkiye Main Entity Detection")
    w()
    w(f"| | |")
    w(f"|---|---|")
    w(f"| Entity ID | `{TURKEY_QID}` |")
    w(f"| Name in dataset | `{turkey_name}` |")
    w(f"| Outbound connections | {total_out:,} |")
    w(f"| Inbound connections | {total_in:,} |")
    w(f"| **Total direct connections** | **{total_out + total_in:,}** |")
    w()
    w("### Outbound Relations from Türkiye (top 15)")
    w("| Relation | P-ID | Count |")
    w("|----------|------|-------|")
    for r in direct_out[:15]:
        w(f"| {r['rel']} | `{r['pid']}` | {r['cnt']:,} |")
    w()
    w("### Inbound Relations to Türkiye (top 15)")
    w("| Relation | P-ID | Count |")
    w("|----------|------|-------|")
    for r in direct_in[:15]:
        w(f"| {r['rel']} | `{r['pid']}` | {r['cnt']:,} |")
    w()

    w("---")
    w("## 2. Turkish Cities Analysis")
    w()
    w("### Major Cities — Connection Counts")
    w("| City | Q-ID | Name in Dataset | Outbound | Inbound | Total |")
    w("|------|------|-----------------|----------|---------|-------|")
    for c in city_stats:
        w(f"| {c['city']} | `{c['qid']}` | {c['name']} | {c['out']:,} | {c['in']:,} | {c['total']:,} |")
    w()
    w("### Top 20 Turkish Entities by Outbound Degree (country = Turkey)")
    w("| Entity ID | Name | Outbound Connections |")
    w("|-----------|------|----------------------|")
    for r in top_turkish[:20]:
        w(f"| `{r['qid']}` | {r['name']} | {r['out_deg']:,} |")
    w()

    w("---")
    w("## 3. Required Relation Types Analysis")
    w()
    w("| Relation | P-ID | Entities → Turkey | Entities ← Turkey | Global Usage |")
    w("|----------|------|-------------------|-------------------|--------------|")
    for label, s in rel_stats.items():
        w(f"| {label} | `{s['pid']}` | {s['to_turkey']:,} | {s['from_turkey']:,} | {s['global']:,} |")
    w()

    w("---")
    w("## 4. Domain Analysis")
    w()
    w("### Domain Data Density (Turkish entities × domain relations)")
    w("| Domain | Count |")
    w("|--------|-------|")
    for domain, cnt in sorted(domain_counts.items(), key=lambda x: -x[1]):
        w(f"| {domain} | {cnt:,} |")
    w()
    max_val = max(domain_counts.values()) or 1
    w("### Domain Density Chart")
    w("```")
    for domain, cnt in sorted(domain_counts.items(), key=lambda x: -x[1]):
        bar = "█" * int(cnt / max_val * 40)
        w(f"{domain:10s} | {bar:<40s} | {cnt:,}")
    w("```")
    w()

    w("---")
    w("## 5. Research Questions — Answers")
    w()
    w(f"**Q1. How many entities are directly connected to Türkiye?**")
    w(f"> **{total_out + total_in:,}** ({total_out:,} outbound + {total_in:,} inbound)")
    w()
    top_city = city_stats[0] if city_stats else {}
    w(f"**Q2. Which Turkish cities have the most entities?**")
    ranking = ", ".join(f"{c['city']} ({c['total']:,})" for c in city_stats[:5])
    w(f"> Top: **{top_city.get('city','?')}** with {top_city.get('total',0):,} connections. Full ranking: {ranking}")
    w()
    top_in_rel = direct_in[0] if direct_in else {}
    w(f"**Q3. Most frequently used relation type inbound to Türkiye?**")
    w(f"> **{top_in_rel.get('rel','?')}** (`{top_in_rel.get('pid','?')}`) with {top_in_rel.get('cnt',0):,} triples")
    w()
    top_domain = max(domain_counts.items(), key=lambda x: x[1])
    w(f"**Q4. Which domain has the most Türkiye data?**")
    w(f"> **{top_domain[0]}** with {top_domain[1]:,} triples involving Turkish entities")
    w()
    w("---")
    w("*Report generated by phase1_analysis.py — CSE 474 & 5074 KG-Infused RAG Project*")

driver.close()
print("Done -> phase1_report.md")