"""
Entity-Relation Map — Phase 1 / 2 Deliverable
Queries Neo4j for a sample of Turkish Cinema entities and their relations,
then renders a graph with matplotlib + networkx.

Outputs:
  report/charts/entity_relation_map.png   — visual graph
  report/entity_relation_map.md    — mermaid diagram (fallback / report inclusion)

Usage:
    python entity_relation_map.py              # default: cinema domain, 12 nodes
    python entity_relation_map.py --k 20       # more nodes
    python entity_relation_map.py --mermaid-only  # skip matplotlib
"""

import argparse
import os
import re
from dotenv import load_dotenv
from neo4j import GraphDatabase

load_dotenv()

DB = "wikidata5m"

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


def _run(query, **params):
    with _get_driver().session(database=DB) as s:
        return list(s.run(query, **params))


# ── Data fetch ────────────────────────────────────────────────────────────────

def fetch_cinema_subgraph(k: int = 12) -> list[dict]:
    """
    Pull k Turkish Cinema films, their directors, and director birthplaces.
    Returns list of {head, relation, tail} triples for plotting.
    """
    rows = _run("""
        MATCH (film:Entity)-[:COUNTRY_OF_ORIGIN]->(turkey:Entity {entityId: 'Q43'})
        MATCH (film)-[:DIRECTOR]->(director:Entity)
        OPTIONAL MATCH (director)-[:PLACE_OF_BIRTH]->(birth:Entity)
        RETURN
            film.name     AS film,
            'director'    AS r1,
            director.name AS director,
            'place of birth' AS r2,
            birth.name    AS birth
        LIMIT $k
    """, k=k)
    return [dict(r) for r in rows]


def build_edge_list(rows: list[dict]) -> list[tuple]:
    """Convert raw rows to (head, label, tail) edge tuples."""
    edges = []
    seen  = set()
    for r in rows:
        if r["film"] and r["director"]:
            key = (r["film"], r["r1"], r["director"])
            if key not in seen:
                seen.add(key)
                edges.append(key)
        if r["director"] and r.get("birth") and r.get("r2"):
            key = (r["director"], r["r2"], r["birth"])
            if key not in seen:
                seen.add(key)
                edges.append(key)
    return edges


# ── Matplotlib / networkx rendering ──────────────────────────────────────────

def draw_graph(edges: list[tuple], output: str = "report/charts/entity_relation_map.png"):
    try:
        import networkx as nx
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  [SKIP] matplotlib / networkx not installed — run: pip install networkx matplotlib")
        return False

    G = nx.DiGraph()
    for head, label, tail in edges:
        G.add_edge(head, tail, label=label)

    # Node types for colouring
    films   = {h for h, _, _ in edges}
    dirs    = {t for h, l, t in edges if "director" in l.lower()}
    births  = {t for h, l, t in edges if "birth" in l.lower()}

    def color(n):
        if n in films:   return "#4C9BE8"   # blue  — film
        if n in dirs:    return "#F5A623"   # amber — director
        if n in births:  return "#7ED321"   # green — place
        return "#D0D0D0"

    node_colors = [color(n) for n in G.nodes()]

    n = G.number_of_nodes()
    fig, ax = plt.subplots(figsize=(20, 14))
    pos = nx.spring_layout(G, k=3.5 if n < 40 else 5.0, seed=42, iterations=80)

    nx.draw_networkx_nodes(G, pos, node_color=node_colors,
                           node_size=900 if n < 40 else 500, ax=ax)
    nx.draw_networkx_labels(G, pos, font_size=6 if n > 30 else 7,
                            font_weight="bold", ax=ax)
    nx.draw_networkx_edges(G, pos, arrows=True, arrowsize=12,
                           edge_color="#888888", width=1.2, ax=ax,
                           connectionstyle="arc3,rad=0.05")
    edge_labels = {(h, t): l for h, l, t in edges}
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels,
                                 font_size=5, ax=ax)

    # Legend
    from matplotlib.patches import Patch
    legend = [
        Patch(facecolor="#4C9BE8", label="Film"),
        Patch(facecolor="#F5A623", label="Director"),
        Patch(facecolor="#7ED321", label="Place of Birth"),
    ]
    ax.legend(handles=legend, loc="upper left", fontsize=9)
    ax.set_title("Turkish Cinema — Entity-Relation Map (Wikidata5M)", fontsize=13)
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(output, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Graph saved -> {output}")
    return True


# ── Mermaid fallback ──────────────────────────────────────────────────────────

def _mermaid_id(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]", "_", name)[:30]


def write_mermaid(edges: list[tuple], output: str = "report/entity_relation_map.md"):
    lines = ["# Entity-Relation Map — Turkish Cinema (Wikidata5M)", "",
             "```mermaid", "graph LR"]

    node_types: dict[str, str] = {}
    for head, label, tail in edges:
        if "director" in label.lower():
            node_types[head] = "film"
            node_types[tail] = "director"
        elif "birth" in label.lower():
            node_types[tail] = "place"

    # Node styling
    lines.append("    %% Films (blue), Directors (amber), Places (green)")
    for node, ntype in node_types.items():
        nid = _mermaid_id(node)
        if ntype == "film":
            lines.append(f'    {nid}["{node}"]:::film')
        elif ntype == "director":
            lines.append(f'    {nid}(("{node}")):::director')
        else:
            lines.append(f'    {nid}{{"{node}"}}:::place')

    lines.append("")
    for head, label, tail in edges:
        h = _mermaid_id(head)
        t = _mermaid_id(tail)
        lines.append(f'    {h} -->|"{label}"| {t}')

    lines += [
        "",
        "    classDef film     fill:#4C9BE8,color:#fff,stroke:#2a7abf",
        "    classDef director fill:#F5A623,color:#fff,stroke:#c07d00",
        "    classDef place    fill:#7ED321,color:#fff,stroke:#5a9e10",
        "```",
        "",
        "**Legend:** Blue = Film, Amber = Director, Green = Place of Birth",
    ]

    with open(output, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"  Mermaid diagram saved -> {output}")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Entity-Relation Map")
    parser.add_argument("--k",           type=int, default=12,
                        help="Number of seed films to include")
    parser.add_argument("--mermaid-only", action="store_true",
                        help="Skip matplotlib, only write Mermaid .md")
    parser.add_argument("--png",         default="report/charts/entity_relation_map.png")
    parser.add_argument("--md",          default="report/entity_relation_map.md")
    args = parser.parse_args()

    print(f"Fetching cinema subgraph (k={args.k})...")
    rows  = fetch_cinema_subgraph(args.k)
    edges = build_edge_list(rows)
    print(f"  {len(rows)} rows -> {len(edges)} edges")

    if not edges:
        print("No edges returned — is Neo4j running and wikidata5m database populated?")
    else:
        if not args.mermaid_only:
            draw_graph(edges, args.png)
        write_mermaid(edges, args.md)