# KG-Infused RAG for Turkish Cinema Multi-Hop QA

Knowledge Graph-Infused Retrieval-Augmented Generation system for multi-hop question answering over Turkish Cinema entities in Wikidata5M.

**CSE 474 / 5074** | Melik Savaş (20220808015) · Emre Cecanpunar (20220808020)

---

## Results

| Method | Accuracy | F1 | Exact Match |
|--------|----------|----|-------------|
| No-Retrieval | 6.0% | 1.9% | 0.0% |
| Vanilla RAG | 10.0% | 0.9% | 0.0% |
| Vanilla QE | 6.0% | 0.5% | 0.0% |
| **KG-Infused RAG** | **30.0%** | **28.8%** | **6.0%** |

KG-Infused RAG outperforms all baselines by **+20 percentage points** (McNemar's test, p < 0.05).

---

## Project Structure

```
kg_infused_rag/
  pipeline/       Core KG-RAG pipeline (Modules 1-3) + baselines
  ingestion/      Wikidata5M -> Neo4j loading scripts
  evaluation/     Evaluation, analysis, and visualisation scripts
  data/           Question dataset (50 multi-hop QA pairs)
  results/        Evaluation outputs (generated - gitignored)
  report/         LaTeX report + charts
```

---

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env
# edit .env with your Neo4j credentials
```

### Load the Knowledge Graph (first time only)

```bash
python ingestion/prepare_import.py
python ingestion/load_neo4j.py
python ingestion/add_aliases.py
python ingestion/add_descriptions.py
```

---

## Running the Pipeline

```bash
# Single question
python pipeline/pipeline.py --question "What is the birthplace of the director of gullu?"

# Evaluate all 50 questions
python pipeline/pipeline.py --eval data/questions.json --output results/eval_results.json

# Run all methods and compare
python evaluation/evaluate.py --run-all --questions data/questions.json
python evaluation/evaluate.py

# Generate charts
python evaluation/generate_charts.py

# Case study report
python evaluation/case_studies.py --no-rerun

# Entity-relation map
python evaluation/entity_relation_map.py --k 60
```

---

## Pipeline Architecture

**Module 1 — KG-Guided Spreading Activation**
Extracts entities, finds seed nodes in Neo4j, iteratively expands the KG frontier with LLM triple filtering, produces a KG Summary.

**Module 2 — KG-Based Query Expansion & Retrieval**
Rewrites the query using KG entity names, dual-query retrieval (original + expanded), merges passages by Wikidata QID.

**Module 3 — KG-Augmented Answer Generation**
Passage Note from retrieved passages, enriched with KG Summary, final answer extracted.

---

## Dataset

50 verified multi-hop QA questions over Turkish Cinema in Wikidata5M:
- **30 two-hop**: film -> director -> birthplace
- **15 three-hop**: film -> director -> birthplace -> administrative region
- **5 comparison**: yes/no or which-of-two over two parallel paths

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Knowledge Graph | Wikidata5M (4.8M entities, 21.3M triples) |
| Graph Database | Neo4j 5.x |
| LLM | Qwen2.5-7B-Instruct via Ollama |
| Retrieval | Neo4j fulltext (Lucene) |
