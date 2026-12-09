# 🕸️ Criminal-Network-Analysis (LE-PaaS): Law Enforcement GraphRAG & Intelligence Engine

<div align="center">
  <img src="assets/banner.png" alt="Criminal Network Analysis Banner" width="100%" />
</div>

<br />

<div align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/FastAPI-005571?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/Neo4j_+_GDS-008CC1?style=for-the-badge&logo=neo4j&logoColor=white" alt="Neo4j" />
  <img src="https://img.shields.io/badge/LangChain_Neo4j-1C3C3C?style=for-the-badge" alt="LangChain Neo4j" />
  <img src="https://img.shields.io/badge/AI_Inference-Groq-f55036?style=for-the-badge" alt="Groq" />
  <img src="https://img.shields.io/badge/Pydantic-E92063?style=for-the-badge&logo=pydantic&logoColor=white" alt="Pydantic" />
</div>

<br />

> **Deterministic Law Enforcement GraphRAG (LE-PaaS):** Replacing speculative LLM database queries with **Algorithmic Entity Resolution (Union-Find + Token-Sort Fuzzy Matching)**, case-isolated **Neo4j Knowledge Graphs + Graph Data Science (GDS)**, and strict **record-level provenance (`_source_file`, `_source_row`)** across multi-dataset investigations.

---

## 📖 Table of Contents

1. [Core Capabilities](#-core-capabilities)
2. [System Architecture & Tech Stack](#-system-architecture--tech-stack)
3. [Project Structure](#-project-structure)
4. [Prerequisites & API Keys](#-prerequisites--api-keys)
5. [Step 1: Environment Configuration](#-step-1-environment-configuration)
6. [Step 2: Running the Backend & Test Suite](#-step-2-running-the-backend--test-suite)
7. [API Endpoints & Investigation Flow](#-api-endpoints--investigation-flow)
8. [Contributors](#-contributors)

---

## 🚀 Core Capabilities

### 1. Algorithmic Entity Resolution (`EntityResolutionEngine`)
When multiple JSON case files (person registries, call detail records, bank transactions, vehicles, case reports) are uploaded via `POST /upload`, `EntityResolutionEngine` deterministically deduplicates identities without LLM guessing:
* **Exact Phone Match Precedence:** Records sharing the same `phone` / `phone_number` are immediately merged into one Union-Find cluster.
* **Order-Independent Token-Sort Fuzzy Matching:** Strips honorific stop-words (`mr`, `mrs`, `dr`, `shri`, `constable`, etc.) and merges names whose `difflib.SequenceMatcher` token-sort ratio meets `similarity_threshold = 82.0`.
* **Foreign-Key Remapping & Provenance:** Maps all alias names and duplicate `person_id` values to a single canonical `primary_id`, retains `aliases` and maximum `risk_score`, stamps `_source_file` and `_source_row` onto every Neo4j node/relationship, and registers `:Dataset` nodes via `dataset_registry.py`.

### 2. Case-Isolated Neo4j Graph & GDS Analytics (`graph_context.py`)
* **Strict Case Isolation:** Every parameterized Cypher query scopes nodes and edges to `case_id` server-side—the LLM never writes or executes raw Cypher.
* **Neo4j Graph Data Science (GDS):** Projects an undirected case subgraph (`gds.graph.project`) and computes **Degree Centrality**, **Betweenness Centrality** (critical bridge/broker entities), and **Louvain Community Detection** (syndicate clusters), cached per graph structural hash (`_ANALYTICS_CACHE`).
* **AI Intelligence Reports (`analytics_ai.py`):** Translates raw GDS centrality and community metrics plus investigation chat history into a structured 4-section Markdown brief (*Investigation Context*, *Network Topography*, *Key Players & Syndicates*, *Tactical Script*).

### 3. Deterministic GraphRAG Investigation Pipeline (`investigation_ai.py`)
1. **Query Planner (`query_planner.py`):** Classifies queries into 21 investigation intents (`CASE_SUMMARY`, `ENTITY_NETWORK`, `SHORTEST_PATH`, `COMMUNICATION_ANALYSIS`, `TRANSACTION_ANALYSIS`, `NEXT_LEAD`, `TIMELINE_ANALYSIS`, etc.) and resolves pronouns/references (`"her"`, `"those calls"`, `"the vehicle"`) via server-side `ConversationMemory` + 6-layer `EntityResolver`.
2. **Evidence Engine (`evidence_engine.py`):** Deterministically retrieves matching Neo4j entities, relationships, shortest paths, financial transfers, call logs, and raw source rows.
3. **Zero-Hallucination LLM Synthesis:** Supplies verified evidence to Groq (`OpenAI`-compatible endpoint, defaulting to `groq/compound` with fallback options including `openai/gpt-oss-120b` and `qwen/qwen3.8-27b`) and returns a unified `InvestigationResult` payload.

---

## 🏗️ System Architecture & Tech Stack

<div align="center">
  <img src="assets/architecture.png" alt="Criminal Network Analysis Architecture" width="100%" />
</div>

<br />

* **API Framework:** Python, FastAPI, Uvicorn, Pydantic v2 (`InvestigationResult`)
* **Graph Database & Analytics:** Neo4j (`neo4j` Python driver, `langchain-neo4j`), Neo4j Graph Data Science (`gds.degree`, `gds.betweenness`, `gds.louvain`)
* **LLM Inference:** Groq API via `openai` SDK (`GROQ_API_KEY`, `GROQ_MODEL`)
* **Frontend Submodule (`frontend/`):** Referenced as a git submodule configured for `http://localhost:3000` (CORS enabled in `backend/main.py`)

---

## 📂 Project Structure

```text
Criminal-Network-Analysis/
├── assets/
│   ├── banner.png                         # Repository hero visual
│   └── architecture.png                   # End-to-end GraphRAG pipeline diagram
├── backend/
│   ├── main.py                            # FastAPI server, EntityResolutionEngine, ingestion & REST endpoints
│   ├── package.json                       # JS dependency metadata (@supabase/supabase-js)
│   ├── models/
│   │   └── investigation_result.py        # Canonical Pydantic output schema (nodes, edges, leads, provenance)
│   ├── services/
│   │   ├── analytics_ai.py                # Markdown Network Intelligence Report generator
│   │   ├── conversation_memory.py         # Per-(case_id, user_id) pronoun & reference state tracking
│   │   ├── dataset_registry.py            # :Dataset provenance node registration in Neo4j
│   │   ├── entity_resolver.py             # 6-layer query-time entity matching + 5m cache
│   │   ├── evidence_engine.py             # Deterministic Neo4j & source record evidence retriever
│   │   ├── graph_context.py               # Parameterized Cypher queries & Neo4j GDS centrality/Louvain
│   │   ├── investigation_ai.py            # Main 3-stage investigation orchestrator
│   │   └── query_planner.py               # 21-intent query classifier & plan builder
│   ├── sessions/
│   │   └── OPERATION-BLACK.json           # Sample persisted investigation session dataset
│   ├── test.py                            # Pipeline & service test scripts
│   ├── test_classify.py
│   ├── test_neo4j.py
│   └── test_pipeline.py
├── frontend/                              # Linked frontend git submodule (port 3000)
└── .gitignore
```

---

## 🔑 Prerequisites & API Keys

1. **Python 3.10+** and **Neo4j** (Neo4j Desktop, Docker, or Neo4j AuraDB) with the **Graph Data Science (GDS)** plugin enabled for centrality and Louvain community detection.
2. **Groq API Key:** Obtain an API key from [console.groq.com](https://console.groq.com/).

---

## ⚙️ Step 1: Environment Configuration

Clone the repository (include `--recurse-submodules` if you also want the linked `frontend/` submodule):

```bash
git clone --recurse-submodules https://github.com/ramulapentaramakotesh-stack/Criminal-Network-Analysis.git
cd Criminal-Network-Analysis/backend
```

Create a `.env` file inside `backend/` (**never commit this file**):

```env
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=your_neo4j_password
NEO4J_DATABASE=neo4j

GROQ_API_KEY=your_groq_api_key
# Optional override (defaults to groq/compound)
GROQ_MODEL=groq/compound
```

---

## 🏃 Step 2: Running the Backend & Test Suite

```bash
# 1. Create & activate a virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS / Linux

# 2. Install Python packages
pip install fastapi uvicorn python-dotenv pydantic neo4j langchain-neo4j openai python-multipart

# 3. Verify Neo4j & pipeline connectivity (optional)
python test_neo4j.py
python test_pipeline.py

# 4. Start the FastAPI backend
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

Interactive Swagger docs will be available at `http://localhost:8000/docs`.

---

## 📡 API Endpoints & Investigation Flow

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `POST` | `/upload` | Ingests multiple JSON files for a `case_name`, auto-classifies dataset types, runs `EntityResolutionEngine`, merges into Neo4j, and saves `sessions/{case_name}.json`. |
| `GET` | `/api/graph/{case_name}` | Returns all case-scoped Neo4j nodes and links for graph visualization. |
| `POST` | `/chat` | Runs the 3-stage GraphRAG pipeline (`QueryPlanner` → `EvidenceEngine` → `Groq LLM`) and returns `InvestigationResult`. |
| `POST` | `/api/analytics/{case_name}` | Runs Neo4j GDS Degree, Betweenness, and Louvain clustering + generates a Markdown Network Intelligence Report. |
| `GET` | `/api/timeline/{case_name}` | Builds a chronologically sorted event timeline from transactions, call logs, and vehicle sightings. |
| `DELETE` | `/investigations/{case_id}` | Deletes a case's Neo4j subgraph and removes its local session file. |

---

### 👨‍💻 Contributors

**Ramakotesh Ramulapenta** • [`@ramulapentaramakotesh-stack`](https://github.com/ramulapentaramakotesh-stack)

*Built for transparent, deterministic, and provenance-backed law enforcement network analysis.*
