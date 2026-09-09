import os
import json
import re
import difflib
import warnings
import logging
from typing import List, Dict, Any, Set
from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from neo4j import GraphDatabase

# Mute deprecation warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# LangChain Neo4j is only used for schema refresh during ingestion
from langchain_neo4j import Neo4jGraph

# Our deterministic services
from services.graph_context import (
    get_case_overview, search_entities, get_entity_details,
    get_entity_neighbors, find_shortest_paths, get_full_case_graph,
    get_transactions, get_communications, run_centrality_analysis, delete_case_graph
)
from services.analytics_ai import generate_network_analytics_report
from services.investigation_ai import answer_investigation_question, get_llm_client
from services.dataset_registry import register_dataset

logging.basicConfig(level=logging.INFO)

# Force reload environment variables
load_dotenv(override=True)

app = FastAPI(title="Law Enforcement GraphRAG Engine - Phase 1 ER")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==========================================
# PHASE 1: ALGORITHMIC ENTITY RESOLUTION (ER)
# ==========================================
class EntityResolutionEngine:
    """
    Deterministic, algorithmic engine to resolve duplicate, misspelled, 
    and unstructured person identities across disparate datasets.
    """
    
    STOP_WORDS = {"mr", "mrs", "ms", "dr", "shri", "smt", "late", "officer", "constable"}

    @classmethod
    def clean_string(cls, text: str) -> str:
        if not text or not isinstance(text, str):
            return ""
        # Lowercase and strip punctuation
        cleaned = re.sub(r'[^a-zA-Z0-9\s]', ' ', text.lower()).strip()
        tokens = [w for w in cleaned.split() if w not in cls.STOP_WORDS]
        return " ".join(tokens)

    @classmethod
    def token_sort_ratio(cls, s1: str, s2: str) -> float:
        """
        Calculates similarity regardless of word ordering:
        'Vikram Sharma' vs 'Sharma, Vikram' => 100% match.
        """
        c1 = " ".join(sorted(cls.clean_string(s1).split()))
        c2 = " ".join(sorted(cls.clean_string(s2).split()))
        if not c1 or not c2:
            return 0.0
        return difflib.SequenceMatcher(None, c1, c2).ratio() * 100.0

    @classmethod
    def resolve_entities(cls, raw_persons: List[Dict[str, Any]], similarity_threshold: float = 82.0):
        """
        Clusters raw records into canonical entities and creates an ID remapping table.
        """
        if not raw_persons:
            return [], {}

        n = len(raw_persons)
        parent = list(range(n))

        def find(i):
            if parent[i] == i:
                return i
            parent[i] = find(parent[i])
            return parent[i]

        def union(i, j):
            root_i = find(i)
            root_j = find(j)
            if root_i != root_j:
                parent[root_i] = root_j

        # Pairwise algorithmic comparison
        for i in range(n):
            name_i = raw_persons[i].get("full_name", "")
            phone_i = raw_persons[i].get("phone") or raw_persons[i].get("phone_number")
            for j in range(i + 1, n):
                name_j = raw_persons[j].get("full_name", "")
                phone_j = raw_persons[j].get("phone") or raw_persons[j].get("phone_number")

                # Direct phone match takes precedence
                if phone_i and phone_j and str(phone_i).strip() == str(phone_j).strip():
                    union(i, j)
                    continue

                # Fuzzy token matching for names
                if name_i and name_j:
                    score = cls.token_sort_ratio(name_i, name_j)
                    if score >= similarity_threshold:
                        union(i, j)

        clusters: Dict[int, List[Dict[str, Any]]] = {}
        for idx in range(n):
            root = find(idx)
            clusters.setdefault(root, []).append(raw_persons[idx])

        resolved_canonical_persons = []
        id_remapping_table: Dict[str, str] = {}

        for group in clusters.values():
            # Canonical selection: pick the record with the most complete name
            canonical_record = max(group, key=lambda x: len(str(x.get("full_name", ""))))
            canonical_id = str(canonical_record.get("person_id", f"PER_{id(canonical_record)}"))
            canonical_name = canonical_record.get("full_name", "Unknown")

            all_aliases: Set[str] = set()
            max_risk = 0

            for member in group:
                member_id = str(member.get("person_id", ""))
                if member_id:
                    id_remapping_table[member_id] = canonical_id
                
                raw_name = member.get("full_name")
                if raw_name:
                    all_aliases.add(raw_name)
                    id_remapping_table[raw_name.lower().strip()] = canonical_id

                try:
                    score = int(member.get("risk_score", 0))
                    if score > max_risk:
                        max_risk = score
                except (ValueError, TypeError):
                    pass

            resolved_canonical_persons.append({
                "primary_id": canonical_id,
                "canonical_name": canonical_name,
                "aliases": list(all_aliases),
                "risk_score": max_risk,
                "dob": canonical_record.get("dob", ""),
                "_source_file": canonical_record.get("_source_file", ""),
                "_source_row": canonical_record.get("_source_row", "")
            })

        return resolved_canonical_persons, id_remapping_table


# ==========================================
# NEO4J & LLM INITIALIZATION
# ==========================================
NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USER = os.getenv("NEO4J_USER") or os.getenv("NEO4J_USERNAME") or "neo4j"
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE", "neo4j")

driver = None
graph = None

print("\n--- INITIALIZING BACKEND ---")
try:
    if not NEO4J_URI or not NEO4J_PASSWORD:
        raise ValueError("Missing Neo4j credentials in .env")

    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    driver.verify_connectivity()
    print("[OK] Neo4j Database: CONNECTED")

    graph = Neo4jGraph(
        url=NEO4J_URI,
        username=NEO4J_USER,
        password=NEO4J_PASSWORD,
        database=NEO4J_DATABASE
    )

    # Verify LLM client (xAI or Groq via OpenAI-compatible API)
    llm_client, llm_model = get_llm_client()
    if llm_client:
        provider = "xAI/Grok" if os.getenv("XAI_API_KEY") else "Groq"
        print(f"[OK] AI Brain ({provider}, model={llm_model}): CONFIGURED")
    else:
        print("[WARN] No AI API Key found. Set XAI_API_KEY or GROQ_API_KEY in .env")

except Exception as e:
    print(f"[ERROR] CONNECTION FAILED: {e}")
print("----------------------------\n")


# ==========================================
# INGESTION HANDLERS (CYPHER MERGES)
# ==========================================
def ingest_resolved_persons(tx, data, case_name):
    query = """
    UNWIND $batch AS p
    MERGE (node:Person {person_id: p.primary_id, case_id: $case_name})
    SET node.full_name = p.canonical_name,
        node.aliases = p.aliases,
        node.risk_score = coalesce(p.risk_score, 0),
        node.dob = p.dob,
        node._source_file = p._source_file,
        node._source_row = p._source_row
    """
    tx.run(query, batch=data, case_name=case_name)

def ingest_transactions(tx, data, case_name):
    query = """
    UNWIND $batch AS t
    MERGE (sender:Person {person_id: t.sender_id, case_id: $case_name})
    MERGE (receiver:Person {person_id: t.receiver_id, case_id: $case_name})
    MERGE (sender)-[r:TRANSFERRED_MONEY {tx_id: t.tx_id}]->(receiver)
    SET r.amount = t.amount,
        r._source_file = t._source_file,
        r._source_row = t._source_row
    """
    tx.run(query, batch=data, case_name=case_name)

def ingest_vehicles(tx, data, case_name):
    query = """
    UNWIND $batch AS v
    MERGE (veh:Vehicle {vehicle_id: v.vehicle_id, case_id: $case_name})
    SET veh.license_plate = v.license_plate,
        veh._source_file = v._source_file,
        veh._source_row = v._source_row
    WITH veh, v WHERE v.registered_owner_id IS NOT NULL
    MERGE (owner:Person {person_id: v.registered_owner_id, case_id: $case_name})
    MERGE (owner)-[r:OWNS_VEHICLE]->(veh)
    SET r._source_file = v._source_file,
        r._source_row = v._source_row
    """
    tx.run(query, batch=data, case_name=case_name)

def ingest_cases(tx, data, case_name):
    query = """
    UNWIND $batch AS c
    MERGE (kase:Case {case_id: c.case_id, parent_operation: $case_name})
    SET kase._source_file = c._source_file,
        kase._source_row = c._source_row
    WITH kase, c
    FOREACH (pid IN coalesce(c.involved_person_ids, []) |
        MERGE (p:Person {person_id: pid, case_id: $case_name}) 
        MERGE (p)-[r:INVOLVED_IN]->(kase)
        SET r._source_file = c._source_file, r._source_row = c._source_row
    )
    FOREACH (vid IN coalesce(c.involved_vehicle_ids, []) |
        MERGE (v:Vehicle {vehicle_id: vid, case_id: $case_name}) 
        MERGE (v)-[r:LINKED_TO_CASE]->(kase)
        SET r._source_file = c._source_file, r._source_row = c._source_row
    )
    """
    tx.run(query, batch=data, case_name=case_name)

def ingest_communications(tx, data, case_name):
    query = """
    UNWIND $batch AS comm
    MERGE (caller:Person {person_id: comm.caller_id, case_id: $case_name})
    MERGE (receiver:Person {person_id: comm.receiver_id, case_id: $case_name})
    MERGE (caller)-[r:CALLED {call_id: comm.call_id}]->(receiver)
    SET r.timestamp = comm.timestamp,
        r.duration = comm.duration,
        r._source_file = comm._source_file,
        r._source_row = comm._source_row
    """
    tx.run(query, batch=data, case_name=case_name)


# ==========================================
# ENDPOINTS
# ==========================================
@app.post("/upload")
async def upload_case_data(files: List[UploadFile] = File(...), case_name: str = Form(...)):
    if not driver:
        raise HTTPException(status_code=500, detail="Database Offline.")

    parsed_data = {
        "persons": [],
        "transactions": [],
        "vehicles": [],
        "cases": [],
        "communications": []
    }
    summary = {}
    total_records = 0

    try:
        # Step 1: In-memory classification of uploaded datasets
        for file in files:
            contents = await file.read()
            try:
                data = json.loads(contents)
            except Exception:
                continue
            if not data or not isinstance(data, list):
                continue

            # Inject provenance
            for idx, record in enumerate(data):
                if isinstance(record, dict):
                    record["_source_file"] = file.filename
                    record["_source_row"] = idx + 1

            sample = data[0]
            records_count = len(data)
            total_records += records_count

            if "person_id" in sample and "full_name" in sample:
                parsed_data["persons"].extend(data)
                summary[file.filename] = f"{records_count} raw persons"
                file_type = "persons"
            elif "tx_id" in sample and "sender_id" in sample:
                parsed_data["transactions"].extend(data)
                summary[file.filename] = f"{records_count} transactions"
                file_type = "transactions"
            elif "vehicle_id" in sample and "license_plate" in sample:
                parsed_data["vehicles"].extend(data)
                summary[file.filename] = f"{records_count} vehicles"
                file_type = "vehicles"
            elif "case_id" in sample and ("involved_person_ids" in sample or "case_type" in sample):
                parsed_data["cases"].extend(data)
                summary[file.filename] = f"{records_count} case events"
                file_type = "cases"
            elif "call_id" in sample and "caller_id" in sample:
                parsed_data["communications"].extend(data)
                summary[file.filename] = f"{records_count} calls"
                file_type = "communications"
            else:
                file_type = "unknown"

            # Register dataset for provenance tracking
            register_dataset(driver, case_name, file.filename, file_type, records_count)

        # Step 2: Algorithmic Resolution on Persons
        resolved_persons, id_map = EntityResolutionEngine.resolve_entities(parsed_data["persons"])
        
        # Step 3: Remap Foreign References in Related Datasets
        if id_map:
            for tx in parsed_data["transactions"]:
                tx["sender_id"] = id_map.get(str(tx.get("sender_id")), str(tx.get("sender_id")))
                tx["receiver_id"] = id_map.get(str(tx.get("receiver_id")), str(tx.get("receiver_id")))

            for v in parsed_data["vehicles"]:
                if v.get("registered_owner_id"):
                    v["registered_owner_id"] = id_map.get(str(v["registered_owner_id"]), str(v["registered_owner_id"]))

            for c in parsed_data["cases"]:
                if c.get("involved_person_ids"):
                    c["involved_person_ids"] = [id_map.get(str(pid), str(pid)) for pid in c["involved_person_ids"]]

            for comm in parsed_data["communications"]:
                comm["caller_id"] = id_map.get(str(comm.get("caller_id")), str(comm.get("caller_id")))
                comm["receiver_id"] = id_map.get(str(comm.get("receiver_id")), str(comm.get("receiver_id")))

        # Step 4: Write Clean Unified Graph to Neo4j
        with driver.session() as session:
            if resolved_persons:
                session.execute_write(ingest_resolved_persons, resolved_persons, case_name)
            if parsed_data["transactions"]:
                session.execute_write(ingest_transactions, parsed_data["transactions"], case_name)
            if parsed_data["vehicles"]:
                session.execute_write(ingest_vehicles, parsed_data["vehicles"], case_name)
            if parsed_data["cases"]:
                session.execute_write(ingest_cases, parsed_data["cases"], case_name)
            if parsed_data["communications"]:
                session.execute_write(ingest_communications, parsed_data["communications"], case_name)

        if graph:
            graph.refresh_schema()

        # Step 5: Save Session State for Evidence Builder
        import os
        os.makedirs("sessions", exist_ok=True)
        with open(f"sessions/{case_name}.json", "w") as f:
            json.dump(parsed_data, f)

        return {
            "status": "success",
            "total_records_processed": total_records,
            "resolved_unique_persons": len(resolved_persons),
            "breakdown": summary
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/graph/{case_name}")
def get_case_graph(case_name: str):
    if not driver:
        return {"nodes": [], "links": []}

    query = """
    MATCH (n {case_id: $case_name})
    OPTIONAL MATCH (n)-[r]->(m {case_id: $case_name})
    RETURN n, r, m
    """
    nodes_set, links = {}, []
    try:
        with driver.session() as session:
            results = session.run(query, case_name=case_name)
            for record in results:
                n, r, m = record["n"], record["r"], record["m"]
                if n and n.element_id not in nodes_set:
                    nodes_set[n.element_id] = {
                        "id": n.element_id,
                        "label": list(n.labels)[0] if n.labels else "Unknown",
                        "properties": dict(n)
                    }
                if r and m:
                    if m.element_id not in nodes_set:
                        nodes_set[m.element_id] = {
                            "id": m.element_id,
                            "label": list(m.labels)[0] if m.labels else "Unknown",
                            "properties": dict(m)
                        }
                    links.append({
                        "source": n.element_id,
                        "target": m.element_id,
                        "type": r.type,
                        "properties": dict(r)
                    })
        return {"nodes": list(nodes_set.values()), "links": links}
    except Exception:
        return {"nodes": [], "links": []}


class ChatRequest(BaseModel):
    query: str
    case_id: str
    user_id: str
    conversation_history: list = []

@app.post("/chat")
async def investigate_chat(request: ChatRequest):
    if not driver:
        return {"answer": "Database is offline. Check Neo4j connection.", "status": "error"}

    try:
        # Load session data for source record evidence
        case_data = {}
        try:
            with open(f"sessions/{request.case_id}.json", "r") as f:
                case_data = json.load(f)
        except Exception:
            pass

        # Run the deterministic investigation pipeline
        result = answer_investigation_question(
            driver=driver,
            case_id=request.case_id,
            user_id=request.user_id,
            question=request.query,
            case_data=case_data,
            conversation_history=request.conversation_history
        )

        return result.to_chat_response()

    except Exception as e:
        logging.error(f"Chat endpoint error: {e}")
        return {"answer": f"Investigation service error: {str(e)[:200]}", "status": "error"}


class DeleteRequest(BaseModel):
    user_id: str

@app.delete("/investigations/{case_id}")
async def delete_investigation(case_id: str, request: DeleteRequest):
    """Delete an investigation: clean Neo4j graph + session data."""
    if not driver:
        raise HTTPException(status_code=500, detail="Database offline")

    try:
        # 1. Delete Neo4j graph data
        graph_result = delete_case_graph(driver, case_id)
        if not graph_result.get("success"):
            raise HTTPException(status_code=500, detail=f"Graph deletion failed: {graph_result.get('error', 'Unknown')}")

        # 2. Delete session file
        session_file = f"sessions/{case_id}.json"
        if os.path.exists(session_file):
            os.remove(session_file)

        return {
            "status": "success",
            "message": f"Investigation {case_id} permanently deleted",
            "deleted_nodes": graph_result.get("deleted_nodes", 0),
            "deleted_cases": graph_result.get("deleted_cases", 0)
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
class AnalyticsRequest(BaseModel):
    chat_history: List[Dict[str, str]] = []

@app.post("/api/analytics/{case_name}")
def get_case_analytics(case_name: str, req: AnalyticsRequest):
    """Compute network analytics using the graph_context service."""
    if not driver:
        return {"error": "Database offline"}
    try:
        # Run raw Neo4j analytics
        metrics = run_centrality_analysis(driver, case_name)
        
        # If there are actual entities, generate the AI report
        if metrics and not metrics.get("error") and metrics.get("rankings"):
            report = generate_network_analytics_report(case_name, metrics, req.chat_history)
            metrics["ai_interpretation"] = report
            
        return metrics
    except Exception as e:
        return {"error": str(e)}


@app.get("/api/timeline/{case_name}")
def get_case_timeline(case_name: str):
    """Get chronologically ordered events for a case."""
    events = []

    try:
        # Load session data
        session_file = f"sessions/{case_name}.json"
        if os.path.exists(session_file):
            with open(session_file, "r") as f:
                case_data = json.load(f)

            # Transactions
            for tx in case_data.get("transactions", []):
                if tx.get("date"):
                    events.append({
                        "date": tx["date"],
                        "type": "transaction",
                        "title": f"₹{tx.get('amount', 0)} transfer",
                        "detail": f"{tx.get('sender_id', '?')} → {tx.get('receiver_id', '?')}"
                    })

            # Communications
            for comm in case_data.get("communications", []):
                ts = comm.get("timestamp", "")
                date_str = str(ts).split("T")[0] if "T" in str(ts) else str(ts).split(" ")[0] if ts else ""
                if date_str:
                    events.append({
                        "date": date_str,
                        "type": "communication",
                        "title": f"Call ({comm.get('duration', '?')}s)",
                        "detail": f"{comm.get('caller_id', '?')} → {comm.get('receiver_id', '?')}"
                    })

            # Vehicles
            for v in case_data.get("vehicles", []):
                if v.get("last_seen_date"):
                    events.append({
                        "date": v["last_seen_date"],
                        "type": "vehicle",
                        "title": f"Vehicle {v.get('license_plate', '?')}",
                        "detail": f"Location: {v.get('last_seen_location', '?')}"
                    })

        # Sort chronologically
        events.sort(key=lambda x: x.get("date", ""))
        return {"events": events}

    except Exception as e:
        return {"events": [], "error": str(e)}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)