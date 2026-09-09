"""
Evidence Query Engine — Deterministic evidence retrieval for LE-PaaS.

Receives a structured QueryPlan from the Query Planner.
Retrieves evidence from Neo4j + source records.
Returns structured evidence with complete provenance chains.

The Evidence Engine NEVER calls the LLM.
It is purely deterministic: QueryPlan → Neo4j → Evidence.
"""
import logging
import uuid
from typing import Dict, List, Any, Optional

from services import graph_context
from services.entity_resolver import EntityResolver

logger = logging.getLogger("evidence_engine")


def retrieve_evidence(
    driver,
    case_id: str,
    query_plan: Dict[str, Any],
    case_data: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Execute the evidence retrieval based on the structured QueryPlan.
    
    Returns a comprehensive evidence bundle with provenance.
    """
    intent = query_plan.get("intent", "GENERAL_INVESTIGATION")
    resolved_entities = query_plan.get("resolved_entities", [])
    entity_ids = [e.get("entity_id", "") for e in resolved_entities if e.get("entity_id")]
    depth = query_plan.get("relationship_depth", 2)

    result = {
        "entities": [],
        "relationships": [],
        "paths": [],
        "source_records": [],
        "source_reports": [],
        "analytics": {},
        "timeline": [],
        "case_overview": {},
        "entity_flow_nodes": [],
        "entity_flow_edges": [],
    }

    try:
        # Always get case overview
        result["case_overview"] = graph_context.get_case_overview(driver, case_id)

        # --- Intent-based retrieval ---
        if query_plan.get("include_evidence", True):
            if intent == "CASE_SUMMARY":
                _retrieve_case_summary(driver, case_id, case_data, result)
    
            elif intent in ("ENTITY_LOOKUP", "ENTITY_PROFILE"):
                _retrieve_entity_profiles(driver, case_id, entity_ids, resolved_entities, case_data, result)
    
            elif intent == "ENTITY_NETWORK":
                _retrieve_entity_network(driver, case_id, entity_ids, resolved_entities, depth, case_data, result)
    
            elif intent in ("RELATIONSHIP_LOOKUP", "SHORTEST_PATH", "MULTI_HOP_CONNECTION"):
                _retrieve_paths(driver, case_id, resolved_entities, case_data, result)
    
            elif intent == "COMMUNICATION_ANALYSIS":
                _retrieve_communications(driver, case_id, entity_ids, case_data, result)
    
            elif intent == "TRANSACTION_ANALYSIS":
                _retrieve_transactions(driver, case_id, entity_ids, case_data, result)
    
            elif intent == "VEHICLE_ANALYSIS":
                _retrieve_vehicles(driver, case_id, entity_ids, case_data, result)
    
            elif intent in ("NEXT_LEAD", "SUSPICIOUS_PATTERN"):
                _retrieve_lead_discovery(driver, case_id, case_data, result)
    
            elif intent in ("COMMUNITY_ANALYSIS", "CENTRALITY_ANALYSIS"):
                _retrieve_analytics(driver, case_id, case_data, result)
    
            elif intent == "TIMELINE_ANALYSIS":
                _retrieve_timeline(driver, case_id, entity_ids, case_data, result)
    
            elif intent in ("EVIDENCE_REQUEST", "SOURCE_REPORT_REQUEST"):
                _retrieve_evidence_request(driver, case_id, entity_ids, query_plan, case_data, result)
    
            elif intent == "FULL_NETWORK_ANALYSIS":
                _retrieve_full_network(driver, case_id, case_data, result)
    
            else:  # GENERAL_INVESTIGATION
                _retrieve_general(driver, case_id, entity_ids, resolved_entities, case_data, result)

        # Always try to resolve entities if we have them but haven't retrieved them yet
        if entity_ids and not result["entities"]:
            _retrieve_entity_profiles(driver, case_id, entity_ids, resolved_entities, case_data, result)

        # Always build source reports from retrieved evidence
        if not result["source_reports"]:
            result["source_reports"] = _build_source_reports(case_data, result)

        # Build timeline if requested and not yet built
        if query_plan.get("include_timeline") and not result["timeline"]:
            result["timeline"] = _build_timeline(case_data, entity_ids)

        # Build entity flow (nodes + edges for visualization)
        _build_entity_flow(result)

    except Exception as e:
        logger.error(f"Evidence retrieval failed: {e}")
        result["retrieval_error"] = str(e)

    return result


# ==========================================
# RETRIEVAL STRATEGIES
# ==========================================

def _retrieve_case_summary(driver, case_id, case_data, result):
    """Retrieve case-wide summary data."""
    result["analytics"] = _get_analytics_safe(driver, case_id)
    
    # Get full graph overview
    full_graph = graph_context.get_full_case_graph(driver, case_id, max_nodes=200)
    
    # Extract unique entities
    for entity in full_graph.get("entities", []):
        if isinstance(entity, dict) and entity.get("id"):
            result["entities"].append({
                "id": entity["id"],
                "name": entity.get("name", "Unknown"),
                "type": entity.get("label", "Unknown"),
                "risk_score": entity.get("risk_score"),
            })

    # Extract relationships
    for rel in full_graph.get("relationships", [])[:50]:
        if isinstance(rel, dict):
            result["relationships"].append({
                "id": f"rel_{rel.get('source_id', '')}_{rel.get('target_id', '')}_{rel.get('relationship', '')}",
                "source_id": rel.get("source_id", ""),
                "target_id": rel.get("target_id", ""),
                "source_name": rel.get("source_name", ""),
                "target_name": rel.get("target_name", ""),
                "relationship_type": rel.get("relationship", ""),
                "properties": rel.get("rel_props", {}),
            })

    result["source_reports"] = _build_source_reports(case_data, result)
    result["timeline"] = _build_timeline(case_data, [])


def _retrieve_entity_profiles(driver, case_id, entity_ids, resolved_entities, case_data, result):
    """Retrieve detailed profiles for resolved entities."""
    for entity in resolved_entities:
        eid = entity.get("entity_id", "")
        if not eid:
            continue

        # Get entity details from Neo4j
        details = graph_context.get_entity_details(driver, case_id, eid)
        
        entity_node = {
            "id": eid,
            "name": entity.get("canonical_name", details.get("properties", {}).get("full_name", "Unknown")),
            "type": entity.get("entity_type", "Person"),
            "properties": details.get("properties", {}),
            "match_type": entity.get("match_type", "exact"),
            "match_confidence": entity.get("confidence", 1.0),
            "risk_score": details.get("properties", {}).get("risk_score"),
            "aliases": details.get("properties", {}).get("aliases", []),
        }
        result["entities"].append(entity_node)

        # Get relationships
        for rel in details.get("relationships", []):
            if isinstance(rel, dict) and "error" not in rel:
                result["relationships"].append({
                    "id": f"rel_{eid}_{rel.get('other_id', '')}_{rel.get('rel_type', '')}",
                    "source_id": eid if rel.get("is_outgoing") else rel.get("other_id", ""),
                    "target_id": rel.get("other_id", "") if rel.get("is_outgoing") else eid,
                    "source_name": entity_node["name"] if rel.get("is_outgoing") else rel.get("other_name", ""),
                    "target_name": rel.get("other_name", "") if rel.get("is_outgoing") else entity_node["name"],
                    "source_type": entity_node["type"] if rel.get("is_outgoing") else rel.get("other_label", "Unknown"),
                    "target_type": rel.get("other_label", "Unknown") if rel.get("is_outgoing") else entity_node["type"],
                    "relationship_type": rel.get("rel_type", "CONNECTED"),
                    "properties": rel.get("rel_props", {}),
                    "direction": "outgoing" if rel.get("is_outgoing") else "incoming",
                })

    # Build source records for matched entities
    result["source_records"] = _get_source_records_for_entities(case_data, entity_ids)


def _retrieve_entity_network(driver, case_id, entity_ids, resolved_entities, depth, case_data, result):
    """Retrieve network neighborhood for entities."""
    # First get profiles
    _retrieve_entity_profiles(driver, case_id, entity_ids, resolved_entities, case_data, result)
    
    # Then get 2nd-degree neighbors if depth > 1
    if depth >= 2:
        neighbor_ids = set()
        for rel in result["relationships"]:
            other_id = rel.get("target_id") if rel.get("source_id") in entity_ids else rel.get("source_id")
            if other_id and other_id not in entity_ids:
                neighbor_ids.add(other_id)

        # Get neighbors' connections (2nd hop)
        for nid in list(neighbor_ids)[:10]:  # Limit to 10 to avoid explosion
            neighbors = graph_context.get_entity_neighbors(driver, case_id, nid)
            for rel in neighbors:
                if isinstance(rel, dict) and "error" not in rel:
                    result["relationships"].append({
                        "id": f"rel_{nid}_{rel.get('neighbor_id', '')}_{rel.get('relationship', '')}",
                        "source_id": nid,
                        "target_id": rel.get("neighbor_id", ""),
                        "source_name": "",  # Will be resolved from entities
                        "target_name": rel.get("neighbor_name", ""),
                        "source_type": "",
                        "target_type": rel.get("neighbor_type", "Unknown"),
                        "relationship_type": rel.get("relationship", "CONNECTED"),
                        "properties": rel.get("rel_properties", {}),
                    })

    # Get communications and transactions for primary entities
    for eid in entity_ids:
        comms = graph_context.get_communications(driver, case_id, eid)
        for c in comms:
            if isinstance(c, dict) and "error" not in c:
                result["source_records"].append(_comm_to_source_record(c))

        txns = graph_context.get_transactions(driver, case_id, eid)
        for t in txns:
            if isinstance(t, dict) and "error" not in t:
                result["source_records"].append(_txn_to_source_record(t))


def _retrieve_paths(driver, case_id, resolved_entities, case_data, result):
    """Find paths between entities."""
    if len(resolved_entities) >= 2:
        src = resolved_entities[0]
        tgt = resolved_entities[1]
        paths = graph_context.find_shortest_paths(
            driver, case_id, src.get("canonical_name", ""), tgt.get("canonical_name", "")
        )
        result["paths"] = paths

        # Also get profiles for both entities
        for entity in resolved_entities[:2]:
            eid = entity.get("entity_id", "")
            if eid:
                details = graph_context.get_entity_details(driver, case_id, eid)
                result["entities"].append({
                    "id": eid,
                    "name": entity.get("canonical_name", ""),
                    "type": entity.get("entity_type", "Person"),
                    "properties": details.get("properties", {}),
                })


def _retrieve_communications(driver, case_id, entity_ids, case_data, result):
    """Retrieve communication records."""
    if entity_ids:
        for eid in entity_ids:
            comms = graph_context.get_communications(driver, case_id, eid)
            for c in comms:
                if isinstance(c, dict) and "error" not in c:
                    result["source_records"].append(_comm_to_source_record(c))
                    result["relationships"].append({
                        "id": f"rel_call_{c.get('call_id', '')}",
                        "source_id": c.get("caller_id", ""),
                        "target_id": c.get("receiver_id", ""),
                        "source_name": c.get("caller_name", ""),
                        "target_name": c.get("receiver_name", ""),
                        "relationship_type": "CALLED",
                        "properties": {
                            "call_id": c.get("call_id"),
                            "timestamp": c.get("timestamp"),
                            "duration": c.get("duration"),
                        },
                    })
    else:
        comms = graph_context.get_communications(driver, case_id)
        for c in comms:
            if isinstance(c, dict) and "error" not in c:
                result["source_records"].append(_comm_to_source_record(c))


def _retrieve_transactions(driver, case_id, entity_ids, case_data, result):
    """Retrieve transaction records."""
    if entity_ids:
        for eid in entity_ids:
            txns = graph_context.get_transactions(driver, case_id, eid)
            for t in txns:
                if isinstance(t, dict) and "error" not in t:
                    result["source_records"].append(_txn_to_source_record(t))
                    result["relationships"].append({
                        "id": f"rel_tx_{t.get('tx_id', '')}",
                        "source_id": t.get("sender_id", ""),
                        "target_id": t.get("receiver_id", ""),
                        "source_name": t.get("sender_name", ""),
                        "target_name": t.get("receiver_name", ""),
                        "relationship_type": "TRANSFERRED_MONEY",
                        "properties": {
                            "tx_id": t.get("tx_id"),
                            "amount": t.get("amount"),
                        },
                    })
    else:
        txns = graph_context.get_transactions(driver, case_id)
        for t in txns:
            if isinstance(t, dict) and "error" not in t:
                result["source_records"].append(_txn_to_source_record(t))


def _retrieve_vehicles(driver, case_id, entity_ids, case_data, result):
    """Retrieve vehicle-related evidence."""
    for eid in entity_ids:
        details = graph_context.get_entity_details(driver, case_id, eid)
        for rel in details.get("relationships", []):
            if rel.get("rel_type") in ("OWNS_VEHICLE", "LINKED_TO_CASE"):
                result["relationships"].append({
                    "id": f"rel_{eid}_{rel.get('other_id', '')}_{rel.get('rel_type', '')}",
                    "source_id": eid,
                    "target_id": rel.get("other_id", ""),
                    "source_name": details.get("properties", {}).get("full_name", ""),
                    "target_name": rel.get("other_name", ""),
                    "relationship_type": rel.get("rel_type", ""),
                    "properties": rel.get("rel_props", {}),
                })

    # Get vehicle source records
    for v in case_data.get("vehicles", []):
        owner = str(v.get("registered_owner_id", ""))
        vid = str(v.get("vehicle_id", ""))
        if owner in entity_ids or vid in entity_ids:
            result["source_records"].append({
                "evidence_id": f"ev_{vid}",
                "dataset_id": "vehicles",
                "original_filename": v.get("_source_file", "vehicles.json"),
                "record_id": vid,
                "record_type": "vehicle",
                "detail": f"{v.get('license_plate', '?')} owned by {owner}",
                "raw_fields": {k: v2 for k, v2 in v.items() if not k.startswith("_")},
            })


def _retrieve_lead_discovery(driver, case_id, case_data, result):
    """Retrieve data needed for lead discovery."""
    result["analytics"] = _get_analytics_safe(driver, case_id)
    
    # Get all transactions and communications for pattern analysis
    result["source_records"].extend([
        _txn_to_source_record(t) for t in graph_context.get_transactions(driver, case_id)
        if isinstance(t, dict) and "error" not in t
    ])
    result["source_records"].extend([
        _comm_to_source_record(c) for c in graph_context.get_communications(driver, case_id)
        if isinstance(c, dict) and "error" not in c
    ])

    # Get full graph for lead scoring
    full_graph = graph_context.get_full_case_graph(driver, case_id, max_nodes=200)
    for entity in full_graph.get("entities", []):
        if isinstance(entity, dict) and entity.get("id"):
            result["entities"].append({
                "id": entity["id"],
                "name": entity.get("name", "Unknown"),
                "type": entity.get("label", "Unknown"),
                "risk_score": entity.get("risk_score"),
            })
    for rel in full_graph.get("relationships", [])[:100]:
        if isinstance(rel, dict):
            result["relationships"].append({
                "id": f"rel_{rel.get('source_id', '')}_{rel.get('target_id', '')}_{rel.get('relationship', '')}",
                "source_id": rel.get("source_id", ""),
                "target_id": rel.get("target_id", ""),
                "source_name": rel.get("source_name", ""),
                "target_name": rel.get("target_name", ""),
                "relationship_type": rel.get("relationship", ""),
                "properties": rel.get("rel_props", {}),
            })


def _retrieve_analytics(driver, case_id, case_data, result):
    """Retrieve graph analytics."""
    result["analytics"] = _get_analytics_safe(driver, case_id)
    
    # Also get top entities for context
    analytics = result["analytics"]
    if analytics.get("rankings"):
        for r in analytics["rankings"][:15]:
            result["entities"].append({
                "id": r.get("id", ""),
                "name": r.get("name", "Unknown"),
                "type": r.get("label", "Person"),
                "metrics": {
                    "degree": r.get("degree", 0),
                    "betweenness": r.get("betweenness", 0),
                    "pagerank": r.get("pagerank", 0),
                },
            })


def _retrieve_timeline(driver, case_id, entity_ids, case_data, result):
    """Retrieve timeline events."""
    result["timeline"] = _build_timeline(case_data, entity_ids)


def _retrieve_evidence_request(driver, case_id, entity_ids, query_plan, case_data, result):
    """Retrieve evidence/source records."""
    # Use resolved references if available
    refs = query_plan.get("resolved_references", {})
    
    if refs.get("last_communications"):
        # Return specific communication records
        for comm in case_data.get("communications", []):
            if comm.get("call_id") in refs["last_communications"]:
                result["source_records"].append(_comm_to_source_record(comm))
    elif refs.get("last_transactions"):
        for tx in case_data.get("transactions", []):
            if tx.get("tx_id") in refs["last_transactions"]:
                result["source_records"].append(_txn_to_source_record(tx))
    elif entity_ids:
        result["source_records"] = _get_source_records_for_entities(case_data, entity_ids)
    else:
        # Return all source records
        result["source_records"] = _get_all_source_records(case_data)


def _retrieve_full_network(driver, case_id, case_data, result):
    """Retrieve the complete network."""
    result["analytics"] = _get_analytics_safe(driver, case_id)
    full_graph = graph_context.get_full_case_graph(driver, case_id, max_nodes=500)
    
    for entity in full_graph.get("entities", []):
        if isinstance(entity, dict):
            result["entities"].append({
                "id": entity.get("id", ""),
                "name": entity.get("name", "Unknown"),
                "type": entity.get("label", "Unknown"),
                "risk_score": entity.get("risk_score"),
            })
    
    for rel in full_graph.get("relationships", []):
        if isinstance(rel, dict):
            result["relationships"].append({
                "id": f"rel_{rel.get('source_id', '')}_{rel.get('target_id', '')}",
                "source_id": rel.get("source_id", ""),
                "target_id": rel.get("target_id", ""),
                "source_name": rel.get("source_name", ""),
                "target_name": rel.get("target_name", ""),
                "relationship_type": rel.get("relationship", ""),
                "properties": rel.get("rel_props", {}),
            })


def _retrieve_general(driver, case_id, entity_ids, resolved_entities, case_data, result):
    """General investigation retrieval."""
    if entity_ids:
        _retrieve_entity_network(driver, case_id, entity_ids, resolved_entities, 1, case_data, result)
    else:
        full_graph = graph_context.get_full_case_graph(driver, case_id, max_nodes=100)
        for entity in full_graph.get("entities", [])[:30]:
            if isinstance(entity, dict):
                result["entities"].append({
                    "id": entity.get("id", ""),
                    "name": entity.get("name", "Unknown"),
                    "type": entity.get("label", "Unknown"),
                    "risk_score": entity.get("risk_score"),
                })
        for rel in full_graph.get("relationships", [])[:50]:
            if isinstance(rel, dict):
                result["relationships"].append({
                    "id": f"rel_{rel.get('source_id', '')}_{rel.get('target_id', '')}",
                    "source_id": rel.get("source_id", ""),
                    "target_id": rel.get("target_id", ""),
                    "source_name": rel.get("source_name", ""),
                    "target_name": rel.get("target_name", ""),
                    "relationship_type": rel.get("relationship", ""),
                    "properties": rel.get("rel_props", {}),
                })


# ==========================================
# HELPERS
# ==========================================

def _get_analytics_safe(driver, case_id) -> Dict:
    """Run analytics with error handling."""
    try:
        return graph_context.run_centrality_analysis(driver, case_id)
    except Exception as e:
        logger.warning(f"Analytics failed (likely GDS unavailable on Aura Free): {e}")
        return {"error": str(e), "rankings": [], "communities": []}


def _comm_to_source_record(comm: Dict) -> Dict:
    """Convert a communication record to a source record."""
    return {
        "evidence_id": f"ev_{comm.get('call_id', '')}",
        "dataset_id": "communications",
        "original_filename": comm.get("_source_file", "communications.json"),
        "record_id": comm.get("call_id", ""),
        "record_type": "communication",
        "date": str(comm.get("timestamp", "")),
        "detail": f"{comm.get('caller_name', comm.get('caller_id', '?'))} called {comm.get('receiver_name', comm.get('receiver_id', '?'))} ({comm.get('duration', '?')}s)",
        "raw_fields": {k: v for k, v in comm.items() if not k.startswith("_") and v is not None},
        "entity_ids": [comm.get("caller_id", ""), comm.get("receiver_id", "")],
    }


def _txn_to_source_record(txn: Dict) -> Dict:
    """Convert a transaction record to a source record."""
    return {
        "evidence_id": f"ev_{txn.get('tx_id', '')}",
        "dataset_id": "transactions",
        "original_filename": txn.get("_source_file", "transactions.json"),
        "record_id": txn.get("tx_id", ""),
        "record_type": "transaction",
        "date": str(txn.get("date", "")),
        "detail": f"{txn.get('sender_name', txn.get('sender_id', '?'))} → {txn.get('receiver_name', txn.get('receiver_id', '?'))}: Rs.{txn.get('amount', 0)}",
        "raw_fields": {k: v for k, v in txn.items() if not k.startswith("_") and v is not None},
        "entity_ids": [txn.get("sender_id", ""), txn.get("receiver_id", "")],
    }


def _get_source_records_for_entities(case_data: Dict, entity_ids: List[str]) -> List[Dict]:
    """Get all source records referencing the given entity IDs."""
    records = []
    entity_set = set(str(eid) for eid in entity_ids)

    for tx in case_data.get("transactions", []):
        if str(tx.get("sender_id", "")) in entity_set or str(tx.get("receiver_id", "")) in entity_set:
            records.append(_txn_to_source_record(tx))

    for comm in case_data.get("communications", []):
        if str(comm.get("caller_id", "")) in entity_set or str(comm.get("receiver_id", "")) in entity_set:
            records.append(_comm_to_source_record(comm))

    for v in case_data.get("vehicles", []):
        owner = str(v.get("registered_owner_id", ""))
        vid = str(v.get("vehicle_id", ""))
        if owner in entity_set or vid in entity_set:
            records.append({
                "evidence_id": f"ev_{vid}",
                "dataset_id": "vehicles",
                "original_filename": v.get("_source_file", "vehicles.json"),
                "record_id": vid,
                "record_type": "vehicle",
                "detail": f"{v.get('license_plate', '?')} owned by {owner}",
                "raw_fields": {k: v2 for k, v2 in v.items() if not k.startswith("_") and v2 is not None},
                "entity_ids": [owner],
            })

    return records[:50]


def _get_all_source_records(case_data: Dict) -> List[Dict]:
    """Get all source records from case data."""
    records = []
    for tx in case_data.get("transactions", [])[:20]:
        records.append(_txn_to_source_record(tx))
    for comm in case_data.get("communications", [])[:20]:
        records.append(_comm_to_source_record(comm))
    return records


def _build_source_reports(case_data: Dict, result: Dict) -> List[Dict]:
    """Group source records by dataset/filename into source reports."""
    # Group existing source records by filename
    by_file: Dict[str, List[Dict]] = {}
    for rec in result.get("source_records", []):
        fname = rec.get("original_filename", "unknown")
        by_file.setdefault(fname, []).append(rec)

    # Also check entity-matching records from case_data
    entity_ids = set()
    for e in result.get("entities", []):
        eid = e.get("id", "")
        if eid:
            entity_ids.add(str(eid))

    if entity_ids and not by_file:
        # Build from case_data directly
        for tx in case_data.get("transactions", []):
            if str(tx.get("sender_id", "")) in entity_ids or str(tx.get("receiver_id", "")) in entity_ids:
                fname = tx.get("_source_file", "transactions.json")
                rec = _txn_to_source_record(tx)
                by_file.setdefault(fname, []).append(rec)

        for comm in case_data.get("communications", []):
            if str(comm.get("caller_id", "")) in entity_ids or str(comm.get("receiver_id", "")) in entity_ids:
                fname = comm.get("_source_file", "communications.json")
                rec = _comm_to_source_record(comm)
                by_file.setdefault(fname, []).append(rec)

        for v in case_data.get("vehicles", []):
            if str(v.get("registered_owner_id", "")) in entity_ids:
                fname = v.get("_source_file", "vehicles.json")
                by_file.setdefault(fname, []).append({
                    "evidence_id": f"ev_{v.get('vehicle_id', '')}",
                    "dataset_id": "vehicles",
                    "original_filename": fname,
                    "record_id": v.get("vehicle_id", ""),
                    "record_type": "vehicle",
                    "detail": f"{v.get('license_plate', '?')}",
                    "raw_fields": {k: v2 for k, v2 in v.items() if not k.startswith("_")},
                })

    reports = []
    for fname, records in by_file.items():
        reports.append({
            "dataset_id": records[0].get("dataset_id", "") if records else "",
            "original_filename": fname,
            "file_type": fname.split(".")[-1] if "." in fname else "json",
            "record_count": len(records),
            "relevant_records": records[:20],
        })

    return reports


def _build_timeline(case_data: Dict, entity_ids: List[str]) -> List[Dict]:
    """Build chronological timeline from case data."""
    events = []
    entity_set = set(str(eid) for eid in entity_ids) if entity_ids else None

    for tx in case_data.get("transactions", []):
        if tx.get("date"):
            if entity_set is None or str(tx.get("sender_id", "")) in entity_set or str(tx.get("receiver_id", "")) in entity_set:
                events.append({
                    "date": tx["date"],
                    "type": "transaction",
                    "title": f"Rs.{tx.get('amount', 0)} transfer",
                    "detail": f"{tx.get('sender_id', '?')} → {tx.get('receiver_id', '?')}",
                    "evidence_id": f"ev_{tx.get('tx_id', '')}",
                    "source_filename": tx.get("_source_file", ""),
                })

    for comm in case_data.get("communications", []):
        ts = comm.get("timestamp", "")
        date_str = str(ts).split("T")[0] if "T" in str(ts) else str(ts).split(" ")[0] if ts else ""
        if date_str:
            if entity_set is None or str(comm.get("caller_id", "")) in entity_set or str(comm.get("receiver_id", "")) in entity_set:
                events.append({
                    "date": date_str,
                    "type": "communication",
                    "title": f"Call ({comm.get('duration', comm.get('duration_seconds', '?'))}s)",
                    "detail": f"{comm.get('caller_id', '?')} → {comm.get('receiver_id', '?')}",
                    "evidence_id": f"ev_{comm.get('call_id', '')}",
                    "source_filename": comm.get("_source_file", ""),
                })

    events.sort(key=lambda x: x.get("date", ""))
    return events[:30]


def _build_entity_flow(result: Dict):
    """Build entity_flow nodes and edges for visualization from the retrieved evidence."""
    nodes_map: Dict[str, Dict] = {}
    edges_list: List[Dict] = []

    # Build nodes from entities
    for entity in result.get("entities", []):
        eid = entity.get("id", "")
        if eid and eid not in nodes_map:
            nodes_map[eid] = {
                "id": eid,
                "name": entity.get("name", "Unknown"),
                "type": entity.get("type", "Unknown"),
                "properties": entity.get("properties", {}),
                "metrics": entity.get("metrics", {}),
            }

    # Build edges from relationships
    seen_edges = set()
    for rel in result.get("relationships", []):
        sid = rel.get("source_id", "")
        tid = rel.get("target_id", "")
        rtype = rel.get("relationship_type", "CONNECTED")
        
        edge_key = f"{sid}_{tid}_{rtype}"
        if edge_key in seen_edges or not sid or not tid:
            continue
        seen_edges.add(edge_key)

        # Ensure source/target nodes exist
        if sid not in nodes_map:
            nodes_map[sid] = {
                "id": sid,
                "name": rel.get("source_name", sid),
                "type": rel.get("source_type", "Unknown"),
            }
        if tid not in nodes_map:
            nodes_map[tid] = {
                "id": tid,
                "name": rel.get("target_name", tid),
                "type": rel.get("target_type", "Unknown"),
            }

        edges_list.append({
            "id": rel.get("id", edge_key),
            "source_id": sid,
            "target_id": tid,
            "source_name": rel.get("source_name", nodes_map.get(sid, {}).get("name", "")),
            "target_name": rel.get("target_name", nodes_map.get(tid, {}).get("name", "")),
            "source_type": rel.get("source_type", nodes_map.get(sid, {}).get("type", "")),
            "target_type": rel.get("target_type", nodes_map.get(tid, {}).get("type", "")),
            "relationship_type": rtype,
            "label": rtype.replace("_", " "),
            "properties": rel.get("properties", {}),
            "direction": rel.get("direction", "outgoing"),
        })

    # Build edges from paths
    for path in result.get("paths", []):
        if isinstance(path, dict) and "nodes" in path:
            nodes = path["nodes"]
            edges = path.get("edges", [])
            for i, node in enumerate(nodes):
                nid = node.get("id", "")
                if nid and nid not in nodes_map:
                    nodes_map[nid] = {
                        "id": nid,
                        "name": node.get("name", "Unknown"),
                        "type": node.get("label", "Unknown"),
                    }
                if i < len(edges):
                    edge = edges[i]
                    next_node = nodes[i + 1] if i + 1 < len(nodes) else None
                    if next_node:
                        ek = f"{nid}_{next_node.get('id', '')}_{edge.get('type', '')}"
                        if ek not in seen_edges:
                            seen_edges.add(ek)
                            edges_list.append({
                                "id": f"path_{ek}",
                                "source_id": nid,
                                "target_id": next_node.get("id", ""),
                                "source_name": node.get("name", ""),
                                "target_name": next_node.get("name", ""),
                                "relationship_type": edge.get("type", "CONNECTED"),
                                "label": edge.get("type", "CONNECTED").replace("_", " "),
                                "properties": edge.get("properties", {}),
                            })

    result["entity_flow_nodes"] = list(nodes_map.values())
    result["entity_flow_edges"] = edges_list
