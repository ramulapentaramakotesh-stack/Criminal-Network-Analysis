"""
Query Planner Service — Transforms user questions into structured investigation plans.

The Query Planner is the brain of the pipeline. It:
  1. Uses the LLM ONLY for intent detection (lightweight classification)
  2. Uses EntityResolver for deterministic entity matching (NOT the LLM)
  3. Uses ConversationMemory for pronoun/reference resolution
  4. Produces a structured QueryPlan that drives the Evidence Query Engine

The LLM never touches the database. The Query Planner determines what to retrieve.
"""
import json
import logging
from typing import Dict, List, Any, Optional

from services.entity_resolver import EntityResolver
from services.conversation_memory import ConversationMemory

logger = logging.getLogger("query_planner")

# All supported investigation intents
INTENTS = [
    "CASE_SUMMARY",
    "ENTITY_LOOKUP",
    "ENTITY_NETWORK",
    "ENTITY_PROFILE",
    "RELATIONSHIP_LOOKUP",
    "SHORTEST_PATH",
    "MULTI_HOP_CONNECTION",
    "NEXT_LEAD",
    "SUSPICIOUS_PATTERN",
    "COMMUNICATION_ANALYSIS",
    "TRANSACTION_ANALYSIS",
    "VEHICLE_ANALYSIS",
    "LOCATION_ANALYSIS",
    "CROSS_DATASET_LINK",
    "TIMELINE_ANALYSIS",
    "COMMUNITY_ANALYSIS",
    "CENTRALITY_ANALYSIS",
    "EVIDENCE_REQUEST",
    "SOURCE_REPORT_REQUEST",
    "FULL_NETWORK_ANALYSIS",
    "GENERAL_INVESTIGATION",
]

CLASSIFY_SYSTEM_PROMPT = """You are a question classifier for a law enforcement investigation system.

Given the user's question about an investigation, classify it into one of these intents:
- CASE_SUMMARY: Overview of the case, dataset summary, "what is this case about"
- ENTITY_LOOKUP: Looking up a specific person, vehicle, or entity by name
- ENTITY_NETWORK: Show the network/connections of a specific entity
- ENTITY_PROFILE: Detailed profile of a specific entity  
- RELATIONSHIP_LOOKUP: How two specific entities are connected
- SHORTEST_PATH: Finding paths between two entities
- NEXT_LEAD: "What should I investigate next", strongest lead, next steps
- SUSPICIOUS_PATTERN: Unusual patterns, anomalies, outliers
- COMMUNICATION_ANALYSIS: Communication patterns, call records, who called whom
- TRANSACTION_ANALYSIS: Financial transaction patterns, money flows
- VEHICLE_ANALYSIS: Vehicle ownership, movement, connections
- TIMELINE_ANALYSIS: Chronological events, temporal patterns
- COMMUNITY_ANALYSIS: Detecting clusters/communities in the network
- CENTRALITY_ANALYSIS: Most important/central/connected entities, bridges
- EVIDENCE_REQUEST: "Show me the evidence", "what proves this"
- SOURCE_REPORT_REQUEST: "Show me the source", "which dataset", "source records"
- FULL_NETWORK_ANALYSIS: Complete network overview, all entities
- GENERAL_INVESTIGATION: General questions about the case

Also extract any entity names mentioned in the question. Be thorough — extract ALL names, IDs, vehicle plates.

Respond ONLY with valid JSON (no markdown):
{
    "intent": "INTENT_TYPE",
    "entities": ["entity name 1", "entity name 2"],
    "requires_analytics": false
}"""


def plan_query(
    client,
    model: str,
    driver,
    case_id: str,
    user_id: str,
    question: str,
    conversation_history: list = None
) -> Dict[str, Any]:
    """
    Transform a user question into a structured QueryPlan.
    
    This is the entry point for the investigation pipeline.
    """
    # Step 1: Resolve conversation references (pronouns, "those calls", etc.)
    conv_refs = ConversationMemory.resolve_references(case_id, user_id, question)
    resolved_from_context = conv_refs.get("resolved_entities", {})
    resolved_references = conv_refs.get("resolved_references", {})
    context_summary = conv_refs.get("context_summary", "")

    # Step 2: Use LLM for intent classification + entity name extraction
    # Prefer frontend conversation history if provided, fallback to server-side
    if conversation_history:
        formatted_history = []
        for msg in conversation_history:
            role = "assistant" if msg.get("role") == "assistant" else "user"
            formatted_history.append({"role": role, "content": msg.get("content", "")[:300], "timestamp": ""})
        history_to_use = formatted_history
    else:
        history_to_use = ConversationMemory.get_conversation_summary(case_id, user_id)
        
    classification = _classify_question(client, model, question, history_to_use, context_summary)
    
    intent = classification.get("intent", "GENERAL_INVESTIGATION")
    raw_entity_names = classification.get("entities", [])
    requires_analytics = classification.get("requires_analytics", False)

    # Step 3: Resolve entities using EntityResolver (NOT the LLM)
    resolved_entities = []
    
    # First, add entities resolved from conversation context (pronouns)
    for pronoun, entity_info in resolved_from_context.items():
        resolved_entities.append(entity_info)
        logger.info(f"Resolved '{pronoun}' → {entity_info['canonical_name']} (contextual)")

    # Then resolve entity names extracted by LLM classification
    seen_ids = {e["entity_id"] for e in resolved_entities}
    for name in raw_entity_names:
        if not name or len(name) < 2:
            continue
        matches = EntityResolver.resolve(driver, case_id, name, top_k=3, min_confidence=0.5)
        for match in matches:
            if match["entity_id"] not in seen_ids:
                resolved_entities.append(match)
                seen_ids.add(match["entity_id"])
                logger.info(f"Resolved '{name}' → {match['canonical_name']} ({match['match_type']}, {match['confidence']})")
                break  # Take best match per extracted name

    # Step 4: Determine analytics requirement
    analytics_intents = {
        "NEXT_LEAD", "SUSPICIOUS_PATTERN", "COMMUNITY_ANALYSIS", 
        "CENTRALITY_ANALYSIS", "FULL_NETWORK_ANALYSIS", "CASE_SUMMARY"
    }
    include_analytics = intent in analytics_intents or requires_analytics

    # Step 5: Determine relationship depth
    depth_map = {
        "ENTITY_LOOKUP": 1,
        "ENTITY_PROFILE": 1,
        "ENTITY_NETWORK": 2,
        "RELATIONSHIP_LOOKUP": 1,
        "SHORTEST_PATH": 6,
        "MULTI_HOP_CONNECTION": 3,
        "COMMUNICATION_ANALYSIS": 1,
        "TRANSACTION_ANALYSIS": 1,
    }
    depth = depth_map.get(intent, 2)

    # Step 6: Build the query plan
    # Only include evidence if it's a specific investigation intent, or if we resolved entities.
    # We do not want to dump random evidence for generic chatbot questions.
    is_general_no_entity = (intent == "GENERAL_INVESTIGATION" and not resolved_entities)
    
    query_plan = {
        "intent": intent,
        "raw_question": question,
        "resolved_entities": resolved_entities,
        "relationship_depth": depth,
        "include_evidence": not is_general_no_entity,
        "include_analytics": include_analytics,
        "include_source_reports": not is_general_no_entity,
        "include_timeline": intent in ("TIMELINE_ANALYSIS", "CASE_SUMMARY", "NEXT_LEAD"),
        "conversation_references": {k: v.get("entity_id", "") for k, v in resolved_from_context.items()},
        "resolved_references": resolved_references,
        "context_summary": context_summary,
    }

    logger.info(f"QueryPlan: intent={intent}, entities={[e['canonical_name'] for e in resolved_entities]}, analytics={include_analytics}, evidence={not is_general_no_entity}")
    return query_plan


def _classify_question(
    client, model: str, question: str, 
    conversation_history: List[Dict], 
    context_summary: str
) -> Dict[str, Any]:
    """Use LLM for lightweight intent classification + entity extraction."""
    
    fallback_models = [
        "groq/compound",
        "openai/gpt-oss-120b",
        "qwen/qwen3.8-27b"
    ]
    models_to_try = [model] + [m for m in fallback_models if m != model]

    messages = [{"role": "system", "content": CLASSIFY_SYSTEM_PROMPT}]
    
    # Add conversation context
    if context_summary:
        messages.append({"role": "system", "content": f"CONTEXT: {context_summary}"})
    
    if conversation_history:
        for msg in conversation_history[-4:]:
            role = "assistant" if msg.get("role") == "assistant" else "user"
            messages.append({"role": role, "content": msg.get("content", "")[:300]})
    
    messages.append({"role": "user", "content": question})

    for m in models_to_try:
        try:
            response = client.chat.completions.create(
                model=m,
                messages=messages,
                temperature=0,
                max_tokens=200,
            )
            raw = response.choices[0].message.content.strip()
            raw = raw.replace("```json", "").replace("```", "").strip()
            
            start = raw.find("{")
            end = raw.rfind("}") + 1
            if start != -1 and end > start:
                return json.loads(raw[start:end])
        except Exception as e:
            logger.warning(f"Classification with {m} failed: {e}")
            continue

    # Fallback: try to detect intent from keywords
    return _keyword_classify(question)


def _keyword_classify(question: str) -> Dict[str, Any]:
    """Fallback keyword-based classification when LLM is unavailable."""
    q = question.lower()
    
    if any(w in q for w in ["summary", "overview", "about this case", "what is this"]):
        return {"intent": "CASE_SUMMARY", "entities": [], "requires_analytics": True}
    if any(w in q for w in ["next lead", "strongest lead", "investigate next", "what should"]):
        return {"intent": "NEXT_LEAD", "entities": [], "requires_analytics": True}
    if any(w in q for w in ["network", "connections", "connected to"]):
        return {"intent": "ENTITY_NETWORK", "entities": [], "requires_analytics": False}
    if any(w in q for w in ["community", "cluster", "group"]):
        return {"intent": "COMMUNITY_ANALYSIS", "entities": [], "requires_analytics": True}
    if any(w in q for w in ["central", "important", "bridge", "betweenness"]):
        return {"intent": "CENTRALITY_ANALYSIS", "entities": [], "requires_analytics": True}
    if any(w in q for w in ["call", "communication", "phone"]):
        return {"intent": "COMMUNICATION_ANALYSIS", "entities": [], "requires_analytics": False}
    if any(w in q for w in ["transaction", "transfer", "money", "financial"]):
        return {"intent": "TRANSACTION_ANALYSIS", "entities": [], "requires_analytics": False}
    if any(w in q for w in ["vehicle", "car", "plate"]):
        return {"intent": "VEHICLE_ANALYSIS", "entities": [], "requires_analytics": False}
    if any(w in q for w in ["timeline", "chronolog", "when"]):
        return {"intent": "TIMELINE_ANALYSIS", "entities": [], "requires_analytics": False}
    if any(w in q for w in ["evidence", "prove", "proof"]):
        return {"intent": "EVIDENCE_REQUEST", "entities": [], "requires_analytics": False}
    if any(w in q for w in ["source", "dataset", "file", "report"]):
        return {"intent": "SOURCE_REPORT_REQUEST", "entities": [], "requires_analytics": False}
    if any(w in q for w in ["path", "how is", "connected"]):
        return {"intent": "SHORTEST_PATH", "entities": [], "requires_analytics": False}
    if any(w in q for w in ["who is", "tell me about", "profile"]):
        return {"intent": "ENTITY_LOOKUP", "entities": [], "requires_analytics": False}
    
    return {"intent": "GENERAL_INVESTIGATION", "entities": [], "requires_analytics": False}
