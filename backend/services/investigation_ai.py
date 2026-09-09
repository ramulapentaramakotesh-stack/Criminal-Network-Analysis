"""
Investigation AI Service — Orchestrates the LE-PaaS investigation pipeline.

Pipeline:
  1. Query Planner (Intent + Entity Resolution)
  2. Evidence Engine (Deterministic Neo4j + Source retrieval)
  3. LLM Interpretation (Groq analyzes the structured evidence)
  4. InvestigationResult Builder
"""
import json
import time
import logging
import os
from typing import Dict, Any, List

from openai import OpenAI

from services import query_planner
from services import evidence_engine
from services.conversation_memory import ConversationMemory
from models.investigation_result import (
    InvestigationResult, QueryPlan, EntityNode, RelationshipEdge, 
    SourceRecord, SourceReport, Lead, AnalyticsResult, TimelineEvent, 
    EntityFlow, ConfidenceScore, ProcessingStage
)

logger = logging.getLogger("investigation_ai")


def get_llm_client():
    """Create the LLM client strictly from env vars."""
    groq_key = os.getenv("GROQ_API_KEY")
    
    fallback_models = [
        "groq/compound",
        "openai/gpt-oss-120b",
        "qwen/qwen3.8-27b"
    ]
    groq_model = os.getenv("GROQ_MODEL", fallback_models[0])

    if groq_key:
        return OpenAI(
            api_key=groq_key,
            base_url="https://api.groq.com/openai/v1"
        ), groq_model
    return None, None


ANALYSIS_PROMPT = """You are the LE-PaaS Investigation Intelligence Assistant.

You analyze authorized investigation data supplied by the Evidence Engine.
The Evidence Engine deterministically retrieves facts from Neo4j and source datasets.
Your job is to interpret this evidence and provide a structured answer.

CRITICAL RULES:
1. You must NEVER invent an entity, relationship, transaction, communication, or timestamp.
2. You must NEVER determine guilt or label anyone a criminal (use terms like "Investigative Lead", "Potential Connection", "Critical Bridge Entity").
3. Every factual claim must be supported by the supplied evidence.
4. When evidence is insufficient, explicitly say so.
5. NEVER say "need more steps" or "I cannot process this".

Respond ONLY with valid JSON in this exact structure (no markdown):
{
  "summary": "Concise natural language summary of the answer. Use the context history to frame the response.",
  "key_findings": ["Finding 1", "Finding 2"],
  "leads": [
    {
      "title": "Lead title",
      "entities": ["Entity 1", "Entity 2"],
      "reason": "Why this is a lead based on evidence.",
      "priority": "high",
      "supporting_records": ["Record ID 1", "Record ID 2"],
      "caveat": "Requires investigator verification."
    }
  ],
  "recommendations": ["Suggest what to look into next"]
}"""


def answer_investigation_question(
    driver,
    case_id: str,
    user_id: str,
    question: str,
    case_data: dict,
    conversation_history: list = None
) -> InvestigationResult:
    """
    The main investigation pipeline. Guaranteed to return a structured InvestigationResult.
    """
    start_time = time.time()
    
    # Initialize the result object with pending stages
    result = InvestigationResult(
        query=question,
        processing_stages=[
            ProcessingStage(name="Query Planning", status="active"),
            ProcessingStage(name="Evidence Retrieval", status="pending"),
            ProcessingStage(name="AI Interpretation", status="pending")
        ]
    )

    client, model = get_llm_client()
    if not client:
        result.status = "error"
        result.answer = "AI Engine is offline. No API key configured."
        return result

    # ── Step 1: QUERY PLANNER ──
    try:
        ConversationMemory.add_user_turn(case_id, user_id, question)
        plan_dict = query_planner.plan_query(client, model, driver, case_id, user_id, question, conversation_history)
        result.query_plan = QueryPlan(**plan_dict)
        result.processing_stages[0].status = "complete"
    except Exception as e:
        logger.error(f"Query planning failed: {e}")
        result.processing_stages[0].status = "error"
        result.processing_stages[0].detail = str(e)
        plan_dict = {"intent": "GENERAL_INVESTIGATION", "resolved_entities": []}

    # ── Step 2: EVIDENCE ENGINE ──
    result.processing_stages[1].status = "active"
    try:
        evidence_bundle = evidence_engine.retrieve_evidence(driver, case_id, plan_dict, case_data)
        _populate_result_from_evidence(result, evidence_bundle)
        result.processing_stages[1].status = "complete"
    except Exception as e:
        logger.error(f"Evidence retrieval failed: {e}")
        result.processing_stages[1].status = "error"
        result.processing_stages[1].detail = str(e)
        evidence_bundle = {}

    # ── Step 3: AI INTERPRETATION ──
    result.processing_stages[2].status = "active"
    try:
        ai_response = _analyze_evidence(client, model, question, evidence_bundle, case_id, user_id, conversation_history)
        result.answer = ai_response.get("summary", "Analysis completed.")
        result.key_findings = ai_response.get("key_findings", [])
        result.recommendations = ai_response.get("recommendations", [])
        
        # Merge LLM leads with deterministic fallback leads
        llm_leads = ai_response.get("leads", [])
        if llm_leads:
            for ll_dict in llm_leads:
                result.leads.append(Lead(
                    lead_id=f"lead_{len(result.leads)}",
                    title=ll_dict.get("title", "Investigative Lead"),
                    priority=ll_dict.get("priority", "medium"),
                    entities=ll_dict.get("entities", []),
                    reason=ll_dict.get("reason", ""),
                    supporting_records=ll_dict.get("supporting_records", []),
                    caveats=[ll_dict.get("caveat", "Requires verification.")]
                ))
        elif result.query_plan.intent != "GENERAL_INVESTIGATION":
             _add_fallback_leads(result, evidence_bundle)

        result.processing_stages[2].status = "complete"
    except Exception as e:
        logger.error(f"AI Interpretation failed: {e}")
        result.processing_stages[2].status = "error"
        result.processing_stages[2].detail = str(e)
        result.answer = "Evidence retrieved, but AI interpretation failed. See evidence graph."
        _add_fallback_leads(result, evidence_bundle)

    # Calculate Confidence
    result.confidence = _compute_confidence(result)
    
    # Global Caveats
    result.caveats = [
        "This is an investigative lead, not a determination of criminal activity.",
        "The underlying records should be independently verified by an authorized investigator.",
        "AI-generated interpretations are based on observed data patterns and graph topology."
    ]

    result.elapsed_seconds = round(time.time() - start_time, 2)
    
    # Save to conversation memory
    ConversationMemory.add_assistant_turn(case_id, user_id, result.answer, result.model_dump())

    return result


def _populate_result_from_evidence(result: InvestigationResult, evidence: dict):
    """Populate the InvestigationResult model from the evidence engine's raw dict."""
    for e in evidence.get("entities", []):
        result.entities.append(EntityNode(**e))
        
    for r in evidence.get("relationships", []):
        result.relationships.append(RelationshipEdge(**r))
        
    for sr in evidence.get("source_records", []):
        result.evidence.append(SourceRecord(**sr))
        
    for srep in evidence.get("source_reports", []):
        result.source_reports.append(SourceReport(**srep))
        
    if evidence.get("analytics"):
        result.analytics = AnalyticsResult(**evidence["analytics"])
        
    for t in evidence.get("timeline", []):
        result.timeline.append(TimelineEvent(**t))
        
    # Flow
    nodes = [EntityNode(**n) for n in evidence.get("entity_flow_nodes", [])]
    edges = [RelationshipEdge(**e) for e in evidence.get("entity_flow_edges", [])]
    result.entity_flow = EntityFlow(nodes=nodes, edges=edges)


def _add_fallback_leads(result: InvestigationResult, evidence: dict):
    """Deterministically generate leads if LLM fails."""
    analytics = evidence.get("analytics", {})
    if analytics:
        be = analytics.get("bridge_entity")
        if be:
            result.leads.append(Lead(
                lead_id="fallback_bridge",
                title="Critical Bridge Entity Detected",
                entities=[be.get("name", "Unknown")],
                reason=f"Acts as a primary bridge between separated network clusters (Betweenness: {be.get('betweenness', 0)}).",
                priority="high"
            ))


def _analyze_evidence(
    client, model: str, question: str,
    evidence_bundle: Dict, case_id: str,
    user_id: str,
    conversation_history: list = None
) -> Dict:
    """Send evidence bundle to LLM for analysis."""
    # Build context from evidence bundle
    context_parts = [f"INVESTIGATION: {case_id}\n"]
    
    # Include entities, relationships, txns, comms
    entities = evidence_bundle.get("entities", [])
    if entities:
        context_parts.append("ENTITIES:")
        for e in entities[:10]:
            context_parts.append(f"  - {e.get('name', '?')} [{e.get('type', '?')}] ID:{e.get('id', '?')}")
            
    rels = evidence_bundle.get("relationships", [])
    if rels:
        context_parts.append("RELATIONSHIPS:")
        for r in rels[:20]:
            context_parts.append(f"  - {r.get('source_name', '?')} --{r.get('relationship_type', '?')}--> {r.get('target_name', '?')}")

    records = evidence_bundle.get("source_records", [])
    if records:
        context_parts.append("EVIDENCE RECORDS:")
        for r in records[:20]:
            context_parts.append(f"  - {r.get('record_type', 'record').upper()} ({r.get('record_id', '?')}): {r.get('detail', '?')} on {r.get('date', '?')}")

    evidence_context = "\n".join(context_parts)
    
    messages = [{"role": "system", "content": ANALYSIS_PROMPT}]
    
    # Prepend frontend-provided conversation history
    if conversation_history:
        for msg in conversation_history:
            role = "assistant" if msg.get("role") == "assistant" else "user"
            messages.append({"role": role, "content": msg.get("content", "")[:500]})
    else:
        # Fallback to server-side memory if no history provided
        history = ConversationMemory.get_conversation_summary(case_id, user_id, max_turns=4)
        if history:
            for msg in history:
                role = "assistant" if msg.get("role") == "assistant" else "user"
                messages.append({"role": role, "content": msg.get("content", "")[:300]})
            
    messages.append({
        "role": "user",
        "content": f"INVESTIGATION EVIDENCE:\n{evidence_context}\n\nINVESTIGATOR QUESTION: {question}"
    })

    fallback_models = [
        "groq/compound",
        "openai/gpt-oss-120b",
        "qwen/qwen3.8-27b"
    ]
    models_to_try = [model] + [m for m in fallback_models if m != model]
    
    for m in models_to_try:
        try:
            response = client.chat.completions.create(
                model=m,
                messages=messages,
                temperature=0.3,
                max_tokens=800,
                response_format={"type": "json_object"}
            )
            raw = response.choices[0].message.content.strip()
            try:
                return json.loads(raw)
            except json.JSONDecodeError:
                return {"summary": raw, "key_findings": [], "leads": []}
        except Exception as e:
            logger.warning(f"Model {m} failed: {e}")
            continue
            
    raise Exception("All fallback models failed.")


def _compute_confidence(result: InvestigationResult) -> ConfidenceScore:
    """Compute confidence based on evidence strength."""
    score = 0.0
    factors = []
    
    if result.entities:
        score += 20
        factors.append("Entities identified in graph")
        
    if result.relationships:
        score += 20
        factors.append("Direct relationships found")
        
    if result.evidence:
        score += 30
        factors.append(f"{len(result.evidence)} source records support findings")
        
    if result.analytics.bridge_entity or result.analytics.most_connected:
        score += 20
        factors.append("Graph analytics provide structural support")
        
    if result.timeline:
        score += 10
        factors.append("Temporal correlation exists")
        
    return ConfidenceScore(
        score=min(score, 100) / 100.0,
        factors=factors,
        source_certainty="verified" if result.evidence else "unverified"
    )
