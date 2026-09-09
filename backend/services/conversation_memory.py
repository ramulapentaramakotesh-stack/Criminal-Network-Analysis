"""
Conversation Memory Service — Structured investigation context for LE-PaaS.

Maintains server-side structured conversation state so the system understands:
- "her" → Lakshmi Narayan (from last response)
- "those calls" → communication records from the active lead
- "the vehicle" → vehicle referenced in previous result

This is NOT just sending raw chat text to Groq.
This is structured state tracking.
"""
import re
import logging
from typing import Dict, List, Any, Optional, Tuple
from collections import OrderedDict

logger = logging.getLogger("conversation_memory")


class ConversationMemory:
    """Server-side structured conversation state per (case_id, user_id)."""

    # In-memory store: (case_id, user_id) -> ConversationState
    _store: Dict[Tuple[str, str], Dict[str, Any]] = {}

    # Pronouns and references we can resolve
    PRONOUN_MAP = {
        # Male pronouns
        "he": "last_person_male",
        "him": "last_person_male",
        "his": "last_person_male",
        # Female pronouns
        "she": "last_person_female",
        "her": "last_person_female",
        "hers": "last_person_female",
        # Gender-neutral (resolve to last mentioned person)
        "they": "last_person",
        "them": "last_person",
        "their": "last_person",
        "this person": "last_person",
        "that person": "last_person",
        "the person": "last_person",
        "this entity": "last_person",
        "that entity": "last_person",
    }

    REFERENCE_PATTERNS = [
        # Vehicle references
        (r"\b(?:the|that|this)\s+vehicle\b", "last_vehicle"),
        (r"\b(?:the|that|this)\s+car\b", "last_vehicle"),
        # Communication references
        (r"\b(?:those|the|these)\s+calls?\b", "last_communications"),
        (r"\b(?:those|the|these)\s+communications?\b", "last_communications"),
        # Transaction references
        (r"\b(?:those|the|these)\s+transactions?\b", "last_transactions"),
        (r"\b(?:those|the|these)\s+transfers?\b", "last_transactions"),
        (r"\b(?:the|that)\s+money\b", "last_transactions"),
        # Case references
        (r"\b(?:the|that|this)\s+case\b", "last_case"),
        # Lead references
        (r"\b(?:the|that|this)\s+lead\b", "last_lead"),
        # Evidence references
        (r"\b(?:the|that)\s+evidence\b", "last_evidence"),
        (r"\b(?:the|that)\s+source\b", "last_source_report"),
        (r"\b(?:the|that)\s+report\b", "last_source_report"),
        (r"\b(?:the|that)\s+dataset\b", "last_source_report"),
    ]

    @classmethod
    def _key(cls, case_id: str, user_id: str) -> Tuple[str, str]:
        return (case_id, user_id)

    @classmethod
    def get_state(cls, case_id: str, user_id: str) -> Dict[str, Any]:
        """Get or create conversation state."""
        key = cls._key(case_id, user_id)
        if key not in cls._store:
            cls._store[key] = {
                "investigation_id": case_id,
                "user_id": user_id,
                "turns": [],  # List of {role, content, timestamp}
                "active_entities": {},  # entity_id -> {name, type}
                "last_person": None,  # entity_id
                "last_person_male": None,
                "last_person_female": None,
                "last_vehicle": None,
                "last_case": None,
                "last_lead": None,
                "last_communications": [],  # List of call_ids
                "last_transactions": [],  # List of tx_ids
                "last_evidence": [],  # List of evidence_ids
                "last_source_report": None,  # filename
                "last_entity_ids": [],  # Recently mentioned entity IDs
                "last_result_entities": [],  # Entity IDs from last response
            }
        return cls._store[key]

    @classmethod
    def add_user_turn(cls, case_id: str, user_id: str, question: str):
        """Record a user question."""
        state = cls.get_state(case_id, user_id)
        state["turns"].append({
            "role": "user",
            "content": question,
        })
        # Keep last 20 turns
        if len(state["turns"]) > 20:
            state["turns"] = state["turns"][-20:]

    @classmethod
    def add_assistant_turn(cls, case_id: str, user_id: str, answer: str, result: Dict[str, Any] = None):
        """Record an assistant response and update context from the result."""
        state = cls.get_state(case_id, user_id)
        state["turns"].append({
            "role": "assistant",
            "content": answer[:500] if answer else "",
        })

        if not result:
            return

        # Update entity context from the result
        entities = result.get("entities", [])
        entity_ids = []
        for e in entities:
            if isinstance(e, dict):
                eid = e.get("id", "")
                ename = e.get("name", "")
                etype = e.get("type", "Unknown")
                if eid and ename:
                    state["active_entities"][eid] = {"name": ename, "type": etype}
                    entity_ids.append(eid)
                    
                    # Track last person (try to determine gender from name/context)
                    if etype == "Person":
                        state["last_person"] = eid
                        # Simple heuristic: we don't know gender, so set both
                        # The pronoun resolver will check question context
                        state["last_person_male"] = eid
                        state["last_person_female"] = eid

                    elif etype == "Vehicle":
                        state["last_vehicle"] = eid
                    elif etype == "Case":
                        state["last_case"] = eid

        state["last_result_entities"] = entity_ids[:10]
        state["last_entity_ids"] = entity_ids[:10]

        # Update communications context
        comms = []
        for rel in result.get("relationships", []):
            if isinstance(rel, dict) and rel.get("relationship_type") == "CALLED":
                cid = rel.get("properties", {}).get("call_id", "")
                if cid:
                    comms.append(cid)
        if comms:
            state["last_communications"] = comms

        # Update transactions context
        txns = []
        for rel in result.get("relationships", []):
            if isinstance(rel, dict) and rel.get("relationship_type") == "TRANSFERRED_MONEY":
                tid = rel.get("properties", {}).get("tx_id", "")
                if tid:
                    txns.append(tid)
        if txns:
            state["last_transactions"] = txns

        # Update lead context
        leads = result.get("leads", [])
        if leads and isinstance(leads[0], dict):
            state["last_lead"] = leads[0]

        # Update source reports
        source_reports = result.get("source_reports", [])
        if source_reports and isinstance(source_reports[0], dict):
            state["last_source_report"] = source_reports[0].get("original_filename", "")

        # Update evidence
        evidence = result.get("evidence", [])
        ev_ids = [e.get("evidence_id", "") for e in evidence if isinstance(e, dict) and e.get("evidence_id")]
        if ev_ids:
            state["last_evidence"] = ev_ids[:20]

    @classmethod
    def resolve_references(cls, case_id: str, user_id: str, question: str) -> Dict[str, Any]:
        """
        Resolve pronouns and contextual references in the question.
        
        Returns:
        {
            "resolved_entities": {"her": "P018"},
            "resolved_references": {"those calls": ["CALL-001", "CALL-002"]},
            "context_summary": "Previous context: Lakshmi Narayan (P018)..."
        }
        """
        state = cls.get_state(case_id, user_id)
        resolved_entities = {}
        resolved_references = {}
        q_lower = question.lower().strip()

        # Check pronouns
        for pronoun, state_key in cls.PRONOUN_MAP.items():
            # Use word boundary matching
            pattern = r'\b' + re.escape(pronoun) + r'\b'
            if re.search(pattern, q_lower):
                entity_id = state.get(state_key)
                if entity_id and entity_id in state.get("active_entities", {}):
                    entity_info = state["active_entities"][entity_id]
                    resolved_entities[pronoun] = {
                        "entity_id": entity_id,
                        "canonical_name": entity_info["name"],
                        "entity_type": entity_info["type"],
                        "match_type": "contextual",
                        "confidence": 0.9,
                    }

        # Check reference patterns
        for pattern, state_key in cls.REFERENCE_PATTERNS:
            if re.search(pattern, q_lower):
                value = state.get(state_key)
                if value:
                    resolved_references[state_key] = value

        # Build context summary
        context_parts = []
        if state.get("last_entity_ids"):
            for eid in state["last_entity_ids"][:3]:
                info = state.get("active_entities", {}).get(eid)
                if info:
                    context_parts.append(f"{info['name']} ({info['type']}, ID: {eid})")
        
        context_summary = ""
        if context_parts:
            context_summary = "Previous context: " + ", ".join(context_parts)

        return {
            "resolved_entities": resolved_entities,
            "resolved_references": resolved_references,
            "context_summary": context_summary,
        }

    @classmethod
    def get_conversation_summary(cls, case_id: str, user_id: str, max_turns: int = 6) -> List[Dict[str, str]]:
        """Get recent conversation turns for LLM context."""
        state = cls.get_state(case_id, user_id)
        return state.get("turns", [])[-max_turns:]

    @classmethod
    def clear(cls, case_id: str, user_id: str):
        """Clear conversation state."""
        key = cls._key(case_id, user_id)
        cls._store.pop(key, None)
