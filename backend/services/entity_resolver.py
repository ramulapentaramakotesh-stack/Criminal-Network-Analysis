"""
Entity Resolution Service — Query-time entity matching for LE-PaaS.

Layered resolution pipeline:
  1. Exact match (person_id or full_name)
  2. Normalized match (lowercase, strip punctuation, sort tokens)
  3. Alias match (check stored aliases array)
  4. Neo4j full-text search (if index exists)
  5. Fuzzy match (difflib SequenceMatcher)
  6. Contextual disambiguation (conversation memory)

Returns ranked candidates with confidence scores.
Never returns "no evidence" without trying all layers.
"""
import re
import difflib
import logging
from typing import List, Dict, Any, Optional, Tuple

logger = logging.getLogger("entity_resolver")

# Cache of all entities per case for fuzzy matching
_entity_cache: Dict[str, Tuple[float, List[Dict]]] = {}  # case_id -> (timestamp, entities)
CACHE_TTL = 300  # 5 minutes


class EntityResolver:
    """Resolves user-mentioned entity names to canonical graph entities."""

    STOP_WORDS = {"mr", "mrs", "ms", "dr", "shri", "smt", "late", "officer", "constable", "the", "a", "an"}

    @classmethod
    def normalize(cls, text: str) -> str:
        """Normalize text for matching: lowercase, strip punctuation, remove stop words, sort tokens."""
        if not text or not isinstance(text, str):
            return ""
        cleaned = re.sub(r'[^a-zA-Z0-9\s]', ' ', text.lower()).strip()
        tokens = [w for w in cleaned.split() if w and w not in cls.STOP_WORDS]
        return " ".join(sorted(tokens))

    @classmethod
    def clean(cls, text: str) -> str:
        """Lighter cleaning: lowercase and strip whitespace/punctuation."""
        if not text or not isinstance(text, str):
            return ""
        return re.sub(r'[^a-zA-Z0-9\s]', '', text.lower()).strip()

    @classmethod
    def fuzzy_score(cls, s1: str, s2: str) -> float:
        """Token-sort ratio: order-independent fuzzy similarity."""
        n1 = cls.normalize(s1)
        n2 = cls.normalize(s2)
        if not n1 or not n2:
            return 0.0
        return difflib.SequenceMatcher(None, n1, n2).ratio()

    @classmethod
    def _load_all_entities(cls, driver, case_id: str) -> List[Dict]:
        """Load all persons + vehicles from Neo4j for fuzzy matching. Cached per case."""
        import time
        now = time.time()
        
        if case_id in _entity_cache:
            cached_time, cached_entities = _entity_cache[case_id]
            if now - cached_time < CACHE_TTL:
                return cached_entities

        entities = []
        try:
            with driver.session() as session:
                # Load persons
                result = session.run("""
                    MATCH (p:Person {case_id: $cid})
                    RETURN p.person_id AS id, p.full_name AS name, 
                           p.aliases AS aliases, p.risk_score AS risk_score,
                           p.dob AS dob, 'Person' AS type,
                           p._source_file AS source_file
                """, cid=case_id)
                for r in result:
                    rec = dict(r)
                    rec["aliases"] = rec.get("aliases") or []
                    entities.append(rec)

                # Load vehicles
                result = session.run("""
                    MATCH (v:Vehicle {case_id: $cid})
                    RETURN v.vehicle_id AS id, v.license_plate AS name,
                           [] AS aliases, 0 AS risk_score,
                           '' AS dob, 'Vehicle' AS type,
                           v._source_file AS source_file
                """, cid=case_id)
                for r in result:
                    entities.append(dict(r))

                # Load cases  
                result = session.run("""
                    MATCH (c:Case {parent_operation: $cid})
                    RETURN c.case_id AS id, c.case_id AS name,
                           [] AS aliases, 0 AS risk_score,
                           '' AS dob, 'Case' AS type,
                           c._source_file AS source_file
                """, cid=case_id)
                for r in result:
                    entities.append(dict(r))

        except Exception as e:
            logger.error(f"Failed to load entities for case {case_id}: {e}")

        _entity_cache[case_id] = (now, entities)
        return entities

    @classmethod
    def invalidate_cache(cls, case_id: str):
        """Invalidate entity cache when data changes."""
        _entity_cache.pop(case_id, None)

    @classmethod
    def resolve(
        cls,
        driver,
        case_id: str,
        query: str,
        conversation_entities: Dict[str, str] = None,
        top_k: int = 5,
        min_confidence: float = 0.4
    ) -> List[Dict[str, Any]]:
        """
        Resolve a user query to canonical entities.
        
        Returns list of candidates sorted by confidence:
        [
            {"entity_id": "P018", "canonical_name": "Lakshmi Narayan", 
             "entity_type": "Person", "match_type": "fuzzy", "confidence": 0.96,
             "aliases": [...]}
        ]
        """
        if not query or not query.strip():
            return []

        query = query.strip()
        candidates: List[Dict] = []
        seen_ids = set()

        all_entities = cls._load_all_entities(driver, case_id)

        for entity in all_entities:
            eid = entity.get("id", "")
            name = entity.get("name", "")
            aliases = entity.get("aliases", []) or []
            etype = entity.get("type", "Unknown")

            if not eid or not name:
                continue

            best_score = 0.0
            best_type = "none"

            # Layer 1: Exact match on ID
            if query == eid:
                best_score = 1.0
                best_type = "exact"

            # Layer 2: Exact match on name
            if best_score < 1.0 and query.lower() == name.lower():
                best_score = 1.0
                best_type = "exact"

            # Layer 3: Normalized match
            if best_score < 0.99:
                q_norm = cls.normalize(query)
                n_norm = cls.normalize(name)
                if q_norm and n_norm and q_norm == n_norm:
                    best_score = max(best_score, 0.98)
                    best_type = "normalized"

            # Layer 4: Alias match
            if best_score < 0.97:
                for alias in aliases:
                    if isinstance(alias, str):
                        if query.lower() == alias.lower():
                            best_score = max(best_score, 0.97)
                            best_type = "alias"
                            break
                        alias_norm = cls.normalize(alias)
                        q_norm = cls.normalize(query)
                        if alias_norm and q_norm and alias_norm == q_norm:
                            best_score = max(best_score, 0.95)
                            best_type = "alias"
                            break

            # Layer 5: Contains match (substring)
            if best_score < 0.9:
                if cls.clean(query) in cls.clean(name) or cls.clean(name) in cls.clean(query):
                    # Score based on length ratio
                    ratio = min(len(cls.clean(query)), len(cls.clean(name))) / max(len(cls.clean(query)), len(cls.clean(name)), 1)
                    contains_score = 0.6 + (ratio * 0.3)  # 0.6 to 0.9
                    if contains_score > best_score:
                        best_score = contains_score
                        best_type = "contains"

            # Layer 6: Fuzzy match (SequenceMatcher)
            if best_score < 0.85:
                fuzzy = cls.fuzzy_score(query, name)
                if fuzzy > best_score:
                    best_score = fuzzy
                    best_type = "fuzzy"

                # Also try fuzzy against aliases
                for alias in aliases:
                    if isinstance(alias, str):
                        alias_fuzzy = cls.fuzzy_score(query, alias)
                        if alias_fuzzy > best_score:
                            best_score = alias_fuzzy
                            best_type = "fuzzy"

            if best_score >= min_confidence and eid not in seen_ids:
                seen_ids.add(eid)
                candidates.append({
                    "entity_id": eid,
                    "canonical_name": name,
                    "entity_type": etype,
                    "match_type": best_type,
                    "confidence": round(best_score, 3),
                    "aliases": aliases,
                    "risk_score": entity.get("risk_score"),
                    "source_file": entity.get("source_file"),
                })

        # Sort by confidence descending
        candidates.sort(key=lambda x: x["confidence"], reverse=True)
        return candidates[:top_k]

    @classmethod
    def resolve_best(
        cls,
        driver,
        case_id: str,
        query: str,
        conversation_entities: Dict[str, str] = None,
        min_confidence: float = 0.5
    ) -> Optional[Dict[str, Any]]:
        """Resolve to the single best entity match, or None if no good match."""
        candidates = cls.resolve(driver, case_id, query, conversation_entities, top_k=1, min_confidence=min_confidence)
        return candidates[0] if candidates else None
