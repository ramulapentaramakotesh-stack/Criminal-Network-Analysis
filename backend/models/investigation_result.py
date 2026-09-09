"""
Canonical Investigation Result — the single source of truth for every investigation response.

Every UI surface (chat, live evidence graph, evidence dossier, analytics) consumes this ONE object.
No duplicate truth. No independent data assembly.
"""
from pydantic import BaseModel, Field, field_validator
from typing import List, Dict, Any, Optional
from enum import Enum


class MatchType(str, Enum):
    EXACT = "exact"
    NORMALIZED = "normalized"
    ALIAS = "alias"
    FULLTEXT = "fulltext"
    FUZZY = "fuzzy"
    CONTEXTUAL = "contextual"
    CONTAINS = "contains"


class EntityMatch(BaseModel):
    entity_id: str
    canonical_name: str
    entity_type: str = "Person"
    match_type: MatchType = MatchType.EXACT
    confidence: float = 1.0
    aliases: List[str] = []


class EntityNode(BaseModel):
    """A node in the evidence graph."""
    id: str
    name: str
    type: str  # Person, Vehicle, Case, Location, Organization, Account

    @field_validator("id", mode="before")
    @classmethod
    def ensure_string(cls, v):
        if v is None:
            return ""
        return str(v)
    properties: Dict[str, Any] = {}
    metrics: Dict[str, Any] = {}  # degree, betweenness, etc.
    datasets: List[str] = []  # which datasets reference this entity


class RelationshipEdge(BaseModel):
    """An edge in the evidence graph."""
    id: str
    source_id: str
    target_id: str

    @field_validator("source_id", "target_id", mode="before")
    @classmethod
    def ensure_string(cls, v):
        if v is None:
            return ""
        return str(v)
    source_name: str = ""
    target_name: str = ""
    source_type: str = ""
    target_type: str = ""
    relationship_type: str
    direction: str = "outgoing"  # outgoing, incoming, bidirectional
    label: str = ""
    properties: Dict[str, Any] = {}
    metrics: Dict[str, Any] = {}  # count, total_amount, etc.
    evidence_ids: List[str] = []
    source_report_ids: List[str] = []


class SourceRecord(BaseModel):
    """A single record from a source dataset — first-class evidence."""
    evidence_id: str
    dataset_id: str
    original_filename: str
    record_id: str
    record_type: str  # communication, transaction, vehicle, person, case
    date: str = ""
    detail: str = ""
    raw_fields: Dict[str, Any] = {}
    entity_ids: List[str] = []
    relationship_id: str = ""


class SourceReport(BaseModel):
    """A source dataset with its relevant records."""
    dataset_id: str
    original_filename: str
    file_type: str = "json"
    record_count: int = 0
    relevant_records: List[SourceRecord] = []
    coverage: str = ""  # date range


class Lead(BaseModel):
    """An evidence-supported investigative lead."""
    lead_id: str
    title: str
    priority: str = "medium"  # high, medium, low
    entities: List[str] = []
    entity_ids: List[str] = []
    relationships: List[str] = []
    relationship_ids: List[str] = []
    reason: str = ""
    signals: Dict[str, float] = {}  # betweenness: 0.82, cross_dataset: 0.74
    supporting_records: List[str] = []
    source_reports: List[str] = []
    caveats: List[str] = []


class AnalyticsResult(BaseModel):
    """Deterministic graph analytics."""
    rankings: List[Dict[str, Any]] = []
    communities: List[Dict[str, Any]] = []
    bridges: List[Dict[str, Any]] = []
    most_connected: Optional[Dict[str, Any]] = None
    bridge_entity: Optional[Dict[str, Any]] = None
    connected_components: int = 0
    network_density: float = 0.0
    total_nodes: int = 0
    total_edges: int = 0


class TimelineEvent(BaseModel):
    """A timestamped event from the investigation data."""
    date: str
    type: str  # transaction, communication, case, vehicle
    title: str
    detail: str = ""
    entity_ids: List[str] = []
    evidence_id: str = ""
    source_filename: str = ""


class EntityFlow(BaseModel):
    """The visualization-ready graph structure."""
    nodes: List[EntityNode] = []
    edges: List[RelationshipEdge] = []
    layout_hint: str = "radial"  # radial, hierarchical, force, layered


class ConfidenceScore(BaseModel):
    """Evidence confidence breakdown."""
    score: float = 0.0
    factors: List[str] = []
    entity_match_confidence: float = 0.0
    source_certainty: str = "unverified"
    relationship_confidence: str = "unverified"
    analytical_significance: str = "low"


class QueryPlan(BaseModel):
    """The structured query plan produced by the Query Planner."""
    intent: str = "GENERAL_INVESTIGATION"
    resolved_entities: List[EntityMatch] = []
    relationship_depth: int = 2
    include_evidence: bool = True
    include_analytics: bool = False
    include_source_reports: bool = True
    include_timeline: bool = False
    conversation_references: Dict[str, str] = {}  # "her" -> "P018"
    raw_question: str = ""


class ProcessingStage(BaseModel):
    """A processing stage for the live status UI."""
    name: str
    status: str = "pending"  # pending, active, complete, error
    detail: str = ""


class InvestigationResult(BaseModel):
    """
    The canonical investigation result.
    
    Every UI surface (chat, live evidence graph, evidence dossier, analytics) 
    consumes this ONE object. No duplicate truth.
    """
    # Query
    query: str = ""
    query_plan: QueryPlan = Field(default_factory=QueryPlan)
    
    # Entities & Relationships
    entities: List[EntityNode] = []
    relationships: List[RelationshipEdge] = []
    
    # Evidence
    evidence: List[SourceRecord] = []
    source_reports: List[SourceReport] = []
    
    # Analytics
    analytics: AnalyticsResult = Field(default_factory=AnalyticsResult)
    
    # Leads
    leads: List[Lead] = []
    
    # Visualization
    entity_flow: EntityFlow = Field(default_factory=EntityFlow)
    
    # Timeline
    timeline: List[TimelineEvent] = []
    
    # AI Interpretation
    answer: str = ""
    key_findings: List[str] = []
    recommendations: List[str] = []
    caveats: List[str] = []
    
    # Confidence
    confidence: ConfidenceScore = Field(default_factory=ConfidenceScore)
    
    # Processing
    processing_stages: List[ProcessingStage] = []
    
    # Metadata
    status: str = "success"
    elapsed_seconds: float = 0.0
    graph_version: int = 0
    
    def to_chat_response(self) -> Dict[str, Any]:
        """Serialize for the /chat API response."""
        return self.model_dump(mode="json")
