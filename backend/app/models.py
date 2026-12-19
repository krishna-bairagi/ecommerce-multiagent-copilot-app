"""Pydantic v2 domain models for the Multi-Agent E-Commerce Copilot."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class Dimensions(BaseModel):
    """Physical dimensions in centimeters."""

    width_cm: float = Field(..., gt=0)
    depth_cm: float = Field(..., gt=0)
    height_cm: float = Field(..., gt=0)

    def formatted(self) -> str:
        return f"{self.width_cm:.0f} × {self.depth_cm:.0f} × {self.height_cm:.0f} cm"


class Product(BaseModel):
    """Curated home-decor catalog item."""

    sku: str
    name: str
    category: str
    style: str
    price: float = Field(..., gt=0)
    rating: float = Field(..., ge=0.0, le=5.0)
    review_count: int = Field(..., ge=0)
    in_stock: bool = True
    stock_count: int = Field(..., ge=0)
    colors: list[str]
    materials: list[str]
    dimensions: Dimensions
    room_tags: list[str]
    description: str
    highlights: list[str]
    image_accent: str = "#8C6D46"


class SearchMetadata(BaseModel):
    """Metadata describing how hybrid search executed and whether fallback occurred."""

    query: str
    applied_filters: dict[str, Any] = Field(default_factory=dict)
    fallback_triggered: bool = False
    fallback_reason: str | None = None
    relaxed_filters: list[str] = Field(default_factory=list)
    total_matches: int = 0


class ScoredProduct(BaseModel):
    """Product paired with lexical, semantic, and combined relevance scores."""

    product: Product
    score: float
    lexical_score: float
    semantic_score: float


class GuardrailLayerResult(BaseModel):
    """Outcome of a single guardrail check layer."""

    layer: str
    passed: bool
    reason: str | None = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class GuardrailStatus(BaseModel):
    """Aggregate multi-layer safety & scope guardrail verdict."""

    allowed: bool
    action: Literal["allow", "block"]
    triggered_layer: str | None = None
    reason: str | None = None
    layers: list[GuardrailLayerResult] = Field(default_factory=list)


class AgentTraceStep(BaseModel):
    """Telemetry record for one specialized agent node."""

    agent: str
    status: Literal["completed", "blocked", "skipped", "fallback"]
    latency_ms: float = Field(..., ge=0.0)
    summary: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class ComparisonAttributeRow(BaseModel):
    """Single row in a side-by-side product comparison table."""

    attribute: str
    values: dict[str, str]


class ComparisonTable(BaseModel):
    """Structured side-by-side comparison across 2–4 products."""

    skus: list[str]
    products: list[Product]
    rows: list[ComparisonAttributeRow]
    best_value_sku: str | None = None
    highest_rated_sku: str | None = None
    recommendation: str


class RoomRecommendationItem(BaseModel):
    """Single curated piece within a room design bundle."""

    role: str
    product: Product
    rationale: str


class RoomRecommendation(BaseModel):
    """Complete multi-piece room styling recommendation."""

    room_type: str
    style: str
    budget_target: float | None = None
    total_price: float
    palette: list[str]
    items: list[RoomRecommendationItem]
    design_notes: str


class ChatRequest(BaseModel):
    """Incoming conversational copilot turn."""

    session_id: str = Field(default="default", min_length=1, max_length=128)
    message: str = Field(..., min_length=1, max_length=2000)
    selected_skus: list[str] = Field(default_factory=list)


class ChatResponse(BaseModel):
    """Full response returned by the multi-agent orchestrator."""

    session_id: str
    intent: str
    reply: str
    products: list[Product] = Field(default_factory=list)
    comparison: ComparisonTable | None = None
    room_recommendation: RoomRecommendation | None = None
    search_metadata: SearchMetadata | None = None
    guardrails: GuardrailStatus
    agent_trace: list[AgentTraceStep]
    conversation_summary: str
    turn_count: int
    llm_polished: bool = False


class CompareRequest(BaseModel):
    """Direct comparison API payload."""

    skus: list[str] = Field(..., min_length=2, max_length=4)


class SessionSummaryResponse(BaseModel):
    """Running memory summary for a conversation session."""

    session_id: str
    turn_count: int
    summary: str
    preferences: dict[str, Any] = Field(default_factory=dict)
    recent_skus: list[str] = Field(default_factory=list)
