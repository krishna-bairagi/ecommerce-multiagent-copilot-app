"""Stateful multi-agent orchestrator with 6 specialized shopping agents."""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, field
from typing import Any

import httpx

from app.catalog import HybridCatalogIndex, tokenize
from app.guardrails import SKU_PATTERN, GuardrailPipeline
from app.models import (
    AgentTraceStep,
    ChatRequest,
    ChatResponse,
    ComparisonAttributeRow,
    ComparisonTable,
    Product,
    RoomRecommendation,
    RoomRecommendationItem,
    SearchMetadata,
    SessionSummaryResponse,
)

CATEGORY_ALIASES: dict[str, list[str]] = {
    "Sofas": ["sofa", "sofas", "couch", "couches", "loveseat", "sectional"],
    "Lighting": ["lamp", "lamps", "lighting", "light", "lights", "pendant", "sconce", "chandelier"],
    "Rugs": ["rug", "rugs", "carpet", "carpets", "flatweave", "runner"],
    "Coffee Tables": ["coffee table", "coffee tables", "table", "tables", "plinth"],
    "Wall Art": ["wall art", "art", "canvas", "print", "prints", "triptych", "painting", "relief"],
    "Accent Chairs": ["accent chair", "accent chairs", "chair", "chairs", "armchair", "lounge chair", "club chair", "slipper chair"],
}

STYLE_ALIASES: dict[str, list[str]] = {
    "Scandinavian": ["scandinavian", "scandi", "nordic", "hygge"],
    "Mid-Century": ["mid-century", "mid century", "mcm", "retro"],
    "Minimalist": ["minimalist", "minimal", "monochrome", "zen", "japandi"],
    "Industrial": ["industrial", "loft", "reclaimed", "raw steel"],
}

ROOM_ALIASES: dict[str, list[str]] = {
    "Living Room": ["living room", "living", "lounge", "family room"],
    "Bedroom": ["bedroom", "bedside", "master suite"],
    "Home Office": ["home office", "office", "study", "workspace"],
    "Reading Nook": ["reading nook", "nook", "corner"],
    "Dining Room": ["dining room", "dining"],
    "Loft": ["loft", "studio", "apartment"],
}

UNDER_PRICE_RE = re.compile(
    r"\b(?:under|below|less\s+than|max|up\s+to|budget(?:\s+of)?)\s*\$?\s*(\d{2,5}(?:,\d{3})?)\b",
    re.IGNORECASE,
)
OVER_PRICE_RE = re.compile(
    r"\b(?:over|above|more\s+than|at\s+least|min)\s*\$?\s*(\d{2,5}(?:,\d{3})?)\b",
    re.IGNORECASE,
)
DOLLAR_RE = re.compile(r"\$\s*(\d{2,5}(?:,\d{3})?)")


@dataclass
class RouteDecision:
    intent: str
    category: str | None = None
    style: str | None = None
    max_price: float | None = None
    min_price: float | None = None
    room_type: str | None = None
    explicit_skus: list[str] = field(default_factory=list)
    in_stock_only: bool = False


@dataclass
class SessionState:
    session_id: str
    turn_count: int = 0
    preferred_styles: list[str] = field(default_factory=list)
    preferred_categories: list[str] = field(default_factory=list)
    preferred_rooms: list[str] = field(default_factory=list)
    max_budget: float | None = None
    recent_skus: list[str] = field(default_factory=list)
    recent_intents: list[str] = field(default_factory=list)
    turn_notes: list[str] = field(default_factory=list)
    summary: str = "New shopping session — no preferences captured yet."


class RouterAgent:
    """Classifies user intent and extracts structured catalog filters."""

    name = "RouterAgent"

    def route(
        self,
        message: str,
        selected_skus: list[str],
        session: SessionState,
        catalog: HybridCatalogIndex,
    ) -> tuple[RouteDecision, AgentTraceStep]:
        t0 = time.perf_counter()
        lower = message.lower()

        explicit_skus = [m.group(0).upper() for m in SKU_PATTERN.finditer(message)]
        for sku in selected_skus:
            norm = sku.strip().upper()
            if norm and norm not in explicit_skus:
                explicit_skus.append(norm)

        category = self._extract_alias(lower, CATEGORY_ALIASES)
        style = self._extract_alias(lower, STYLE_ALIASES)
        room_type = self._extract_alias(lower, ROOM_ALIASES)
        max_price, min_price = self._extract_prices(message)
        in_stock_only = bool(re.search(r"\b(in\s+stock|available\s+now|ready\s+to\s+ship)\b", lower))

        # Determine intent priority
        is_compare = bool(
            re.search(r"\b(compare|comparison|versus|vs\.?|side[- ]by[- ]side|difference\s+between|better\s+between)\b", lower)
        )
        is_room_design = bool(
            re.search(
                r"\b(design|style|furnish|decorate|curate|bundle|makeover|put\s+together|outfit)\b.{0,40}\b(room|living|bedroom|office|loft|studio|nook|space|apartment)\b",
                lower,
            )
            or re.search(r"\b(room\s+package|room\s+bundle|cohesive\s+look|full\s+room)\b", lower)
        )
        is_details = bool(
            re.search(
                r"\b(detail|details|spec|specs|dimension|dimensions|size|measure|measurements|material|materials|tell\s+me\s+(more\s+)?about|in\s+stock|stock|highlights|reviews?)\b",
                lower,
            )
        )
        is_greeting = bool(
            re.fullmatch(r"\s*(hi|hello|hey|help|what\s+can\s+you\s+do|start|thanks|thank\s+you)[!?.]*\s*", lower)
        )

        # Check if user directly named a specific product in the catalog
        named_product = self._match_product_by_name(lower, catalog)
        if named_product and named_product.sku not in explicit_skus:
            explicit_skus.append(named_product.sku)

        if is_compare or (len(selected_skus) >= 2 and not is_room_design and not is_details):
            intent = "compare"
        elif is_room_design:
            intent = "room_design"
        elif is_details and (explicit_skus or session.recent_skus or named_product):
            intent = "details"
        elif len(explicit_skus) == 1 and not category:
            intent = "details"
        elif is_greeting and not (category or style or max_price or room_type):
            intent = "help"
        else:
            intent = "search"

        # Inherit style/room gently for follow-ups when appropriate
        if intent == "room_design" and not room_type:
            room_type = session.preferred_rooms[-1] if session.preferred_rooms else "Living Room"
        if intent == "room_design" and not style:
            style = session.preferred_styles[-1] if session.preferred_styles else "Minimalist"

        decision = RouteDecision(
            intent=intent,
            category=category,
            style=style,
            max_price=max_price,
            min_price=min_price,
            room_type=room_type,
            explicit_skus=explicit_skus,
            in_stock_only=in_stock_only,
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        extracted: dict[str, Any] = {"intent": intent}
        if category:
            extracted["category"] = category
        if style:
            extracted["style"] = style
        if max_price is not None:
            extracted["max_price"] = max_price
        if room_type:
            extracted["room_type"] = room_type
        if explicit_skus:
            extracted["skus"] = explicit_skus

        filter_bits = [f"{k}={v}" for k, v in extracted.items() if k != "intent"]
        summary = f"Routed to '{intent}'" + (f" ({', '.join(filter_bits)})" if filter_bits else "")
        step = AgentTraceStep(
            agent=self.name,
            status="completed",
            latency_ms=latency_ms,
            summary=summary,
            metadata=extracted,
        )
        return decision, step

    @staticmethod
    def _extract_alias(lower: str, alias_map: dict[str, list[str]]) -> str | None:
        # Match multi-word aliases before single-word aliases
        pairs: list[tuple[str, str]] = []
        for canonical, aliases in alias_map.items():
            for alias in aliases:
                pairs.append((alias, canonical))
        pairs.sort(key=lambda item: len(item[0]), reverse=True)
        for alias, canonical in pairs:
            if re.search(rf"\b{re.escape(alias)}\b", lower):
                return canonical
        return None

    @staticmethod
    def _extract_prices(text: str) -> tuple[float | None, float | None]:
        max_price: float | None = None
        min_price: float | None = None

        m_under = UNDER_PRICE_RE.search(text)
        if m_under:
            max_price = float(m_under.group(1).replace(",", ""))

        m_over = OVER_PRICE_RE.search(text)
        if m_over:
            min_price = float(m_over.group(1).replace(",", ""))

        if max_price is None and min_price is None:
            m_dollar = DOLLAR_RE.search(text)
            if m_dollar and re.search(r"\b(budget|max|under|around|spend)\b", text, re.IGNORECASE):
                max_price = float(m_dollar.group(1).replace(",", ""))

        return max_price, min_price

    @staticmethod
    def _match_product_by_name(lower: str, catalog: HybridCatalogIndex) -> Product | None:
        msg_tokens = set(tokenize(lower))
        if not msg_tokens:
            return None
        for product in catalog.products:
            # First word of product name (brand/model name like Soren, Fjord, Kanso, Lumi, Norden, Bergen, etc.)
            model_name = product.name.split()[0].lower()
            if len(model_name) >= 4 and re.search(rf"\b{re.escape(model_name)}\b", lower):
                return product
        return None


class HybridSearchAgent:
    """Executes BM25 + dense semantic search with progressive filter relaxation."""

    name = "HybridSearchAgent"

    def run(
        self,
        query: str,
        decision: RouteDecision,
        catalog: HybridCatalogIndex,
        *,
        limit: int = 6,
    ) -> tuple[list[Product], SearchMetadata, AgentTraceStep]:
        t0 = time.perf_counter()
        scored, metadata = catalog.search(
            query=query,
            category=decision.category,
            style=decision.style,
            max_price=decision.max_price,
            min_price=decision.min_price,
            in_stock_only=decision.in_stock_only,
            room_type=decision.room_type if decision.intent == "search" and not decision.category else None,
            limit=limit,
            min_results_before_fallback=2,
            allow_fallback=True,
        )
        products = [item.product for item in scored]
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        status = "fallback" if metadata.fallback_triggered else "completed"
        summary = (
            f"Found {len(products)} products (fallback relaxed: {', '.join(metadata.relaxed_filters)})"
            if metadata.fallback_triggered
            else f"Retrieved {len(products)} hybrid BM25+semantic matches"
        )
        top_scores = [
            {
                "sku": s.product.sku,
                "score": s.score,
                "lexical": s.lexical_score,
                "semantic": s.semantic_score,
            }
            for s in scored[:3]
        ]
        step = AgentTraceStep(
            agent=self.name,
            status=status,
            latency_ms=latency_ms,
            summary=summary,
            metadata={
                "total_matches": metadata.total_matches,
                "fallback_triggered": metadata.fallback_triggered,
                "relaxed_filters": metadata.relaxed_filters,
                "top_scores": top_scores,
            },
        )
        return products, metadata, step


class ComparisonAgent:
    """Builds structured side-by-side product comparisons with value & rating verdicts."""

    name = "ComparisonAgent"

    def compare_products(
        self,
        products: list[Product],
    ) -> tuple[ComparisonTable, AgentTraceStep]:
        t0 = time.perf_counter()
        items = products[:4]

        rows = [
            ComparisonAttributeRow(
                attribute="Price",
                values={p.sku: f"${p.price:,.0f}" for p in items},
            ),
            ComparisonAttributeRow(
                attribute="Category",
                values={p.sku: p.category for p in items},
            ),
            ComparisonAttributeRow(
                attribute="Style",
                values={p.sku: p.style for p in items},
            ),
            ComparisonAttributeRow(
                attribute="Rating",
                values={p.sku: f"{p.rating:.1f} ★ ({p.review_count} reviews)" for p in items},
            ),
            ComparisonAttributeRow(
                attribute="Dimensions (W×D×H)",
                values={p.sku: p.dimensions.formatted() for p in items},
            ),
            ComparisonAttributeRow(
                attribute="Materials",
                values={p.sku: ", ".join(p.materials[:2]) for p in items},
            ),
            ComparisonAttributeRow(
                attribute="Colors",
                values={p.sku: ", ".join(p.colors[:3]) for p in items},
            ),
            ComparisonAttributeRow(
                attribute="Availability",
                values={
                    p.sku: f"In Stock ({p.stock_count})" if p.in_stock else "Out of Stock"
                    for p in items
                },
            ),
        ]

        highest_rated = max(items, key=lambda p: (p.rating, p.review_count))
        best_value = max(items, key=lambda p: (p.rating / max(p.price, 1.0)) * (1.05 if p.in_stock else 0.8))

        if highest_rated.sku == best_value.sku:
            recommendation = (
                f"{highest_rated.name} ({highest_rated.sku}) leads on both customer rating "
                f"({highest_rated.rating:.1f}★) and price-to-quality value at ${highest_rated.price:,.0f}."
            )
        else:
            recommendation = (
                f"Pick {best_value.name} (${best_value.price:,.0f}, {best_value.rating:.1f}★) for best "
                f"overall value, or {highest_rated.name} (${highest_rated.price:,.0f}, "
                f"{highest_rated.rating:.1f}★) for the highest customer rating."
            )

        table = ComparisonTable(
            skus=[p.sku for p in items],
            products=items,
            rows=rows,
            best_value_sku=best_value.sku,
            highest_rated_sku=highest_rated.sku,
            recommendation=recommendation,
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        step = AgentTraceStep(
            agent=self.name,
            status="completed",
            latency_ms=latency_ms,
            summary=f"Compared {len(items)} items ({', '.join(table.skus)}); best value: {best_value.sku}",
            metadata={
                "skus": table.skus,
                "best_value_sku": best_value.sku,
                "highest_rated_sku": highest_rated.sku,
            },
        )
        return table, step


class ProductDetailsAgent:
    """Deep-dives into a specific product's specs, stock, highlights, and pairings."""

    name = "ProductDetailsAgent"

    def run(
        self,
        product: Product,
        catalog: HybridCatalogIndex,
    ) -> tuple[str, list[Product], AgentTraceStep]:
        t0 = time.perf_counter()

        # Find 2 complementary pairings in the same style from different categories
        pairings = [
            p
            for p in catalog.products
            if p.style == product.style and p.category != product.category and p.in_stock
        ]
        pairings.sort(key=lambda p: (p.rating, -p.price), reverse=True)
        complementary = pairings[:2]

        stock_str = (
            f"In stock ({product.stock_count} units ready to ship)"
            if product.in_stock
            else "Currently out of stock"
        )
        highlights_text = "; ".join(product.highlights)
        pairing_text = (
            " Pairs naturally with "
            + " and ".join(f"{p.name} (${p.price:,.0f})" for p in complementary)
            + "."
            if complementary
            else ""
        )

        reply = (
            f"**{product.name}** (`{product.sku}`) — ${product.price:,.0f} | "
            f"{product.style} {product.category} | {product.rating:.1f}★ ({product.review_count} reviews).\n\n"
            f"{product.description}\n\n"
            f"- **Dimensions:** {product.dimensions.formatted()}\n"
            f"- **Materials:** {', '.join(product.materials)}\n"
            f"- **Colors:** {', '.join(product.colors)}\n"
            f"- **Availability:** {stock_str}\n"
            f"- **Key Highlights:** {highlights_text}.{pairing_text}"
        )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        step = AgentTraceStep(
            agent=self.name,
            status="completed",
            latency_ms=latency_ms,
            summary=f"Loaded full specification sheet for {product.sku} with {len(complementary)} style pairings",
            metadata={
                "sku": product.sku,
                "in_stock": product.in_stock,
                "pairing_skus": [p.sku for p in complementary],
            },
        )
        return reply, [product, *complementary], step


class RoomStyleAdvisorAgent:
    """Curates cohesive multi-piece room bundles tailored to style, room, and budget."""

    name = "RoomStyleAdvisorAgent"

    ROOM_BLUEPRINTS: dict[str, list[tuple[str, str]]] = {
        "Living Room": [
            ("Anchor Seating", "Sofas"),
            ("Center Table", "Coffee Tables"),
            ("Floor Grounding", "Rugs"),
            ("Ambient Lighting", "Lighting"),
            ("Focal Wall Art", "Wall Art"),
        ],
        "Bedroom": [
            ("Corner Lounge", "Accent Chairs"),
            ("Soft Rug", "Rugs"),
            ("Bedside Glow", "Lighting"),
            ("Above-Bed Art", "Wall Art"),
        ],
        "Home Office": [
            ("Reading Chair", "Accent Chairs"),
            ("Task & Mood Light", "Lighting"),
            ("Under-Desk Rug", "Rugs"),
            ("Backdrop Art", "Wall Art"),
        ],
        "Reading Nook": [
            ("Hero Chair", "Accent Chairs"),
            ("Reading Lamp", "Lighting"),
            ("Cozy Rug", "Rugs"),
            ("Accent Art", "Wall Art"),
        ],
        "Loft": [
            ("Statement Sofa", "Sofas"),
            ("Loft Coffee Table", "Coffee Tables"),
            ("Textured Rug", "Rugs"),
            ("Architectural Lamp", "Lighting"),
            ("Accent Seating", "Accent Chairs"),
        ],
        "Dining Room": [
            ("Overhead Lighting", "Lighting"),
            ("Dining Rug", "Rugs"),
            ("Statement Wall Art", "Wall Art"),
        ],
    }

    STYLE_PALETTES: dict[str, list[str]] = {
        "Minimalist": ["Warm Chalk", "Sandstone", "Honed Travertine", "Natural White Oak"],
        "Scandinavian": ["Oatmeal Ivory", "Pale Birch", "Sage Mist", "Warm Wool"],
        "Mid-Century": ["American Walnut", "Olive Moss", "Ochre Gold", "Aged Brass"],
        "Industrial": ["Cognac Leather", "Matte Black Steel", "Charcoal Slate", "Weathered Oak"],
    }

    def run(
        self,
        *,
        room_type: str,
        style: str,
        budget_target: float | None,
        catalog: HybridCatalogIndex,
    ) -> tuple[RoomRecommendation, AgentTraceStep]:
        t0 = time.perf_counter()
        blueprint = self.ROOM_BLUEPRINTS.get(room_type, self.ROOM_BLUEPRINTS["Living Room"])

        selected_items: list[RoomRecommendationItem] = []
        for role, category in blueprint:
            candidates = [
                p for p in catalog.products if p.category == category and p.in_stock
            ]
            if not candidates:
                candidates = [p for p in catalog.products if p.category == category]

            # Prefer exact style match first, then complementary style (Scandinavian <-> Minimalist)
            exact_style = [p for p in candidates if p.style.lower() == style.lower()]
            pool = exact_style if exact_style else candidates

            if budget_target is not None:
                # Favor lower-cost items when a budget cap is given
                pool.sort(key=lambda p: (p.price, -p.rating))
            else:
                pool.sort(key=lambda p: (-p.rating, p.price))

            chosen = pool[0]
            style_note = (
                f"Matches your {style} aesthetic"
                if chosen.style.lower() == style.lower()
                else f"Complements the {style} palette with {chosen.style} warmth"
            )
            rationale = f"{style_note} via {', '.join(chosen.materials[:2]).lower()}."
            selected_items.append(
                RoomRecommendationItem(role=role, product=chosen, rationale=rationale)
            )

        # If a strict budget was specified and total exceeds it, swap highest-cost piece to a more affordable in-category alternative
        if budget_target is not None:
            total = sum(i.product.price for i in selected_items)
            if total > budget_target:
                for idx, item in enumerate(selected_items):
                    cheaper = [
                        p
                        for p in catalog.products
                        if p.category == item.product.category
                        and p.in_stock
                        and p.price < item.product.price
                    ]
                    if cheaper:
                        cheaper.sort(key=lambda p: (p.price, -p.rating))
                        alt = cheaper[0]
                        selected_items[idx] = RoomRecommendationItem(
                            role=item.role,
                            product=alt,
                            rationale=f"Budget-conscious swap saving ${item.product.price - alt.price:,.0f} while keeping cohesive proportions.",
                        )
                        total = sum(i.product.price for i in selected_items)
                        if total <= budget_target:
                            break

        total_price = round(sum(item.product.price for item in selected_items), 2)
        palette = self.STYLE_PALETTES.get(style, self.STYLE_PALETTES["Minimalist"])
        budget_note = (
            f" Total bundle is ${total_price:,.0f} against your ${budget_target:,.0f} target."
            if budget_target is not None
            else f" Complete curated bundle totals ${total_price:,.0f}."
        )
        design_notes = (
            f"Layer tactile contrasts across your {room_type.lower()} using a {style.lower()} "
            f"foundation ({', '.join(palette[:3])}). Anchor seating over the rug front legs, "
            f"balance vertical sightlines with warm ambient lighting, and keep surfaces uncluttered."
            + budget_note
        )

        recommendation = RoomRecommendation(
            room_type=room_type,
            style=style,
            budget_target=budget_target,
            total_price=total_price,
            palette=palette,
            items=selected_items,
            design_notes=design_notes,
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        step = AgentTraceStep(
            agent=self.name,
            status="completed",
            latency_ms=latency_ms,
            summary=f"Curated {len(selected_items)}-piece {style} {room_type} bundle (${total_price:,.0f})",
            metadata={
                "room_type": room_type,
                "style": style,
                "total_price": total_price,
                "skus": [item.product.sku for item in selected_items],
            },
        )
        return recommendation, step


class SummaryMemoryAgent:
    """Maintains rolling multi-turn context summaries and user preferences per session."""

    name = "SummaryMemoryAgent"

    def update(
        self,
        session: SessionState,
        *,
        intent: str,
        decision: RouteDecision | None,
        surfaced_products: list[Product],
        blocked: bool = False,
    ) -> tuple[str, AgentTraceStep]:
        t0 = time.perf_counter()
        session.turn_count += 1
        session.recent_intents.append(intent)
        session.recent_intents = session.recent_intents[-8:]

        if not blocked and decision is not None:
            if decision.style and decision.style not in session.preferred_styles:
                session.preferred_styles.append(decision.style)
            if decision.category and decision.category not in session.preferred_categories:
                session.preferred_categories.append(decision.category)
            if decision.room_type and decision.room_type not in session.preferred_rooms:
                session.preferred_rooms.append(decision.room_type)
            if decision.max_price is not None:
                session.max_budget = decision.max_price

        for product in surfaced_products:
            if product.sku not in session.recent_skus:
                session.recent_skus.append(product.sku)
        session.recent_skus = session.recent_skus[-10:]

        # Synthesize compact running summary
        parts: list[str] = [f"Turn {session.turn_count}"]
        if session.preferred_styles:
            parts.append(f"styles: {', '.join(session.preferred_styles[-3:])}")
        if session.preferred_categories:
            parts.append(f"categories: {', '.join(session.preferred_categories[-3:])}")
        if session.preferred_rooms:
            parts.append(f"rooms: {', '.join(session.preferred_rooms[-2:])}")
        if session.max_budget is not None:
            parts.append(f"budget <= ${session.max_budget:,.0f}")
        if session.recent_skus:
            parts.append(f"shortlisted: {', '.join(session.recent_skus[-4:])}")
        if blocked:
            parts.append("last turn blocked by guardrails")

        session.summary = " | ".join(parts) + "."
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        step = AgentTraceStep(
            agent=self.name,
            status="completed",
            latency_ms=latency_ms,
            summary=f"Updated rolling session memory (turn {session.turn_count})",
            metadata={
                "turn_count": session.turn_count,
                "recent_skus": list(session.recent_skus[-4:]),
            },
        )
        return session.summary, step


class MultiAgentOrchestrator:
    """Coordinates Guardrails, Router, Specialized Agents, SummaryMemory, and optional LLM polish."""

    def __init__(
        self,
        catalog: HybridCatalogIndex | None = None,
        guardrails: GuardrailPipeline | None = None,
    ) -> None:
        self.catalog = catalog or HybridCatalogIndex()
        self.guardrails = guardrails or GuardrailPipeline()
        self.router = RouterAgent()
        self.search_agent = HybridSearchAgent()
        self.comparison_agent = ComparisonAgent()
        self.details_agent = ProductDetailsAgent()
        self.room_advisor = RoomStyleAdvisorAgent()
        self.memory_agent = SummaryMemoryAgent()
        self.sessions: dict[str, SessionState] = {}

    def get_or_create_session(self, session_id: str) -> SessionState:
        if session_id not in self.sessions:
            self.sessions[session_id] = SessionState(session_id=session_id)
        return self.sessions[session_id]

    def get_session_summary(self, session_id: str) -> SessionSummaryResponse:
        session = self.get_or_create_session(session_id)
        return SessionSummaryResponse(
            session_id=session.session_id,
            turn_count=session.turn_count,
            summary=session.summary,
            preferences={
                "styles": session.preferred_styles,
                "categories": session.preferred_categories,
                "rooms": session.preferred_rooms,
                "max_budget": session.max_budget,
            },
            recent_skus=session.recent_skus,
        )

    def handle_chat(self, request: ChatRequest) -> ChatResponse:
        session = self.get_or_create_session(request.session_id)
        trace: list[AgentTraceStep] = []

        # 1. Multi-layer safety & scope guardrails
        g_t0 = time.perf_counter()
        guardrail_status = self.guardrails.evaluate(
            request.message,
            has_session_context=session.turn_count > 0,
            has_selected_skus=bool(request.selected_skus),
        )
        g_ms = round((time.perf_counter() - g_t0) * 1000.0, 2)

        if not guardrail_status.allowed:
            trace.append(
                AgentTraceStep(
                    agent="Guardrails",
                    status="blocked",
                    latency_ms=g_ms,
                    summary=f"Blocked by '{guardrail_status.triggered_layer}': {guardrail_status.reason}",
                    metadata={"triggered_layer": guardrail_status.triggered_layer},
                )
            )
            summary_text, mem_step = self.memory_agent.update(
                session,
                intent="blocked",
                decision=None,
                surfaced_products=[],
                blocked=True,
            )
            trace.append(mem_step)
            blocked_reply = (
                f"I can't fulfill that request ({guardrail_status.triggered_layer}): "
                f"{guardrail_status.reason} "
                "Try asking me to search furniture, compare products side by side, "
                "or style a room!"
            )
            return ChatResponse(
                session_id=session.session_id,
                intent="blocked",
                reply=blocked_reply,
                products=[],
                comparison=None,
                room_recommendation=None,
                search_metadata=None,
                guardrails=guardrail_status,
                agent_trace=trace,
                conversation_summary=summary_text,
                turn_count=session.turn_count,
                llm_polished=False,
            )

        trace.append(
            AgentTraceStep(
                agent="Guardrails",
                status="completed",
                latency_ms=g_ms,
                summary="All 3 guardrail layers passed (injection, safety, topic boundary)",
                metadata={"layers_passed": [layer.layer for layer in guardrail_status.layers]},
            )
        )

        # 2. Route request
        decision, route_step = self.router.route(
            request.message,
            request.selected_skus,
            session,
            self.catalog,
        )
        trace.append(route_step)

        products: list[Product] = []
        comparison: ComparisonTable | None = None
        room_rec: RoomRecommendation | None = None
        search_meta: SearchMetadata | None = None
        reply: str = ""

        # 3. Execute specialized agent(s) based on route
        if decision.intent == "search":
            products, search_meta, search_step = self.search_agent.run(
                request.message, decision, self.catalog, limit=6
            )
            trace.append(search_step)
            reply = self._synthesize_search_reply(products, search_meta)

        elif decision.intent == "compare":
            resolved = self._resolve_comparison_products(request.message, decision, session, trace)
            if len(resolved) >= 2:
                comparison, cmp_step = self.comparison_agent.compare_products(resolved)
                trace.append(cmp_step)
                products = comparison.products
                reply = (
                    f"Here's a side-by-side comparison of **{len(products)} items**: "
                    + ", ".join(f"{p.name} (${p.price:,.0f})" for p in products)
                    + f".\n\n**Verdict:** {comparison.recommendation}"
                )
            else:
                products, search_meta, search_step = self.search_agent.run(
                    request.message, decision, self.catalog, limit=4
                )
                trace.append(search_step)
                reply = (
                    "Select at least 2 products using the Compare checkboxes (or mention two SKUs "
                    "or a category like 'Compare Scandinavian lamps') so I can build a full "
                    "comparison table. Here are top candidates to get started:"
                )

        elif decision.intent == "details":
            target = self._resolve_detail_product(decision, session)
            if target is not None:
                reply, products, details_step = self.details_agent.run(target, self.catalog)
                trace.append(details_step)
            else:
                products, search_meta, search_step = self.search_agent.run(
                    request.message, decision, self.catalog, limit=4
                )
                trace.append(search_step)
                reply = "I couldn't pinpoint a single SKU, so here are the closest matching items:"

        elif decision.intent == "room_design":
            room_rec, room_step = self.room_advisor.run(
                room_type=decision.room_type or "Living Room",
                style=decision.style or "Minimalist",
                budget_target=decision.max_price,
                catalog=self.catalog,
            )
            trace.append(room_step)
            products = [item.product for item in room_rec.items]
            pieces_list = "\n".join(
                f"- **{item.role}:** {item.product.name} (${item.product.price:,.0f}) — {item.rationale}"
                for item in room_rec.items
            )
            reply = (
                f"Here's a curated **{room_rec.style} {room_rec.room_type}** concept "
                f"(Total: **${room_rec.total_price:,.0f}** | Palette: {', '.join(room_rec.palette)}):\n\n"
                f"{pieces_list}\n\n"
                f"**Styling Notes:** {room_rec.design_notes}"
            )

        else:  # help / greeting
            top_picks = sorted(self.catalog.products, key=lambda p: p.rating, reverse=True)[:4]
            products = top_picks
            reply = (
                "Welcome to **Atelier AI**, your multi-agent home-decor shopping copilot! "
                "I can run hybrid product search across 26 curated pieces, build side-by-side "
                "spec comparisons, inspect product dimensions/materials, or style an entire room. "
                "Try asking: *'Mid-century sofa under $1200'*, *'Compare Scandinavian lamps'*, or "
                "*'Design a cozy minimalist living room'*."
            )

        # 4. Optional LLM response polish (zero-key offline synthesis by default)
        reply, llm_polished = self._maybe_polish_reply(request.message, reply)

        # 5. Update rolling session memory
        summary_text, mem_step = self.memory_agent.update(
            session,
            intent=decision.intent,
            decision=decision,
            surfaced_products=products,
            blocked=False,
        )
        trace.append(mem_step)

        return ChatResponse(
            session_id=session.session_id,
            intent=decision.intent,
            reply=reply,
            products=products,
            comparison=comparison,
            room_recommendation=room_rec,
            search_metadata=search_meta,
            guardrails=guardrail_status,
            agent_trace=trace,
            conversation_summary=summary_text,
            turn_count=session.turn_count,
            llm_polished=llm_polished,
        )

    def _resolve_comparison_products(
        self,
        message: str,
        decision: RouteDecision,
        session: SessionState,
        trace: list[AgentTraceStep],
    ) -> list[Product]:
        resolved: list[Product] = []
        for sku in decision.explicit_skus:
            prod = self.catalog.get_by_sku(sku)
            if prod and prod.sku not in {p.sku for p in resolved}:
                resolved.append(prod)

        if len(resolved) >= 2:
            return resolved[:4]

        # If category/style mentioned (e.g. "Compare Scandinavian lamps"), search for matching items
        if decision.category or decision.style:
            found, _, search_step = self.search_agent.run(
                message, decision, self.catalog, limit=3
            )
            trace.append(search_step)
            for prod in found:
                if prod.sku not in {p.sku for p in resolved}:
                    resolved.append(prod)
            if len(resolved) >= 2:
                return resolved[:4]

        # Fall back to recently discussed session SKUs
        for sku in reversed(session.recent_skus):
            prod = self.catalog.get_by_sku(sku)
            if prod and prod.sku not in {p.sku for p in resolved}:
                resolved.append(prod)
            if len(resolved) >= 3:
                break

        return resolved[:4]

    def _resolve_detail_product(
        self,
        decision: RouteDecision,
        session: SessionState,
    ) -> Product | None:
        for sku in decision.explicit_skus:
            prod = self.catalog.get_by_sku(sku)
            if prod:
                return prod
        for sku in reversed(session.recent_skus):
            prod = self.catalog.get_by_sku(sku)
            if prod:
                return prod
        return None

    @staticmethod
    def _synthesize_search_reply(products: list[Product], metadata: SearchMetadata) -> str:
        if not products:
            return "I couldn't find matching products in the catalog. Try broadening your style or budget."

        intro = f"I found **{len(products)} curated home-decor matches**"
        if metadata.applied_filters:
            filter_desc = ", ".join(f"{k}={v}" for k, v in metadata.applied_filters.items())
            intro += f" for your filters ({filter_desc})"
        intro += "."

        fallback_note = f"\n\n*Progressive Fallback Notice:* {metadata.fallback_reason}" if metadata.fallback_triggered else ""
        top_lines = "\n".join(
            f"- **{p.name}** (`{p.sku}`) — ${p.price:,.0f} · {p.style} · {p.rating:.1f}★"
            for p in products[:4]
        )
        return (
            f"{intro}{fallback_note}\n\n{top_lines}\n\n"
            "Click **Compare** on any 2–4 cards to inspect specs side by side, or ask me for details on any SKU."
        )

    @staticmethod
    def _maybe_polish_reply(user_message: str, draft_reply: str) -> tuple[str, bool]:
        """Optional external LLM polish when ENABLE_LLM_POLISH=true and an API key is set."""
        if os.getenv("ENABLE_LLM_POLISH", "false").lower() != "true":
            return draft_reply, False

        openai_key = os.getenv("OPENAI_API_KEY")
        gemini_key = os.getenv("GEMINI_API_KEY")

        try:
            if openai_key:
                resp = httpx.post(
                    "https://api.openai.com/v1/chat/completions",
                    headers={"Authorization": f"Bearer {openai_key}"},
                    json={
                        "model": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
                        "temperature": 0.2,
                        "messages": [
                            {
                                "role": "system",
                                "content": (
                                    "Polish this home-decor shopping assistant response for warmth and clarity. "
                                    "Preserve all SKUs, prices, ratings, and facts exactly."
                                ),
                            },
                            {
                                "role": "user",
                                "content": f"User query: {user_message}\n\nDraft answer:\n{draft_reply}",
                            },
                        ],
                    },
                    timeout=6.0,
                )
                if resp.status_code == 200:
                    polished = resp.json()["choices"][0]["message"]["content"].strip()
                    if polished:
                        return polished, True

            if gemini_key:
                model = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
                resp = httpx.post(
                    f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                    params={"key": gemini_key},
                    json={
                        "contents": [
                            {
                                "parts": [
                                    {
                                        "text": (
                                            "Polish this home-decor shopping assistant response for warmth and clarity. "
                                            "Preserve every SKU, price, and factual detail verbatim.\n\n"
                                            f"User query: {user_message}\n\nDraft:\n{draft_reply}"
                                        )
                                    }
                                ]
                            }
                        ]
                    },
                    timeout=6.0,
                )
                if resp.status_code == 200:
                    candidates = resp.json().get("candidates", [])
                    if candidates:
                        parts = candidates[0].get("content", {}).get("parts", [])
                        polished = "".join(p.get("text", "") for p in parts).strip()
                        if polished:
                            return polished, True
        except Exception:
            return draft_reply, False

        return draft_reply, False
