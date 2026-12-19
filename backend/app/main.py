"""FastAPI application entrypoint for the Multi-Agent E-Commerce Copilot."""

from __future__ import annotations

import os
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from app.agents import MultiAgentOrchestrator
from app.models import (
    ChatRequest,
    ChatResponse,
    CompareRequest,
    ComparisonTable,
    Product,
    SessionSummaryResponse,
)

app = FastAPI(
    title="Atelier AI — Multi-Agent Home-Decor E-Commerce Copilot",
    version="1.0.0",
    description=(
        "Production-grade full-stack multi-agent shopping assistant featuring hybrid "
        "BM25 + semantic search with progressive fallback, side-by-side comparison, "
        "room-style advisor, running summarization, and multi-layer guardrails."
    ),
)

raw_origins = os.getenv(
    "CORS_ORIGINS",
    "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000,http://localhost:8080",
)
allowed_origins = [origin.strip() for origin in raw_origins.split(",") if origin.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

orchestrator = MultiAgentOrchestrator()


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    """Service liveness and catalog readiness check."""
    return {
        "status": "ok",
        "service": "ecommerce-multiagent-copilot",
        "catalog_count": len(orchestrator.catalog.products),
        "categories": orchestrator.catalog.list_categories(),
        "styles": orchestrator.catalog.list_styles(),
        "llm_polish_enabled": os.getenv("ENABLE_LLM_POLISH", "false").lower() == "true",
    }


@app.get("/api/products")
def list_products(
    q: str = Query(default="", description="Optional hybrid search query"),
    category: str | None = Query(default=None),
    style: str | None = Query(default=None),
    max_price: float | None = Query(default=None, gt=0),
    min_price: float | None = Query(default=None, ge=0),
    in_stock: bool = Query(default=False),
    limit: int = Query(default=30, ge=1, le=50),
    allow_fallback: bool = Query(default=False),
) -> dict[str, Any]:
    """Browse or search the curated home-decor catalog."""
    scored, metadata = orchestrator.catalog.search(
        query=q,
        category=category,
        style=style,
        max_price=max_price,
        min_price=min_price,
        in_stock_only=in_stock,
        limit=limit,
        allow_fallback=allow_fallback,
    )
    return {
        "products": [item.product.model_dump() for item in scored],
        "search_metadata": metadata.model_dump(),
        "categories": orchestrator.catalog.list_categories(),
        "styles": orchestrator.catalog.list_styles(),
    }


@app.get("/api/products/{sku}", response_model=Product)
def get_product(sku: str) -> Product:
    """Retrieve a single product by SKU."""
    product = orchestrator.catalog.get_by_sku(sku)
    if product is None:
        raise HTTPException(status_code=404, detail=f"Product SKU '{sku}' not found.")
    return product


@app.post("/api/compare", response_model=ComparisonTable)
def compare_products(payload: CompareRequest) -> ComparisonTable:
    """Build a side-by-side comparison table across 2–4 SKUs."""
    unique_skus = list(dict.fromkeys(sku.strip().upper() for sku in payload.skus if sku.strip()))
    if len(unique_skus) < 2:
        raise HTTPException(
            status_code=400, detail="Provide at least 2 distinct product SKUs to compare."
        )

    products: list[Product] = []
    missing: list[str] = []
    for sku in unique_skus:
        product = orchestrator.catalog.get_by_sku(sku)
        if product is None:
            missing.append(sku)
        else:
            products.append(product)

    if missing:
        raise HTTPException(
            status_code=404, detail=f"Unknown product SKU(s): {', '.join(missing)}"
        )

    table, _ = orchestrator.comparison_agent.compare_products(products)
    return table


@app.post("/api/chat", response_model=ChatResponse)
def chat(payload: ChatRequest) -> ChatResponse:
    """Execute the multi-agent conversational shopping pipeline."""
    return orchestrator.handle_chat(payload)


@app.get("/api/sessions/{session_id}/summary", response_model=SessionSummaryResponse)
def get_session_summary(session_id: str) -> SessionSummaryResponse:
    """Inspect the running conversation summary and extracted user preferences."""
    return orchestrator.get_session_summary(session_id)
