"""Tests for the curated catalog and hybrid search + progressive fallback engine."""

from app.catalog import HybridCatalogIndex


def test_catalog_has_rich_multi_category_inventory() -> None:
    index = HybridCatalogIndex()
    assert len(index.products) >= 24
    categories = set(index.list_categories())
    assert {"Sofas", "Lighting", "Rugs", "Coffee Tables", "Wall Art", "Accent Chairs"} <= categories
    styles = set(index.list_styles())
    assert {"Scandinavian", "Mid-Century", "Minimalist", "Industrial"} <= styles


def test_hybrid_search_matches_mid_century_sofas_under_1200() -> None:
    index = HybridCatalogIndex()
    scored, meta = index.search(
        query="Mid-century sofa under $1200",
        category="Sofas",
        style="Mid-Century",
        max_price=1200.0,
    )
    assert len(scored) == 2
    assert meta.fallback_triggered is False
    assert all(s.product.category == "Sofas" for s in scored)
    assert all(s.product.style == "Mid-Century" for s in scored)
    assert all(s.product.price <= 1200.0 for s in scored)


def test_hybrid_search_semantic_recall_for_synonyms() -> None:
    index = HybridCatalogIndex()
    scored, _ = index.search(query="cozy nordic boucle couch", limit=3)
    assert len(scored) >= 1
    assert scored[0].product.sku == "SOF-SCA-002"
    assert scored[0].semantic_score > 0.3


def test_hybrid_search_progressive_fallback_relaxes_strict_filters() -> None:
    index = HybridCatalogIndex()
    # No Scandinavian sofa exists under $500; fallback must relax price & style to provide >= 2 options
    scored, meta = index.search(
        query="Scandinavian sofa under $500",
        category="Sofas",
        style="Scandinavian",
        max_price=500.0,
        min_results_before_fallback=2,
        allow_fallback=True,
    )
    assert meta.fallback_triggered is True
    assert meta.fallback_reason is not None
    assert len(meta.relaxed_filters) >= 1
    assert len(scored) >= 2
    assert all(s.product.category == "Sofas" for s in scored)
