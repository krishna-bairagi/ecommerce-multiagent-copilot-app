"""End-to-end tests for FastAPI REST endpoints."""

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_endpoint() -> None:
    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["catalog_count"] >= 24
    assert "Sofas" in body["categories"]


def test_list_and_filter_products_endpoint() -> None:
    res = client.get("/api/products", params={"category": "Lighting", "style": "Scandinavian"})
    assert res.status_code == 200
    body = res.json()
    assert len(body["products"]) >= 2
    assert all(p["category"] == "Lighting" and p["style"] == "Scandinavian" for p in body["products"])


def test_get_single_product_and_404() -> None:
    ok_res = client.get("/api/products/SOF-SCA-002")
    assert ok_res.status_code == 200
    assert ok_res.json()["sku"] == "SOF-SCA-002"

    miss_res = client.get("/api/products/DOES-NOT-EXIST")
    assert miss_res.status_code == 404


def test_compare_endpoint_success_and_validation() -> None:
    res = client.post(
        "/api/compare",
        json={"skus": ["LGT-SCA-001", "LGT-SCA-002", "LGT-MCM-003"]},
    )
    assert res.status_code == 200
    body = res.json()
    assert len(body["skus"]) == 3
    assert body["best_value_sku"] in body["skus"]
    assert len(body["rows"]) >= 6

    bad_res = client.post("/api/compare", json={"skus": ["LGT-SCA-001", "UNKNOWN-999"]})
    assert bad_res.status_code == 404


def test_chat_and_session_summary_endpoints() -> None:
    session_id = "api-e2e-session"
    chat_res = client.post(
        "/api/chat",
        json={
            "session_id": session_id,
            "message": "Design a cozy minimalist living room",
            "selected_skus": [],
        },
    )
    assert chat_res.status_code == 200
    chat_body = chat_res.json()
    assert chat_body["intent"] == "room_design"
    assert chat_body["room_recommendation"] is not None
    assert chat_body["guardrails"]["allowed"] is True
    assert len(chat_body["agent_trace"]) >= 4

    summary_res = client.get(f"/api/sessions/{session_id}/summary")
    assert summary_res.status_code == 200
    summary_body = summary_res.json()
    assert summary_body["session_id"] == session_id
    assert summary_body["turn_count"] >= 1
    assert "Minimalist" in summary_body["summary"]
