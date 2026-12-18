from fastapi.testclient import TestClient

from app.main import create_app


def test_fastapi_endpoints_ingest_query_stream_eval_and_metrics() -> None:
    app = create_app(seed_corpus=True)
    client = TestClient(app)

    health = client.get("/healthz")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    # Grounded query -> cache miss then cache hit
    q_body = {
        "query": "Why combine PostgreSQL tsvector BM25 with pgvector HNSW using Reciprocal Rank Fusion?",
        "tenant_id": "default",
    }
    first = client.post("/v1/query", json=q_body)
    assert first.status_code == 200
    first_json = first.json()
    assert first_json["status"] == "answered"
    assert first_json["cache_hit"] is False
    assert len(first_json["citations"]) >= 1

    second = client.post("/v1/query", json=q_body)
    assert second.status_code == 200
    assert second.json()["cache_hit"] is True

    # Out-of-domain query triggers zero-hallucination refusal
    refusal = client.post(
        "/v1/query",
        json={"query": "What is the recipe for sourdough croissants at high altitude?"},
    )
    assert refusal.status_code == 200
    assert refusal.json()["status"] == "insufficient_evidence"
    assert refusal.json()["citations"] == []

    # SSE stream endpoint
    with client.stream("POST", "/v1/query/stream", json=q_body) as resp:
        assert resp.status_code == 200
        body = "".join(resp.iter_text())
        assert "event: metadata" in body
        assert "event: token" in body
        assert "event: done" in body

    # Ingest new tenant document
    ingest = client.post(
        "/v1/documents/ingest",
        json={
            "doc_id": "custom-1",
            "title": "Tenant Custom SLA Policy",
            "content": "Custom SLA guarantees 99.99% uptime for webhook delivery pipelines.",
            "tenant_id": "vip-tenant",
        },
    )
    assert ingest.status_code == 201
    assert ingest.json()["chunks_indexed"] >= 1

    # Eval endpoint
    ev = client.post("/v1/eval/run")
    assert ev.status_code == 200
    assert ev.json()["refusal_accuracy"] == 1.0

    # Prometheus metrics endpoint
    prom = client.get("/metrics")
    assert prom.status_code == 200
    assert "rag_queries_total" in prom.text
    assert "rag_cache_hits_total 2" in prom.text
