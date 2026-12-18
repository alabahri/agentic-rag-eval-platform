import os

import pytest

from app.agent.rag_agent import AgenticRagService
from app.cache.semantic_cache import SemanticCache
from app.observability.metrics import RagMetrics
from app.retrieval.chunker import DocumentInput
from app.retrieval.embeddings import DeterministicHashEmbedder


@pytest.mark.skipif(
    not os.getenv("TEST_DATABASE_URL"),
    reason="TEST_DATABASE_URL not set; skipping PostgreSQL pgvector + RLS integration tests",
)
def test_pgvector_hnsw_hybrid_rrf_and_rls_isolation() -> None:
    from app.retrieval.pgvector_index import PgVectorHybridIndex

    dsn = os.environ["TEST_DATABASE_URL"]
    embedder = DeterministicHashEmbedder(dim=256)
    index = PgVectorHybridIndex(database_url=dsn, embedder=embedder)
    index.ensure_schema()

    index.ingest_document(
        DocumentInput(
            doc_id="pg-sec-alpha",
            title="Alpha Outbound SSRF Standard",
            tenant_id="tenant_alpha",
            category="security",
            content=(
                "Every webhook delivery service in tenant_alpha blocks RFC1918 networks, "
                "loopback interfaces, and cloud metadata IP 169.254.169.254 before dialing sockets."
            ),
        )
    )
    index.ingest_document(
        DocumentInput(
            doc_id="pg-sec-beta",
            title="Beta Confidential Vault Key Policy",
            tenant_id="tenant_beta",
            category="security",
            content=(
                "Secret rotation for tenant_beta runs every 24 hours across hardware HSM clusters "
                "and is strictly isolated from all external tenants."
            ),
        )
    )

    # DB-enforced FORCE ROW LEVEL SECURITY check (raw SELECT COUNT(*) with NO WHERE clause)
    assert index.count_visible_chunks("tenant_alpha") >= 1
    assert index.count_visible_chunks("tenant_beta") >= 1
    assert index.count_visible_chunks("tenant_gamma_empty") == 0

    # Alpha cannot retrieve Beta secrets via Hybrid FTS + pgvector RRF search
    cross_hits = index.search("hardware HSM clusters secret rotation", tenant_id="tenant_alpha")
    assert all(hit.chunk.tenant_id == "tenant_alpha" for hit in cross_hits)

    # Full grounded AgenticRagService backed by PostgreSQL pgvector
    rag = AgenticRagService(
        index=index,  # type: ignore[arg-type]
        cache=SemanticCache(),
        metrics=RagMetrics(),
    )
    res = rag.query("How are RFC1918 networks and metadata IP blocked?", tenant_id="tenant_alpha")
    assert res["status"] == "answered"
    assert "169.254.169.254" in res["answer"]
    assert res["citations"][0]["doc_id"] == "pg-sec-alpha"
