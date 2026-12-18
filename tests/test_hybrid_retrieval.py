from app.retrieval.chunker import DocumentInput, chunk_document
from app.retrieval.embeddings import DeterministicHashEmbedder
from app.retrieval.hybrid_index import HybridSearchIndex


def test_chunker_preserves_boundaries_and_hashes() -> None:
    doc = DocumentInput(
        doc_id="doc-1",
        title="Testing Chunker",
        content=("First paragraph sentence.\n\nSecond paragraph details. " * 12).strip(),
    )
    chunks = chunk_document(doc, chunk_size=120, overlap=25)
    assert len(chunks) > 2
    assert chunks[0].chunk_id == "doc-1#c0"
    assert len({c.content_sha256 for c in chunks}) == len(chunks)


def test_hybrid_search_enforces_tenant_and_category_isolation() -> None:
    index = HybridSearchIndex(embedder=DeterministicHashEmbedder(dim=256))
    index.ingest_document(
        DocumentInput(
            doc_id="t1-sec",
            title="Tenant A Security Runbook",
            tenant_id="tenant-a",
            category="security",
            content="Rotate HMAC secrets every 90 days and block SSRF 169.254.169.254.",
        )
    )
    index.ingest_document(
        DocumentInput(
            doc_id="t2-sec",
            title="Tenant B Security Runbook",
            tenant_id="tenant-b",
            category="security",
            content="Tenant B uses separate KMS keys and private VPC endpoints.",
        )
    )

    hits_a = index.search("HMAC SSRF 169.254.169.254", tenant_id="tenant-a")
    assert len(hits_a) == 1
    assert hits_a[0].chunk.doc_id == "t1-sec"

    hits_b_cross = index.search("HMAC SSRF 169.254.169.254", tenant_id="tenant-b")
    assert all(h.chunk.tenant_id == "tenant-b" for h in hits_b_cross)

    cat_miss = index.search("HMAC SSRF", tenant_id="tenant-a", category="billing")
    assert cat_miss == []
