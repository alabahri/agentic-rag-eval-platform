import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.retrieval.chunker import DocumentInput
from app.retrieval.embeddings import DeterministicHashEmbedder
from app.retrieval.hybrid_index import HybridSearchIndex


def percentile(values: list[float], p: float) -> float:
    idx = min(len(values) - 1, int((p / 100.0) * len(values)))
    return values[idx]


def main() -> None:
    embedder = DeterministicHashEmbedder(dim=256)
    index = HybridSearchIndex(embedder=embedder, rrf_k=60)

    topics = [
        ("security", "RBAC policy verification, SSRF IPv6 guards, and HMAC audit chains."),
        ("retrieval", "PostgreSQL pgvector HNSW cosine indexes combined with tsvector BM25 RRF."),
        ("distributed", "Transactional outbox SELECT FOR UPDATE SKIP LOCKED and DLQ retries."),
        ("fintech", "Integer micro-USD double-entry debit credit ledger with zero drift."),
        ("cache", "Tenant-isolated semantic cache with 0.92 cosine threshold and 300s TTL."),
    ]

    for i in range(1000):
        cat, desc = topics[i % len(topics)]
        index.ingest_document(
            DocumentInput(
                doc_id=f"bench-doc-{i}",
                title=f"Architecture Spec {i} ({cat})",
                category=cat,
                content=f"Document {i}: {desc} Partition key shard-{i % 16}.",
            )
        )

    queries = [
        "How does pgvector HNSW combine with BM25 RRF?",
        "Preventing negative balance in micro-USD double-entry ledger",
        "SSRF IPv6 guards and HMAC SHA-256 audit chains",
        "Transactional outbox SELECT FOR UPDATE SKIP LOCKED DLQ",
        "Tenant isolated semantic cache 0.92 cosine threshold",
    ]

    iterations = 1000
    latencies: list[float] = []

    for i in range(50):
        index.search(queries[i % len(queries)], top_k=5)

    t0 = time.perf_counter()
    for i in range(iterations):
        s = time.perf_counter()
        hits = index.search(queries[i % len(queries)], top_k=5)
        if not hits:
            raise RuntimeError("Expected non-empty hybrid search results")
        latencies.append((time.perf_counter() - s) * 1000.0)
    total_ms = (time.perf_counter() - t0) * 1000.0

    latencies.sort()
    qps = iterations / (total_ms / 1000.0)
    print("=== Hybrid BM25 + 256d Vector + RRF Search Benchmark ===")
    print(f"Indexed Chunks: {index.chunk_count} | Queries Executed: {iterations}")
    print(f"Total Time: {total_ms:.1f} ms | Throughput: {qps:.1f} queries/sec")
    print(
        f"Latency: p50={percentile(latencies, 50):.3f}ms | "
        f"p95={percentile(latencies, 95):.3f}ms | p99={percentile(latencies, 99):.3f}ms"
    )


if __name__ == "__main__":
    main()
