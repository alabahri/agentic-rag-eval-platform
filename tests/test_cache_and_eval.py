from app.agent.rag_agent import AgenticRagService
from app.cache.semantic_cache import SemanticCache
from app.eval.dataset import SEED_DOCUMENTS
from app.eval.evaluator import run_evaluation
from app.observability.metrics import RagMetrics
from app.retrieval.embeddings import DeterministicHashEmbedder
from app.retrieval.hybrid_index import HybridSearchIndex


def test_semantic_cache_hit_ttl_and_tenant_isolation() -> None:
    clock = [1000.0]
    embedder = DeterministicHashEmbedder(dim=256)
    cache = SemanticCache(
        similarity_threshold=0.92,
        ttl_seconds=60,
        max_entries=10,
        now_fn=lambda: clock[0],
    )

    q_vec = embedder.embed("How does two-phase HITL approval work?")
    cache.set("tenant-a", "How does two-phase HITL approval work?", q_vec, {"status": "answered"})

    # Same tenant hits
    assert cache.get("tenant-a", q_vec) is not None
    # Different tenant misses cleanly
    assert cache.get("tenant-b", q_vec) is None
    # After TTL expires, entry evicts cleanly
    clock[0] += 61.0
    assert cache.get("tenant-a", q_vec) is None


def test_golden_eval_suite_meets_production_gates() -> None:
    embedder = DeterministicHashEmbedder(dim=256)
    index = HybridSearchIndex(embedder=embedder)
    for doc in SEED_DOCUMENTS:
        index.ingest_document(doc)

    rag = AgenticRagService(index=index, cache=SemanticCache(), metrics=RagMetrics())
    summary = run_evaluation(rag)

    assert summary.recall_at_5 >= 0.90
    assert summary.mrr >= 0.80
    assert summary.citation_precision == 1.0
    assert summary.faithfulness_score >= 0.90
    assert summary.refusal_accuracy == 1.0
