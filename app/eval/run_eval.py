import sys

from app.agent.rag_agent import AgenticRagService
from app.cache.semantic_cache import SemanticCache
from app.config import get_settings
from app.eval.dataset import SEED_DOCUMENTS
from app.eval.evaluator import run_evaluation
from app.observability.metrics import RagMetrics
from app.retrieval.embeddings import DeterministicHashEmbedder
from app.retrieval.hybrid_index import HybridSearchIndex


def main() -> int:
    settings = get_settings()
    embedder = DeterministicHashEmbedder(dim=settings.vector_dim)
    index = HybridSearchIndex(
        embedder=embedder,
        rrf_k=settings.rrf_k,
        bm25_weight=settings.bm25_weight,
        vector_weight=settings.vector_weight,
    )
    for doc in SEED_DOCUMENTS:
        index.ingest_document(doc)

    rag = AgenticRagService(
        index=index,
        cache=SemanticCache(),
        metrics=RagMetrics(),
        min_confidence_score=settings.min_confidence_score,
        default_top_k=settings.default_top_k,
    )
    summary = run_evaluation(rag)

    print("=== Automated RAG & Grounding Evaluation Report ===")
    print(f"Total Cases: {summary.total_cases} ({summary.answerable_cases} answerable, {summary.unanswerable_cases} refusal)")
    print(f"Recall@5:           {summary.recall_at_5:.4f}")
    print(f"MRR:                {summary.mrr:.4f}")
    print(f"Citation Precision: {summary.citation_precision:.4f}")
    print(f"Faithfulness Score: {summary.faithfulness_score:.4f}")
    print(f"Refusal Accuracy:   {summary.refusal_accuracy:.4f}")
    print(f"Avg Query Latency:  {summary.avg_latency_ms:.3f} ms")

    for row in summary.per_case:
        print(f"  - {row}")

    if summary.recall_at_5 < 0.90 or summary.faithfulness_score < 0.90 or summary.refusal_accuracy < 1.0:
        print("EVAL QUALITY GATE FAILED!", file=sys.stderr)
        return 1
    print("EVAL QUALITY GATE PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
