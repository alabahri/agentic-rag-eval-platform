from dataclasses import asdict

from fastapi import FastAPI
from fastapi.responses import PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field

from app.agent.rag_agent import AgenticRagService
from app.cache.semantic_cache import SemanticCache
from app.config import get_settings
from app.eval.dataset import SEED_DOCUMENTS
from app.eval.evaluator import run_evaluation
from app.observability.metrics import RagMetrics
from app.retrieval.chunker import DocumentInput
from app.retrieval.embeddings import DeterministicHashEmbedder
from app.retrieval.hybrid_index import HybridSearchIndex


class IngestRequest(BaseModel):
    doc_id: str = Field(min_length=1, max_length=128)
    title: str = Field(min_length=1, max_length=240)
    content: str = Field(min_length=1)
    tenant_id: str = Field(default="default", min_length=1, max_length=64)
    category: str = Field(default="engineering", min_length=1, max_length=64)


class QueryRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    tenant_id: str = Field(default="default", min_length=1, max_length=64)
    category: str | None = None
    top_k: int = Field(default=5, ge=1, le=20)
    use_cache: bool = True


def create_app(*, seed_corpus: bool = True) -> FastAPI:
    settings = get_settings()
    embedder = DeterministicHashEmbedder(dim=settings.vector_dim)
    if settings.storage_backend.lower() == "postgres":
        from app.retrieval.pgvector_index import PgVectorHybridIndex

        index = PgVectorHybridIndex(
            database_url=settings.database_url,
            embedder=embedder,
            rrf_k=settings.rrf_k,
            bm25_weight=settings.bm25_weight,
            vector_weight=settings.vector_weight,
            chunk_size=settings.chunk_size_chars,
            chunk_overlap=settings.chunk_overlap_chars,
        )
        index.ensure_schema()
    else:
        index = HybridSearchIndex(
            embedder=embedder,
            rrf_k=settings.rrf_k,
            bm25_weight=settings.bm25_weight,
            vector_weight=settings.vector_weight,
            chunk_size=settings.chunk_size_chars,
            chunk_overlap=settings.chunk_overlap_chars,
        )
    cache = SemanticCache(
        similarity_threshold=settings.cache_similarity_threshold,
        ttl_seconds=settings.cache_ttl_seconds,
        max_entries=settings.cache_max_entries,
    )
    metrics = RagMetrics()
    rag = AgenticRagService(
        index=index,
        cache=cache,
        metrics=metrics,
        min_confidence_score=settings.min_confidence_score,
        default_top_k=settings.default_top_k,
    )

    if seed_corpus:
        for doc in SEED_DOCUMENTS:
            chunks = index.ingest_document(doc)
            metrics.record_ingest(len(chunks))

    app = FastAPI(title="Agentic RAG & Eval Platform", version="1.0.0")
    app.state.rag = rag
    app.state.index = index
    app.state.cache = cache
    app.state.metrics = metrics

    @app.get("/healthz")
    def healthz() -> dict:
        return {"status": "ok", "indexed_chunks": index.chunk_count}

    @app.get("/metrics", response_class=PlainTextResponse)
    def prometheus_metrics() -> str:
        return metrics.render_prometheus_text()

    @app.post("/v1/documents/ingest", status_code=201)
    def ingest_document(req: IngestRequest) -> dict:
        chunks = index.ingest_document(
            DocumentInput(
                doc_id=req.doc_id,
                title=req.title,
                content=req.content,
                tenant_id=req.tenant_id,
                category=req.category,
            )
        )
        metrics.record_ingest(len(chunks))
        cache.clear()
        return {"doc_id": req.doc_id, "chunks_indexed": len(chunks), "total_chunks": index.chunk_count}

    @app.post("/v1/query")
    def query_rag(req: QueryRequest) -> dict:
        return rag.query(
            query=req.query,
            tenant_id=req.tenant_id,
            category=req.category,
            top_k=req.top_k,
            use_cache=req.use_cache,
        )

    @app.post("/v1/query/stream")
    def stream_rag(req: QueryRequest) -> StreamingResponse:
        return StreamingResponse(
            rag.stream_query(
                query=req.query,
                tenant_id=req.tenant_id,
                category=req.category,
                top_k=req.top_k,
            ),
            media_type="text/event-stream",
        )

    @app.post("/v1/eval/run")
    def execute_eval() -> dict:
        summary = run_evaluation(rag)
        return asdict(summary)

    return app


app = create_app()
