import asyncio
import json
import re
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass

from app.cache.semantic_cache import SemanticCache
from app.observability.metrics import RagMetrics
from app.retrieval.embeddings import tokenize
from app.retrieval.hybrid_index import HybridSearchIndex, RetrievedChunk


@dataclass(frozen=True, slots=True)
class CitationItem:
    chunk_id: str
    doc_id: str
    title: str
    rrf_score: float
    bm25_score: float
    vector_score: float
    excerpt: str


class AgenticRagService:
    """
    Grounded RAG synthesis pipeline:
    1. Semantic Cache lookup (cosine threshold + tenant isolation)
    2. Hybrid BM25 + Vector RRF retrieval
    3. Grounding threshold refusal guard (prevents ungrounded hallucination)
    4. Extractive evidence synthesis with inline [chunk_id] citations
    """

    def __init__(
        self,
        index: HybridSearchIndex,
        cache: SemanticCache,
        metrics: RagMetrics,
        min_confidence_score: float = 0.012,
        default_top_k: int = 5,
    ) -> None:
        self.index = index
        self.cache = cache
        self.metrics = metrics
        self.min_confidence_score = min_confidence_score
        self.default_top_k = default_top_k

    def _synthesize_grounded_answer(
        self,
        query: str,
        hits: list[RetrievedChunk],
    ) -> tuple[str, list[CitationItem]]:
        q_tokens = set(tokenize(query))
        primary_doc_id = hits[0].chunk.doc_id
        selected_sentences: list[str] = []
        citations: list[CitationItem] = []

        primary_hits = [h for h in hits if h.chunk.doc_id == primary_doc_id][:2]
        for hit in primary_hits:
            normalized = " ".join(hit.chunk.text.split())
            raw_sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", normalized) if s.strip()]
            scored_sents: list[tuple[int, int, str]] = []
            for idx, sent in enumerate(raw_sentences):
                overlap = len(q_tokens & set(tokenize(sent)))
                scored_sents.append((overlap, -idx, sent))
            scored_sents.sort(reverse=True)
            chosen_indices = sorted(-neg_idx for _, neg_idx, _ in scored_sents[:2])
            for sent_idx in chosen_indices:
                sent_text = raw_sentences[sent_idx]
                if not sent_text.endswith((".", "!", "?")):
                    sent_text = f"{sent_text}."
                selected_sentences.append(f"{sent_text} [{hit.chunk.chunk_id}]")

            citations.append(
                CitationItem(
                    chunk_id=hit.chunk.chunk_id,
                    doc_id=hit.chunk.doc_id,
                    title=hit.chunk.title,
                    rrf_score=hit.rrf_score,
                    bm25_score=hit.bm25_score,
                    vector_score=hit.vector_score,
                    excerpt=hit.chunk.text[:180],
                )
            )

        answer = " ".join(selected_sentences)
        return answer, citations

    def query(
        self,
        query: str,
        tenant_id: str = "default",
        category: str | None = None,
        top_k: int | None = None,
        use_cache: bool = True,
    ) -> dict:
        t0 = time.perf_counter()
        k = top_k or self.default_top_k
        q_vec = self.index.embedder.embed(query)

        if use_cache and category is None:
            cached = self.cache.get(tenant_id, q_vec)
            if cached is not None:
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                self.metrics.record_query(
                    cache_hit=True,
                    refused=(cached["status"] == "insufficient_evidence"),
                    latency_ms=latency_ms,
                )
                return {**cached, "cache_hit": True, "latency_ms": latency_ms}

        hits = self.index.search(query=query, tenant_id=tenant_id, category=category, top_k=k)
        top_hit = hits[0] if hits else None

        is_grounded = (
            top_hit is not None
            and top_hit.rrf_score >= self.min_confidence_score
            and (top_hit.bm25_score >= 0.45 or top_hit.vector_score >= 0.30)
        )

        if not is_grounded:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            refusal = {
                "status": "insufficient_evidence",
                "answer": (
                    "Insufficient verified evidence in the indexed knowledge base to answer this question "
                    "safely without speculation."
                ),
                "citations": [],
                "cache_hit": False,
                "latency_ms": latency_ms,
                "retrieved_doc_ids": [h.chunk.doc_id for h in hits],
            }
            self.metrics.record_query(cache_hit=False, refused=True, latency_ms=latency_ms)
            return refusal

        answer, citations = self._synthesize_grounded_answer(query, hits)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        payload = {
            "status": "answered",
            "answer": answer,
            "citations": [
                {
                    "chunk_id": c.chunk_id,
                    "doc_id": c.doc_id,
                    "title": c.title,
                    "rrf_score": c.rrf_score,
                    "bm25_score": c.bm25_score,
                    "vector_score": c.vector_score,
                    "excerpt": c.excerpt,
                }
                for c in citations
            ],
            "cache_hit": False,
            "latency_ms": latency_ms,
            "retrieved_doc_ids": [h.chunk.doc_id for h in hits],
        }

        if use_cache and category is None:
            self.cache.set(tenant_id, query, q_vec, payload)

        self.metrics.record_query(cache_hit=False, refused=False, latency_ms=latency_ms)
        return payload

    async def stream_query(
        self,
        query: str,
        tenant_id: str = "default",
        category: str | None = None,
        top_k: int | None = None,
    ) -> AsyncIterator[str]:
        result = self.query(query=query, tenant_id=tenant_id, category=category, top_k=top_k)
        meta = {
            "status": result["status"],
            "cache_hit": result["cache_hit"],
            "citations": result["citations"],
        }
        yield f"event: metadata\ndata: {json.dumps(meta)}\n\n"

        words = result["answer"].split(" ")
        for idx, word in enumerate(words):
            delta = word if idx == 0 else f" {word}"
            yield f"event: token\ndata: {json.dumps({'delta': delta})}\n\n"
            await asyncio.sleep(0)

        yield f"event: done\ndata: {json.dumps({'latency_ms': result['latency_ms']})}\n\n"
