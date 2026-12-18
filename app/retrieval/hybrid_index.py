import math
from collections import Counter
from dataclasses import dataclass

from app.retrieval.chunker import DocumentChunk, DocumentInput, chunk_document
from app.retrieval.embeddings import EmbeddingProvider, cosine_similarity, tokenize


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    chunk: DocumentChunk
    rrf_score: float
    bm25_score: float
    vector_score: float
    bm25_rank: int | None
    vector_rank: int | None


class HybridSearchIndex:
    """
    In-memory Hybrid Retrieval Engine mirroring PostgreSQL tsvector BM25 + pgvector cosine RRF.
    """

    def __init__(
        self,
        embedder: EmbeddingProvider,
        rrf_k: int = 60,
        bm25_weight: float = 0.55,
        vector_weight: float = 0.45,
        chunk_size: int = 420,
        chunk_overlap: int = 60,
    ) -> None:
        self.embedder = embedder
        self.rrf_k = rrf_k
        self.bm25_weight = bm25_weight
        self.vector_weight = vector_weight
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        self._chunks: list[DocumentChunk] = []
        self._chunk_tokens: list[list[str]] = []
        self._chunk_tf: list[Counter[str]] = []
        self._chunk_vectors: list[list[float]] = []
        self._doc_freq: Counter[str] = Counter()

    @property
    def chunk_count(self) -> int:
        return len(self._chunks)

    def ingest_document(self, doc: DocumentInput) -> list[DocumentChunk]:
        created = chunk_document(doc, chunk_size=self.chunk_size, overlap=self.chunk_overlap)
        for ch in created:
            searchable = f"{ch.title} {ch.category} {ch.text}"
            toks = tokenize(searchable)
            tf = Counter(toks)
            vec = self.embedder.embed(searchable)

            self._chunks.append(ch)
            self._chunk_tokens.append(toks)
            self._chunk_tf.append(tf)
            self._chunk_vectors.append(vec)
            for unique_tok in tf:
                self._doc_freq[unique_tok] += 1
        return created

    def search(
        self,
        query: str,
        tenant_id: str = "default",
        category: str | None = None,
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        q_tokens = tokenize(query)
        q_vec = self.embedder.embed(query)

        candidate_indices = [
            i
            for i, ch in enumerate(self._chunks)
            if ch.tenant_id == tenant_id and (category is None or ch.category == category)
        ]
        if not candidate_indices or not q_tokens:
            return []

        n_docs = len(candidate_indices)
        avg_dl = sum(len(self._chunk_tokens[i]) for i in candidate_indices) / max(1, n_docs)
        k1 = 1.5
        b = 0.75

        bm25_scores: dict[int, float] = {}
        vector_scores: dict[int, float] = {}

        for idx in candidate_indices:
            tf = self._chunk_tf[idx]
            dl = len(self._chunk_tokens[idx])
            score = 0.0
            for qt in q_tokens:
                f = tf.get(qt, 0)
                if f == 0:
                    continue
                df = self._doc_freq.get(qt, 0)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                denom = f + k1 * (1.0 - b + b * (dl / max(1.0, avg_dl)))
                score += idf * (f * (k1 + 1.0)) / denom

            # Exact bigram phrase boost when multi-word terms match
            if len(q_tokens) >= 2:
                lower_text = self._chunks[idx].text.lower() + " " + self._chunks[idx].title.lower()
                for i in range(len(q_tokens) - 1):
                    if f"{q_tokens[i]} {q_tokens[i + 1]}" in lower_text:
                        score += 0.35

            bm25_scores[idx] = score
            vector_scores[idx] = cosine_similarity(q_vec, self._chunk_vectors[idx])

        bm25_ranked = sorted(
            [i for i in candidate_indices if bm25_scores[i] > 0.0],
            key=lambda i: bm25_scores[i],
            reverse=True,
        )
        vector_ranked = sorted(
            [i for i in candidate_indices if vector_scores[i] > 0.05],
            key=lambda i: vector_scores[i],
            reverse=True,
        )

        bm25_rank_map = {idx: rank for rank, idx in enumerate(bm25_ranked, start=1)}
        vector_rank_map = {idx: rank for rank, idx in enumerate(vector_ranked, start=1)}

        all_matched = set(bm25_rank_map) | set(vector_rank_map)
        fused: list[RetrievedChunk] = []

        for idx in all_matched:
            b_rank = bm25_rank_map.get(idx)
            v_rank = vector_rank_map.get(idx)
            rrf = 0.0
            if b_rank is not None:
                rrf += self.bm25_weight * (1.0 / (self.rrf_k + b_rank))
            if v_rank is not None:
                rrf += self.vector_weight * (1.0 / (self.rrf_k + v_rank))

            fused.append(
                RetrievedChunk(
                    chunk=self._chunks[idx],
                    rrf_score=round(rrf, 6),
                    bm25_score=round(bm25_scores[idx], 4),
                    vector_score=round(vector_scores[idx], 4),
                    bm25_rank=b_rank,
                    vector_rank=v_rank,
                )
            )

        fused.sort(key=lambda r: (r.rrf_score, r.bm25_score, r.vector_score), reverse=True)
        return fused[:top_k]
