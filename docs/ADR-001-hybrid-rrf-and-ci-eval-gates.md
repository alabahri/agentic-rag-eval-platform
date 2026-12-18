# ADR-001: Hybrid BM25 + Vector RRF Retrieval & CI Grounding Eval Gates

- **Status:** Accepted
- **Date:** 2026-12-18
- **Author:** Ala Bahri

---

## Context

Pure dense-vector RAG systems frequently miss exact error codes, identifiers (`pgvector`, `SELECT FOR UPDATE SKIP LOCKED`, `169.254.169.254`), and proper nouns, while pure keyword search fails on paraphrased intent. Additionally, RAG quality often degrades silently without regression gates in CI, and ungrounded queries risk fabricating citations.

---

## Decision

1. **Hybrid Retrieval with Reciprocal Rank Fusion (`app/retrieval/hybrid_index.py`):**
   - Combines Okapi BM25 (`k1=1.5`, `b=0.75`) + bigram phrase boost with L2-normalized dense embeddings via Reciprocal Rank Fusion (`RRF_k = 60`, `0.55 BM25 + 0.45 Vector`).
   - Production PostgreSQL schema ([`migrations/001_pgvector_schema.sql`](../migrations/001_pgvector_schema.sql)) pairs `pgvector` HNSW (`vector_cosine_ops`) with generated `tsvector` GIN indexes.

2. **Tenant-Isolated Semantic Cache (`app/cache/semantic_cache.py`):**
   - Caches grounded answers keyed by `tenant_id` using cosine similarity (`>= 0.92`), strict TTL expiration (`300s`), and LRU eviction to eliminate cross-tenant data leakage.

3. **Zero-Hallucination Refusal & Deterministic Eval CI Gate (`app/eval/`):**
   - Queries whose top fused evidence falls below confidence thresholds return `status="insufficient_evidence"` with `citations=[]`.
   - `python -m app.eval.run_eval` runs every CI build over answerable + unanswerable golden cases and fails the pipeline if `recall_at_5 < 0.90`, `faithfulness_score < 0.90`, or `refusal_accuracy < 1.0`.
