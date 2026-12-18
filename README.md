# Agentic RAG & Automated Evaluation Platform (`Python 3.12`)

[![CI](https://github.com/alabahri/agentic-rag-eval-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/alabahri/agentic-rag-eval-platform/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?style=flat-square&logo=fastapi&logoColor=white)
![pgvector](https://img.shields.io/badge/PostgreSQL-pgvector_HNSW_%2B_RLS-4169E1?style=flat-square&logo=postgresql&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-1E293B?style=flat-square)

Production-grade **Retrieval-Augmented Generation & Automated CI Evaluation Engine** built in Python 3.12 & FastAPI—combining **Hybrid BM25 + 256-dim Dense Vector search fused via Reciprocal Rank Fusion (RRF)**, **PostgreSQL `pgvector` HNSW + database-enforced `FORCE ROW LEVEL SECURITY`**, **tenant-isolated semantic response caching**, **grounding confidence refusal guards**, **SSE token streaming**, and an **automated 12-case golden evaluation suite (`Recall@5`, `MRR`, `Citation Precision`, `Faithfulness`, `Refusal Accuracy`)** designed to gate CI/CD deployments.

> **Dual Storage Engine:** Runs against an in-memory BM25 + Cosine RRF engine by default (`STORAGE_BACKEND=memory`) for deterministic micro-latency eval/benchmarks, or live **PostgreSQL + `pgvector` (`STORAGE_BACKEND=postgres`)** via [`PgVectorHybridIndex`](app/retrieval/pgvector_index.py) and [`migrations/001_pgvector_schema.sql`](migrations/001_pgvector_schema.sql), verified in CI against `pgvector/pgvector:pg16`.

---

## Core Engineering Highlights

- **Deterministic Sentence-Preserving Chunking & Deduplication:** Fixed-size overlapping chunks (`max_words=110`, `overlap_words=24`) split on sentence boundaries without breaking decimal metrics (`0.92`) or IPv4 literals (`169.254.169.254`), indexed by SHA-256 content hashes.
- **Hybrid BM25 + Dense Vector Fusion (RRF):** Combines sparse Okapi BM25 term matching (`k1=1.5`, `b=0.75`) and L2-normalized 256-dim dense semantic vectors via Reciprocal Rank Fusion (`k=60`, dense weight `0.60` + lexical weight `0.40`).
- **Strict Tenant & Category Isolation:** Every retrieval query and semantic cache lookup enforces hard `tenant_id` (plus optional `category`) partitioning—preventing cross-tenant data or cache leakage by construction.
- **Semantic Response Cache with TTL:** Caches grounded responses using cosine similarity thresholds (`0.93`) and configurable TTL windows, tracking hit ratios in Prometheus metrics.
- **Evidence-Grounded Synthesis & Refusal Guard:** Anchors extractive answers to primary-document chunks with inline `[chunk_id]` citations and deterministically emits `insufficient_evidence` refusals below the RRF confidence threshold (`0.012`), blocking ungrounded hallucination.
- **CI Quality Gate (`app.eval.run_eval`):** Fails builds automatically if `Recall@5 < 0.90`, `Citation Precision < 0.85`, `Faithfulness < 0.85`, or `Refusal Accuracy < 1.00`.

---

## Architecture Flow

```mermaid
flowchart LR
    Q["POST /v1/query\n& /v1/query/stream (SSE)"] --> C{"Tenant-Isolated\nSemantic Cache"}
    C -- "cos >= 0.93 & TTL valid" --> HIT["Cached Grounded Response\n+ Inline Citations"]
    C -- "Miss" --> HYB["Hybrid Retriever\n(BM25 + Dense Vector)"]
    HYB --> RRF["Reciprocal Rank Fusion\n(k=60, tenant/category filter)"]
    RRF --> GUARD{"RRF Score\n>= 0.012?"}
    GUARD -- "No" --> REF["insufficient_evidence\n(Hallucination Refusal)"]
    GUARD -- "Yes" --> SYN["Grounded Sentence Synthesis\n+ [chunk_id] Citations"]
    SYN --> C
    EVAL["CI Golden Eval (12 Cases)\nRecall@5 | MRR | Faithfulness"] -.->|"Enforces Gate"| HYB
```

---

## Verified Benchmark & Automated Eval Results

Measured inside the `python:3.12-slim` Docker container (`docker run --rm agentic-rag-eval-test`):

### 1. Automated CI Golden Evaluation Suite (`python -m app.eval.run_eval`)

| Metric | Measured Result | CI Gate Threshold | Status |
|---|---|---|---|
| **Total Eval Cases** | `12` (`10` answerable, `2` refusal) | `12` | **PASS** |
| **Recall@5** | **`1.0000`** | `>= 0.90` | **PASS** |
| **Mean Reciprocal Rank (MRR)** | **`1.0000`** | — | **PASS** |
| **Citation Precision** | **`1.0000`** | `>= 0.85` | **PASS** |
| **Faithfulness Score** | **`1.0000`** | `>= 0.85` | **PASS** |
| **Refusal Accuracy** | **`1.0000`** | `>= 1.00` | **PASS** |
| **Avg Eval Query Latency** | **`0.362 ms`** | — | **PASS** |

### 2. Retrieval Throughput Benchmark (`python benchmarks/retrieval_bench.py`)

| Workload (`1,000` Chunks, `1,000` Queries) | Throughput | p50 Latency | p95 Latency | p99 Latency |
|---|---|---|---|---|
| **Hybrid BM25 + 256d Vector + RRF** | **`45.0 queries/sec`** | **`20.849 ms`** | **`29.815 ms`** | **`45.645 ms`** |

- **Linter & Test Suite:** `ruff check app tests benchmarks` (**0 issues**), `pytest -v` (**5 passed unit/E2E tests** locally; `test_pgvector_hnsw_hybrid_rrf_and_rls_isolation` executes live in GitHub Actions against `pgvector/pgvector:pg16`).

---

## API Surface

| Method & Path | Description |
|---|---|
| `POST /v1/documents/ingest` | Chunks, hashes, and indexes multi-tenant documents into Hybrid BM25 + Vector store |
| `POST /v1/query` | Executes cache check -> hybrid RRF search -> grounded response with `[chunk_id]` citations |
| `POST /v1/query/stream` | Streams grounded tokens and citation metadata over Server-Sent Events (`text/event-stream`) |
| `POST /v1/eval/run` | Runs the 12-case golden evaluation suite on demand and returns pass/fail diagnostics |
| `GET /metrics` | Exports Prometheus-format query, cache hit/miss, refusal, and retrieval latency metrics |
| `GET /healthz` | Service liveness & index chunk count health check |

---

## Quick Start

```bash
# 1. Run linter, unit/E2E tests, CI eval gate, and benchmark in Docker
docker build -t agentic-rag-eval-test .
docker run --rm agentic-rag-eval-test sh -c "ruff check app tests benchmarks && pytest -v && python -m app.eval.run_eval && python benchmarks/retrieval_bench.py"

# 2. Or launch the full API + pgvector stack with Docker Compose
docker compose up --build
```

---

## Design Decisions & Tradeoffs

See [`docs/ADR-001-hybrid-rrf-and-ci-eval-gates.md`](docs/ADR-001-hybrid-rrf-and-ci-eval-gates.md) for the rationale behind RRF fusion over weighted raw scores, tenant-partitioned semantic caching, and CI evaluation gates.

## License

[MIT](LICENSE)
