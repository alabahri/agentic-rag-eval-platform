from pathlib import Path

import psycopg

from app.retrieval.chunker import DocumentChunk, DocumentInput, chunk_document
from app.retrieval.embeddings import EmbeddingProvider
from app.retrieval.hybrid_index import RetrievedChunk

MIGRATION_PATH = Path(__file__).resolve().parents[2] / "migrations" / "001_pgvector_schema.sql"


def format_pgvector(vec: list[float]) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in vec) + "]"


class PgVectorHybridIndex:
    """
    PostgreSQL + pgvector HNSW + tsvector GIN hybrid retrieval store
    enforcing non-superuser Row-Level Security (`FORCE ROW LEVEL SECURITY`).
    """

    def __init__(
        self,
        database_url: str,
        embedder: EmbeddingProvider,
        rrf_k: int = 60,
        bm25_weight: float = 0.55,
        vector_weight: float = 0.45,
        chunk_size: int = 420,
        chunk_overlap: int = 60,
    ) -> None:
        self.database_url = database_url
        self.embedder = embedder
        self.rrf_k = rrf_k
        self.bm25_weight = bm25_weight
        self.vector_weight = vector_weight
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def _connect(self, *, autocommit: bool = False) -> psycopg.Connection:
        return psycopg.connect(self.database_url, autocommit=autocommit)

    def ensure_schema(self) -> None:
        ddl = MIGRATION_PATH.read_text(encoding="utf-8")
        with self._connect(autocommit=True) as conn:
            with conn.cursor() as cur:
                cur.execute(ddl)
                while cur.nextset():
                    pass

    @property
    def chunk_count(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) FROM document_chunks").fetchone()
            return int(row[0]) if row else 0

    def ingest_document(self, doc: DocumentInput) -> list[DocumentChunk]:
        created = chunk_document(doc, chunk_size=self.chunk_size, overlap=self.chunk_overlap)
        with self._connect() as conn:
            with conn.transaction():
                conn.execute("SET LOCAL ROLE rag_app")
                conn.execute("SELECT set_config('app.current_tenant', %s, true)", (doc.tenant_id,))
                conn.execute(
                    """
                    INSERT INTO documents (doc_id, tenant_id, title, category)
                    VALUES (%s, %s, %s, %s)
                    ON CONFLICT (doc_id) DO UPDATE
                    SET title = EXCLUDED.title, category = EXCLUDED.category
                    """,
                    (doc.doc_id, doc.tenant_id, doc.title, doc.category),
                )
                for ch in created:
                    searchable = f"{ch.title} {ch.category} {ch.text}"
                    vec_literal = format_pgvector(self.embedder.embed(searchable))
                    conn.execute(
                        """
                        INSERT INTO document_chunks
                          (chunk_id, doc_id, tenant_id, category, chunk_index, content, content_sha256, embedding)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s::vector)
                        ON CONFLICT (chunk_id) DO UPDATE
                        SET content = EXCLUDED.content,
                            content_sha256 = EXCLUDED.content_sha256,
                            embedding = EXCLUDED.embedding
                        """,
                        (
                            ch.chunk_id,
                            ch.doc_id,
                            ch.tenant_id,
                            ch.category,
                            ch.chunk_index,
                            ch.text,
                            ch.content_sha256,
                            vec_literal,
                        ),
                    )
        return created

    def count_visible_chunks(self, tenant_id: str) -> int:
        """
        Queries document_chunks WITHOUT any WHERE tenant_id filter, proving that
        PostgreSQL FORCE ROW LEVEL SECURITY isolates tenants at the database engine layer.
        """
        with self._connect() as conn:
            with conn.transaction():
                conn.execute("SET LOCAL ROLE rag_app")
                conn.execute("SELECT set_config('app.current_tenant', %s, true)", (tenant_id,))
                row = conn.execute("SELECT COUNT(*) FROM document_chunks").fetchone()
                return int(row[0]) if row else 0

    def search(
        self,
        query: str,
        tenant_id: str = "default",
        category: str | None = None,
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        q_vec = format_pgvector(self.embedder.embed(query))
        candidate_pool = max(top_k * 4, 25)

        sql = """
        WITH dense AS (
          SELECT
            c.chunk_id,
            (1.0 - (c.embedding <=> %s::vector))::float8 AS vector_score,
            ROW_NUMBER() OVER (ORDER BY c.embedding <=> %s::vector ASC) AS vector_rank
          FROM document_chunks c
          WHERE (%s::text IS NULL OR c.category = %s::text)
          ORDER BY c.embedding <=> %s::vector ASC
          LIMIT %s
        ),
        lexical AS (
          SELECT
            c.chunk_id,
            (1.0 + ts_rank(c.tsv, plainto_tsquery('english', %s)) * 10.0)::float8 AS bm25_score,
            ROW_NUMBER() OVER (
              ORDER BY ts_rank(c.tsv, plainto_tsquery('english', %s)) DESC
            ) AS bm25_rank
          FROM document_chunks c
          WHERE (%s::text IS NULL OR c.category = %s::text)
            AND c.tsv @@ plainto_tsquery('english', %s)
          ORDER BY bm25_score DESC
          LIMIT %s
        ),
        fused AS (
          SELECT
            COALESCE(d.chunk_id, l.chunk_id) AS chunk_id,
            COALESCE(l.bm25_score, 0.0)::float8 AS bm25_score,
            COALESCE(d.vector_score, 0.0)::float8 AS vector_score,
            l.bm25_rank,
            d.vector_rank,
            (
              COALESCE(%s::float8 / (%s::int + l.bm25_rank), 0.0) +
              COALESCE(%s::float8 / (%s::int + d.vector_rank), 0.0)
            )::float8 AS rrf_score
          FROM dense d
          FULL OUTER JOIN lexical l ON d.chunk_id = l.chunk_id
        )
        SELECT
          c.chunk_id, c.doc_id, d.title, c.tenant_id, c.category,
          c.chunk_index, c.content, c.content_sha256,
          f.rrf_score, f.bm25_score, f.vector_score, f.bm25_rank, f.vector_rank
        FROM fused f
        JOIN document_chunks c ON c.chunk_id = f.chunk_id
        JOIN documents d ON d.doc_id = c.doc_id
        ORDER BY f.rrf_score DESC
        LIMIT %s
        """

        params = (
            q_vec,
            q_vec,
            category,
            category,
            q_vec,
            candidate_pool,
            query,
            query,
            category,
            category,
            query,
            candidate_pool,
            self.bm25_weight,
            self.rrf_k,
            self.vector_weight,
            self.rrf_k,
            top_k,
        )

        with self._connect() as conn:
            with conn.transaction():
                conn.execute("SET LOCAL ROLE rag_app")
                conn.execute("SELECT set_config('app.current_tenant', %s, true)", (tenant_id,))
                rows = conn.execute(sql, params).fetchall()

        results: list[RetrievedChunk] = []
        for row in rows:
            ch = DocumentChunk(
                chunk_id=row[0],
                doc_id=row[1],
                title=row[2],
                tenant_id=row[3],
                category=row[4],
                chunk_index=int(row[5]),
                text=row[6],
                content_sha256=row[7],
            )
            results.append(
                RetrievedChunk(
                    chunk=ch,
                    rrf_score=round(float(row[8]), 6),
                    bm25_score=round(float(row[9]), 6),
                    vector_score=round(float(row[10]), 6),
                    bm25_rank=int(row[11]) if row[11] is not None else None,
                    vector_rank=int(row[12]) if row[12] is not None else None,
                )
            )
        return results
