class RagMetrics:
    def __init__(self) -> None:
        self.queries_total = 0
        self.cache_hits_total = 0
        self.refusals_total = 0
        self.documents_ingested_total = 0
        self.query_latency_ms_sum = 0.0

    def record_query(self, *, cache_hit: bool, refused: bool, latency_ms: float) -> None:
        self.queries_total += 1
        self.query_latency_ms_sum += latency_ms
        if cache_hit:
            self.cache_hits_total += 1
        if refused:
            self.refusals_total += 1

    def record_ingest(self, chunks: int = 1) -> None:
        self.documents_ingested_total += chunks

    def render_prometheus_text(self) -> str:
        lines = [
            "# HELP rag_queries_total Total RAG queries processed.",
            "# TYPE rag_queries_total counter",
            f"rag_queries_total {self.queries_total}",
            "# HELP rag_cache_hits_total Total queries served from semantic cache.",
            "# TYPE rag_cache_hits_total counter",
            f"rag_cache_hits_total {self.cache_hits_total}",
            "# HELP rag_refusals_total Total ungrounded queries refused cleanly.",
            "# TYPE rag_refusals_total counter",
            f"rag_refusals_total {self.refusals_total}",
            "# HELP rag_documents_ingested_total Total chunks indexed.",
            "# TYPE rag_documents_ingested_total counter",
            f"rag_documents_ingested_total {self.documents_ingested_total}",
            "# HELP rag_query_latency_ms_sum Cumulative RAG query latency in ms.",
            "# TYPE rag_query_latency_ms_sum counter",
            f"rag_query_latency_ms_sum {self.query_latency_ms_sum:.3f}",
        ]
        return "\n".join(lines) + "\n"
