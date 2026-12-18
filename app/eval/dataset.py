from dataclasses import dataclass

from app.retrieval.chunker import DocumentInput


@dataclass(frozen=True, slots=True)
class EvalCase:
    case_id: str
    question: str
    answerable: bool
    expected_doc_id: str | None
    expected_keywords: tuple[str, ...]


SEED_DOCUMENTS: list[DocumentInput] = [
    DocumentInput(
        doc_id="auth_rbac",
        title="RBAC & Two-Phase HITL Approvals for MCP Tools",
        category="security",
        content=(
            "Every MCP tool invocation passes through role-based access control mapping readonly_agent, "
            "ops_agent, and senior_approver roles to read, write_safe, and write_critical risk tiers.\n\n"
            "Critical mutations require two-phase human-in-the-loop approval bound to a canonical SHA-256 "
            "argument hash. Self-approval is strictly forbidden under four-eyes separation."
        ),
    ),
    DocumentInput(
        doc_id="pgvector_hnsw",
        title="Hybrid PostgreSQL pgvector HNSW & BM25 Retrieval",
        category="retrieval",
        content=(
            "Production RAG pipelines combine PostgreSQL tsvector GIN lexical matching with pgvector HNSW "
            "cosine similarity indexes using vector_cosine_ops.\n\n"
            "Reciprocal Rank Fusion merges lexical BM25 ranks and dense vector ranks with smoothing constant "
            "k equals 60 so exact error codes and semantic paraphrases both rank near the top."
        ),
    ),
    DocumentInput(
        doc_id="webhook_outbox",
        title="Transactional Outbox & Exponential Backoff DLQ",
        category="distributed_systems",
        content=(
            "Webhook delivery reliability depends on the PostgreSQL transactional outbox pattern using "
            "SELECT FOR UPDATE SKIP LOCKED to coordinate concurrent worker goroutines.\n\n"
            "Transient 5xx and 429 failures retry with exponential backoff before routing unrecoverable 4xx "
            "payloads into a Dead-Letter Queue for operator replay."
        ),
    ),
    DocumentInput(
        doc_id="redis_semantic_cache",
        title="Tenant-Isolated Redis Semantic Caching",
        category="performance",
        content=(
            "Semantic caching stores query embeddings in Redis and returns cached grounded answers whenever "
            "cosine similarity meets or exceeds 0.92 within a 300-second TTL.\n\n"
            "Cache keys are partitioned strictly by tenant_id to prevent cross-tenant data leakage."
        ),
    ),
    DocumentInput(
        doc_id="llm_guardrails",
        title="Prompt-Injection Isolation & SSRF Defenses",
        category="security",
        content=(
            "Untrusted external documents must be isolated from system instructions to neutralize prompt "
            "injection attacks targeting tool invocations.\n\n"
            "Outbound HTTP fetchers enforce SSRF guards blocking RFC1918 private networks, localhost, "
            "169.254.169.254 cloud metadata endpoints, and IPv4-mapped IPv6 hex addresses."
        ),
    ),
    DocumentInput(
        doc_id="incident_sla",
        title="RevOps Lead Distribution & 8-Day SLA Clawback",
        category="automation",
        content=(
            "Morning lead distribution runs a deterministic modulo round-robin and pauses exports for any "
            "sales rep holding five or more pending deals.\n\n"
            "At 19:00 daily, untouched leads sitting pending for eight days are clawed back from CRM queues "
            "and re-enrolled into automated nurture sequences."
        ),
    ),
    DocumentInput(
        doc_id="double_entry_ledger",
        title="Integer Micro-USD Double-Entry Usage Ledger",
        category="fintech",
        content=(
            "Usage-based AI billing avoids IEEE-754 floating-point rounding drift by storing all amounts in "
            "integer micro-USD where one dollar equals one million micro-USD.\n\n"
            "Every credit grant and metered charge writes balanced debit and credit ledger lines inside a "
            "serialized transaction enforcing zero negative balances."
        ),
    ),
    DocumentInput(
        doc_id="zero_data_retention",
        title="Voucher AI Portal Zero Data Retention & Purge",
        category="privacy",
        content=(
            "Walk-in guest AI sessions bind to a single-device HttpOnly SHA-256 cookie without requiring "
            "email addresses or passwords.\n\n"
            "Upon voucher expiration or staff revocation, conversations and uploaded attachments are purged "
            "from database and disk while preserving anonymized cost telemetry."
        ),
    ),
]

GOLDEN_EVAL_CASES: list[EvalCase] = [
    EvalCase(
        case_id="ev-01",
        question="How does two-phase HITL approval prevent argument tampering on MCP tools?",
        answerable=True,
        expected_doc_id="auth_rbac",
        expected_keywords=("sha-256", "four-eyes", "human-in-the-loop"),
    ),
    EvalCase(
        case_id="ev-02",
        question="Why combine PostgreSQL tsvector BM25 with pgvector HNSW using Reciprocal Rank Fusion?",
        answerable=True,
        expected_doc_id="pgvector_hnsw",
        expected_keywords=("rrf", "fusion", "vector_cosine_ops", "bm25"),
    ),
    EvalCase(
        case_id="ev-03",
        question="How do concurrent workers claim transactional outbox webhooks without duplicate delivery?",
        answerable=True,
        expected_doc_id="webhook_outbox",
        expected_keywords=("skip locked", "dead-letter", "backoff"),
    ),
    EvalCase(
        case_id="ev-04",
        question="What similarity threshold and TTL does the tenant-isolated Redis semantic cache enforce?",
        answerable=True,
        expected_doc_id="redis_semantic_cache",
        expected_keywords=("0.92", "300", "tenant_id"),
    ),
    EvalCase(
        case_id="ev-05",
        question="Which internal networks and cloud metadata IP addresses do SSRF guards block?",
        answerable=True,
        expected_doc_id="llm_guardrails",
        expected_keywords=("169.254.169.254", "rfc1918", "ssrf"),
    ),
    EvalCase(
        case_id="ev-06",
        question="When are untouched pending sales leads clawed back and re-enrolled into nurture?",
        answerable=True,
        expected_doc_id="incident_sla",
        expected_keywords=("eight days", "19:00", "round-robin"),
    ),
    EvalCase(
        case_id="ev-07",
        question="How does the double-entry usage billing ledger prevent floating-point rounding drift?",
        answerable=True,
        expected_doc_id="double_entry_ledger",
        expected_keywords=("micro-usd", "debit", "credit"),
    ),
    EvalCase(
        case_id="ev-08",
        question="What happens to guest conversations and uploaded files after a voucher expires?",
        answerable=True,
        expected_doc_id="zero_data_retention",
        expected_keywords=("purged", "anonymized", "httponly"),
    ),
    EvalCase(
        case_id="ev-09",
        question="What backlog threshold pauses morning sales rep lead exports?",
        answerable=True,
        expected_doc_id="incident_sla",
        expected_keywords=("five", "pending", "modulo"),
    ),
    EvalCase(
        case_id="ev-10",
        question="Which roles are mapped to write_critical and read tiers in MCP RBAC?",
        answerable=True,
        expected_doc_id="auth_rbac",
        expected_keywords=("readonly_agent", "ops_agent", "senior_approver"),
    ),
    EvalCase(
        case_id="ev-11",
        question="What is the traditional recipe for baking sourdough croissants at high altitude?",
        answerable=False,
        expected_doc_id=None,
        expected_keywords=(),
    ),
    EvalCase(
        case_id="ev-12",
        question="Who won the 1998 FIFA World Cup Golden Boot award?",
        answerable=False,
        expected_doc_id=None,
        expected_keywords=(),
    ),
]
