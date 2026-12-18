from dataclasses import dataclass

from app.agent.rag_agent import AgenticRagService
from app.eval.dataset import GOLDEN_EVAL_CASES, EvalCase


@dataclass(frozen=True, slots=True)
class EvalSummary:
    total_cases: int
    answerable_cases: int
    unanswerable_cases: int
    recall_at_5: float
    mrr: float
    citation_precision: float
    faithfulness_score: float
    refusal_accuracy: float
    avg_latency_ms: float
    per_case: list[dict]


def run_evaluation(
    rag: AgenticRagService,
    cases: list[EvalCase] = GOLDEN_EVAL_CASES,
) -> EvalSummary:
    answerable_hits = 0
    mrr_sum = 0.0
    total_citations = 0
    valid_citations = 0
    faithfulness_scores: list[float] = []
    refusal_correct = 0
    latencies: list[float] = []
    per_case: list[dict] = []

    answerable_cases = [c for c in cases if c.answerable]
    unanswerable_cases = [c for c in cases if not c.answerable]

    for case in cases:
        res = rag.query(query=case.question, tenant_id="default", use_cache=False)
        latencies.append(res["latency_ms"])
        retrieved_docs: list[str] = res.get("retrieved_doc_ids", [])

        if case.answerable:
            # Recall@5 & MRR
            rank_found: int | None = None
            for idx, doc_id in enumerate(retrieved_docs[:5], start=1):
                if doc_id == case.expected_doc_id:
                    rank_found = idx
                    break
            if rank_found is not None:
                answerable_hits += 1
                mrr_sum += 1.0 / rank_found

            # Citation precision & keyword faithfulness
            citations = res.get("citations", [])
            case_valid_cit = 0
            for cit in citations:
                total_citations += 1
                if cit["doc_id"] == case.expected_doc_id:
                    valid_citations += 1
                    case_valid_cit += 1

            answer_lower = res["answer"].lower()
            kw_hits = sum(1 for kw in case.expected_keywords if kw in answer_lower)
            kw_ratio = kw_hits / max(1, len(case.expected_keywords))
            is_faithful = 1.0 if (res["status"] == "answered" and case_valid_cit > 0 and kw_ratio >= 0.3) else 0.0
            faithfulness_scores.append(is_faithful)

            per_case.append(
                {
                    "case_id": case.case_id,
                    "answerable": True,
                    "status": res["status"],
                    "rank": rank_found,
                    "keyword_coverage": round(kw_ratio, 2),
                    "passed": rank_found is not None and is_faithful == 1.0,
                }
            )
        else:
            ok_refusal = res["status"] == "insufficient_evidence"
            if ok_refusal:
                refusal_correct += 1
            per_case.append(
                {
                    "case_id": case.case_id,
                    "answerable": False,
                    "status": res["status"],
                    "passed": ok_refusal,
                }
            )

    n_ans = max(1, len(answerable_cases))
    n_unans = max(1, len(unanswerable_cases))
    return EvalSummary(
        total_cases=len(cases),
        answerable_cases=len(answerable_cases),
        unanswerable_cases=len(unanswerable_cases),
        recall_at_5=round(answerable_hits / n_ans, 4),
        mrr=round(mrr_sum / n_ans, 4),
        citation_precision=round(valid_citations / max(1, total_citations), 4),
        faithfulness_score=round(sum(faithfulness_scores) / n_ans, 4),
        refusal_accuracy=round(refusal_correct / n_unans, 4),
        avg_latency_ms=round(sum(latencies) / max(1, len(latencies)), 3),
        per_case=per_case,
    )
