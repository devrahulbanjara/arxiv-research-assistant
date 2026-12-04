"""Score one engine response against its eval case, and average a run."""

from pydantic import BaseModel
from src.evaluation.dataset import EvalCase, GoldEvidence
from src.evaluation.metrics import (
    is_refusal,
    ndcg_at_k,
    percentile,
    recall_at_k,
    reciprocal_rank,
)
from src.retrieval.schemas import RetrievedChunk, RoutedRetrievalResponse


class CaseResult(BaseModel):
    id: str
    category: str
    latency_ms: float
    refused: bool
    refusal_correct: bool
    # Retrieval metrics; None when the case has no gold evidence.
    recall: float | None = None
    mrr: float | None = None
    ndcg: float | None = None
    # Share of the answer's citation tags that point at a retrieved chunk.
    citation_validity: float | None = None
    # Whether a cited chunk is gold evidence (None without gold or citations).
    cites_gold: bool | None = None
    answer_contains: bool | None = None


def gold_hits(chunks: list[RetrievedChunk], gold: list[GoldEvidence]) -> list[bool]:
    """Per rank: did this chunk satisfy a gold item not already satisfied?"""
    unmatched = list(gold)
    hits = []
    for chunk in chunks:
        match = next((item for item in unmatched if item.matches(chunk)), None)
        if match is not None:
            unmatched.remove(match)
        hits.append(match is not None)
    return hits


def score_case(
    case: EvalCase, response: RoutedRetrievalResponse, latency_ms: float, k: int
) -> CaseResult:
    text = response.answer or response.message
    refused = is_refusal(text)
    result = CaseResult(
        id=case.id,
        category=case.category,
        latency_ms=latency_ms,
        refused=refused,
        refusal_correct=refused == case.should_refuse,
    )

    if case.relevant:
        hits = gold_hits(response.chunks, case.relevant)
        result.recall = recall_at_k(hits, len(case.relevant), k)
        result.mrr = reciprocal_rank(hits)
        result.ndcg = ndcg_at_k(hits, len(case.relevant), k)

    if refused:
        return result

    cited_total = len(response.citations) + len(response.invalid_citations)
    if cited_total:
        result.citation_validity = len(response.citations) / cited_total
    if case.relevant and response.citations:
        cited_chunks = [
            response.chunks[index]
            for citation in response.citations
            for index in citation.chunk_indices
        ]
        result.cites_gold = any(
            gold.matches(chunk) for gold in case.relevant for chunk in cited_chunks
        )
    if case.expected_answer_contains:
        answer = (text or "").lower()
        result.answer_contains = all(
            expected.lower() in answer for expected in case.expected_answer_contains
        )
    return result


def _mean(values: list[float | bool | None]) -> float | None:
    present = [float(value) for value in values if value is not None]
    return sum(present) / len(present) if present else None


def summarize(results: list[CaseResult], k: int) -> dict[str, float | int | None]:
    """Averages over the cases each metric applies to."""
    latencies = [result.latency_ms for result in results]
    return {
        "cases": len(results),
        f"recall@{k}": _mean([result.recall for result in results]),
        "mrr": _mean([result.mrr for result in results]),
        f"ndcg@{k}": _mean([result.ndcg for result in results]),
        "refusal_accuracy": _mean([result.refusal_correct for result in results]),
        "citation_validity": _mean([result.citation_validity for result in results]),
        "cites_gold_rate": _mean([result.cites_gold for result in results]),
        "answer_contains_rate": _mean([result.answer_contains for result in results]),
        "latency_p50_ms": percentile(latencies, 50),
        "latency_p95_ms": percentile(latencies, 95),
    }
