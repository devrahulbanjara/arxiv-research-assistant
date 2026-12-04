"""Pure scoring functions. Inputs are per-rank relevance flags, so they don't care
how relevance was decided (gold-evidence matching, chunk ids, ...)."""

import math

from src.generation.messages import (
    CONVERSATIONAL_REPLY,
    NO_EVIDENCE_REPLY,
    OUT_OF_SCOPE_REPLY,
)

_REFUSAL_REPLIES = (NO_EVIDENCE_REPLY, OUT_OF_SCOPE_REPLY, CONVERSATIONAL_REPLY)


def recall_at_k(hits: list[bool], total_relevant: int, k: int) -> float:
    """Share of gold items found in the top k.

    `hits[i]` says whether rank i satisfied a *new* gold item, so duplicates
    of one gold item aren't double counted.
    """
    if total_relevant == 0:
        return 0.0
    return min(sum(hits[:k]), total_relevant) / total_relevant


def reciprocal_rank(hits: list[bool]) -> float:
    for rank, hit in enumerate(hits, start=1):
        if hit:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(hits: list[bool], total_relevant: int, k: int) -> float:
    """Binary-relevance nDCG@k."""
    dcg = sum(1.0 / math.log2(rank + 1) for rank, hit in enumerate(hits[:k], 1) if hit)
    ideal_hits = min(total_relevant, k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg else 0.0


def is_refusal(text: str | None) -> bool:
    """Whether the system declined to answer from the papers."""
    if not text:
        return True
    stripped = text.strip()
    return any(stripped.startswith(reply) for reply in _REFUSAL_REPLIES)


def percentile(values: list[float], pct: float) -> float:
    """Nearest-rank percentile; 0.0 for an empty list."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, math.ceil(pct / 100 * len(ordered)))
    return ordered[rank - 1]
