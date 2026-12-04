import math
from pathlib import Path

import pytest
from src.evaluation.dataset import EvalCase, GoldEvidence, load_cases
from src.evaluation.metrics import (
    is_refusal,
    ndcg_at_k,
    percentile,
    recall_at_k,
    reciprocal_rank,
)
from src.evaluation.run import evaluate
from src.evaluation.scoring import gold_hits, score_case, summarize
from src.generation.messages import NO_EVIDENCE_REPLY, OUT_OF_SCOPE_REPLY
from src.llm.schemas import QueryIntent
from src.retrieval.schemas import Citation, RoutedRetrievalResponse
from tests.fakes import make_chunk

TABLE_2 = make_chunk(
    "Caption: Table 2: BLEU", chunk_type="table", section_path=["6 Results"]
)
PARAGRAPH = make_chunk("Other text", section_path=["5 Training"])
GOLD = GoldEvidence(arxiv_id="1706.03762", label="Table 2")


def _response(**fields) -> RoutedRetrievalResponse:
    return RoutedRetrievalResponse(query="q", intent=QueryIntent.RETRIEVAL, **fields)


def test_metrics():
    assert recall_at_k([False, True, True], total_relevant=2, k=2) == 0.5
    assert recall_at_k([], total_relevant=0, k=5) == 0.0
    assert reciprocal_rank([False, False, True]) == pytest.approx(1 / 3)
    assert reciprocal_rank([False]) == 0.0
    assert ndcg_at_k([True, False], total_relevant=1, k=2) == 1.0
    assert ndcg_at_k([False, True], total_relevant=1, k=2) == pytest.approx(
        1 / math.log2(3)
    )
    assert percentile([10, 20, 30, 40], 50) == 20
    assert percentile([], 95) == 0.0


def test_refusal_detection():
    assert is_refusal(NO_EVIDENCE_REPLY)
    assert is_refusal(OUT_OF_SCOPE_REPLY)
    assert is_refusal(None)
    assert not is_refusal("28.4 BLEU [arxiv:1706.03762, Table 2]")


def test_gold_evidence_matching():
    assert GOLD.matches(TABLE_2)
    assert not GOLD.matches(PARAGRAPH)
    assert GoldEvidence(arxiv_id="1706.03762", section="training").matches(PARAGRAPH)
    assert not GoldEvidence(arxiv_id="2106.09685").matches(PARAGRAPH)


def test_duplicate_matches_count_once():
    assert gold_hits([TABLE_2, TABLE_2], [GOLD]) == [True, False]


def test_seed_cases_parse():
    cases = load_cases(Path("evals/seed.jsonl"))
    assert len(cases) >= 10
    assert len({case.id for case in cases}) == len(cases)


def test_bad_line_reports_its_location(tmp_path):
    path = tmp_path / "cases.jsonl"
    path.write_text('{"id": "x"}\n')
    with pytest.raises(ValueError, match="cases.jsonl:1"):
        load_cases(path)


def test_score_grounded_answer():
    case = EvalCase(
        id="c",
        query="q",
        category="specific_factual",
        expected_answer_contains=["28.4"],
        relevant=[GOLD],
    )
    response = _response(
        answer="28.4 BLEU [arxiv:1706.03762, Table 2]",
        chunks=[PARAGRAPH, TABLE_2],
        citations=[
            Citation(source_tag="[arxiv:1706.03762, Table 2]", chunk_indices=[1])
        ],
        invalid_citations=["[arxiv:1706.03762, Table 9]"],
    )

    result = score_case(case, response, latency_ms=12.0, k=5)

    assert result.recall == 1.0
    assert result.mrr == 0.5
    assert result.citation_validity == 0.5
    assert result.cites_gold is True
    assert result.answer_contains is True
    assert result.refusal_correct is True


def test_score_refusal_cases():
    should_refuse = EvalCase(
        id="r", query="q", category="out_of_scope", should_refuse=True
    )
    refused = _response(message=OUT_OF_SCOPE_REPLY)
    assert score_case(should_refuse, refused, 1.0, k=5).refusal_correct is True

    answerable = EvalCase(id="a", query="q", category="specific_factual")
    result = score_case(answerable, _response(answer=NO_EVIDENCE_REPLY), 1.0, k=5)
    assert result.refused is True
    assert result.refusal_correct is False
    assert result.citation_validity is None


def test_evaluate_runs_every_case_and_summarizes():
    class FixedEngine:
        def answer(self, query):
            return _response(
                answer="28.4 [arxiv:1706.03762, Table 2]",
                chunks=[TABLE_2],
                citations=[
                    Citation(
                        source_tag="[arxiv:1706.03762, Table 2]", chunk_indices=[0]
                    )
                ],
            )

    cases = [
        EvalCase(id="a", query="q1", category="specific_factual", relevant=[GOLD]),
        EvalCase(id="b", query="q2", category="out_of_scope", should_refuse=True),
    ]

    results = evaluate(FixedEngine(), cases, k=5)  # type: ignore[arg-type]
    summary = summarize(results, k=5)

    assert [result.id for result in results] == ["a", "b"]
    assert summary["cases"] == 2
    assert summary["recall@5"] == 1.0
    assert summary["refusal_accuracy"] == 0.5
    assert summary["citation_validity"] == 1.0
