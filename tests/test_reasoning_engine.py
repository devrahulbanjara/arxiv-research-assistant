from src.core.config import ReasoningSettings
from src.generation.messages import (
    CONVERSATIONAL_REPLY,
    GENERATION_FAILED_REPLY,
    NO_EVIDENCE_REPLY,
    OUT_OF_SCOPE_REPLY,
)
from src.generation.service import AnswerGenerator
from src.llm.base import LLMError
from src.llm.schemas import (
    MetadataQuery,
    QueryCategory,
    QueryClassification,
    QueryIntent,
)
from src.retrieval.reasoning import ReasoningEngine
from src.retrieval.schemas import ReasoningTrace, RoutedRetrievalResponse
from src.retrieval.strategies import DEFAULT_STRATEGY, STRATEGY_BY_CATEGORY
from tests.fakes import FakeLLM, FakeRetrieval, make_chunk

# make_chunk() defaults to arxiv 1706.03762, section "3 Model".
CITED_ANSWER = "It works like this [arxiv:1706.03762, 3 Model]."


def _engine(llm: FakeLLM, retrieval: FakeRetrieval, **settings) -> ReasoningEngine:
    return ReasoningEngine(
        classifier=llm,
        retrieval=retrieval,  # type: ignore[arg-type]
        generator=AnswerGenerator(llm),
        settings=ReasoningSettings(**settings),
    )


def _retrieval_question(category: QueryCategory, confidence: float = 0.9):
    return QueryClassification(
        intent=QueryIntent.RETRIEVAL, category=category, confidence=confidence
    )


def test_conversational_turn_skips_retrieval():
    llm = FakeLLM(
        classification=QueryClassification(
            intent=QueryIntent.CONVERSATIONAL, confidence=0.9
        )
    )
    retrieval = FakeRetrieval()

    response = _engine(llm, retrieval).answer("hi")

    assert response.message == CONVERSATIONAL_REPLY
    assert retrieval.calls == []


def test_out_of_scope_turn_is_refused():
    llm = FakeLLM(
        classification=QueryClassification(
            intent=QueryIntent.OUT_OF_SCOPE, confidence=0.9
        )
    )
    response = _engine(llm, FakeRetrieval()).answer("what's the weather?")
    assert response.message == OUT_OF_SCOPE_REPLY


def test_specific_factual_query_retrieves_and_answers():
    chunk = make_chunk("BLEU 28.4 on WMT14 EN-DE.")
    llm = FakeLLM(
        classification=_retrieval_question(QueryCategory.SPECIFIC_FACTUAL),
        answers=["28.4 BLEU [arxiv:1706.03762, 3 Model]"],
    )
    retrieval = FakeRetrieval([chunk])

    response = _engine(llm, retrieval).answer("Transformer BLEU?")

    strategy = STRATEGY_BY_CATEGORY[QueryCategory.SPECIFIC_FACTUAL]
    assert retrieval.calls[0]["search_queries"] == ["Transformer BLEU?"]
    assert retrieval.calls[0]["limit"] == strategy.final_limit
    assert response.answer == "28.4 BLEU [arxiv:1706.03762, 3 Model]"
    assert response.chunks == [chunk]
    generate_call = [args for name, args in llm.calls if name == "generate_answer"]
    assert "[arxiv:1706.03762, 3 Model]\nBLEU 28.4" in generate_call[0]["context"]


def test_conceptual_query_uses_fusion_variations():
    llm = FakeLLM(
        classification=_retrieval_question(QueryCategory.CONCEPTUAL),
        variations=["v1", "v2"],
        answers=[CITED_ANSWER],
    )
    retrieval = FakeRetrieval([make_chunk()])

    _engine(llm, retrieval).answer("How does attention work?")

    assert retrieval.calls[0]["search_queries"] == [
        "How does attention work?",
        "v1",
        "v2",
    ]
    assert retrieval.calls[0]["mmr_lambda"] == 0.6


def test_comparative_query_is_decomposed():
    llm = FakeLLM(
        classification=_retrieval_question(QueryCategory.COMPARATIVE),
        sub_questions=["What is LoRA?", "What is Mamba?"],
        answers=[CITED_ANSWER],
    )
    retrieval = FakeRetrieval([make_chunk()])

    _engine(llm, retrieval).answer("Compare LoRA and Mamba")

    assert retrieval.calls[0]["search_queries"] == ["What is LoRA?", "What is Mamba?"]


def test_metadata_query_passes_filters_and_semantic_part():
    llm = FakeLLM(
        classification=_retrieval_question(QueryCategory.METADATA_DRIVEN),
        metadata_query=MetadataQuery(
            semantic_query="state space models", year_from=2023
        ),
        answers=[CITED_ANSWER],
    )
    retrieval = FakeRetrieval([make_chunk()])

    _engine(llm, retrieval).answer("2023 papers on state space models")

    call = retrieval.calls[0]
    assert call["search_queries"] == ["state space models"]
    assert call["filters"] is not None


def test_low_confidence_falls_back_to_default_strategy():
    llm = FakeLLM(
        classification=_retrieval_question(QueryCategory.EXPLORATORY, confidence=0.2),
        answers=[CITED_ANSWER],
    )
    retrieval = FakeRetrieval([make_chunk()])

    _engine(llm, retrieval).answer("anything on long context?")

    assert retrieval.calls[0]["search_queries"] == ["anything on long context?"]
    assert retrieval.calls[0]["rerank_pool"] == DEFAULT_STRATEGY.rerank_pool


def test_classifier_failure_still_retrieves():
    llm = FakeLLM(classification=LLMError("boom"), answers=[CITED_ANSWER])
    retrieval = FakeRetrieval([make_chunk()])

    response = _engine(llm, retrieval).answer("q")

    assert len(retrieval.calls) == 1
    assert response.answer == CITED_ANSWER


def test_routing_disabled_skips_classifier():
    llm = FakeLLM(answers=[CITED_ANSWER])
    retrieval = FakeRetrieval([make_chunk()])

    _engine(llm, retrieval, ROUTING_ENABLED=False).answer("q")

    assert [name for name, _ in llm.calls] == ["generate_answer"]


def test_no_chunks_refuses_without_calling_generation():
    llm = FakeLLM(classification=_retrieval_question(QueryCategory.SPECIFIC_FACTUAL))

    response = _engine(llm, FakeRetrieval([])).answer("q")

    assert response.answer == NO_EVIDENCE_REPLY
    assert "generate_answer" not in [name for name, _ in llm.calls]


def test_generation_failure_returns_chunks_only():
    llm = FakeLLM(
        classification=_retrieval_question(QueryCategory.SPECIFIC_FACTUAL),
        answers=[LLMError("quota")],  # type: ignore[list-item]
    )
    chunk = make_chunk()

    response = _engine(llm, FakeRetrieval([chunk])).answer("q")

    assert response.answer == GENERATION_FAILED_REPLY
    assert response.chunks == [chunk]


def test_stream_yields_traces_then_final_response():
    llm = FakeLLM(
        classification=_retrieval_question(QueryCategory.SPECIFIC_FACTUAL),
        answers=[CITED_ANSWER],
    )
    steps = list(_engine(llm, FakeRetrieval([make_chunk()])).stream_answer("q"))

    assert all(isinstance(step, ReasoningTrace) for step in steps[:-1])
    assert isinstance(steps[-1], RoutedRetrievalResponse)
    assert steps[-2].chunks_kept == 1
