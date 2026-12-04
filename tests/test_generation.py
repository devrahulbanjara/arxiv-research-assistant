from src.generation.messages import NO_EVIDENCE_REPLY
from src.generation.service import AnswerGenerator
from tests.fakes import FakeLLM, make_chunk

CHUNKS = [make_chunk("BLEU 28.4", section_path=["6 Results"])]
GOOD = "The Transformer reached 28.4 BLEU [arxiv:1706.03762, 6 Results]."


def _feedbacks(llm: FakeLLM) -> list[str | None]:
    return [args["feedback"] for name, args in llm.calls if name == "generate_answer"]


def test_grounded_answer_is_returned_after_one_call():
    llm = FakeLLM(answers=[GOOD])

    result = AnswerGenerator(llm).generate("q", CHUNKS)

    assert result.answer == GOOD
    assert result.citations[0].chunk_indices == [0]
    assert result.invalid_citations == []
    assert _feedbacks(llm) == [None]


def test_fabricated_citation_triggers_one_corrected_retry():
    llm = FakeLLM(answers=["28.4 BLEU [arxiv:1706.03762, Table 7].", GOOD])

    result = AnswerGenerator(llm).generate("q", CHUNKS)

    assert result.answer == GOOD
    feedbacks = _feedbacks(llm)
    assert feedbacks[0] is None
    assert "[arxiv:1706.03762, Table 7]" in feedbacks[1]


def test_persistent_partial_fabrication_is_reported_not_looped():
    mixed = GOOD + " Also 41.0 BLEU [arxiv:1706.03762, Table 7]."
    llm = FakeLLM(answers=[mixed, mixed])

    result = AnswerGenerator(llm).generate("q", CHUNKS)

    assert len(_feedbacks(llm)) == 2
    assert result.answer == mixed
    assert result.invalid_citations == ["[arxiv:1706.03762, Table 7]"]


def test_uncited_answer_is_refused_after_retry():
    llm = FakeLLM(answers=["It got 28.4 BLEU.", "It got 28.4 BLEU."])

    result = AnswerGenerator(llm).generate("q", CHUNKS)

    assert "no source tags" in _feedbacks(llm)[1]
    assert result.answer == NO_EVIDENCE_REPLY
    assert result.citations == []


def test_model_refusal_is_accepted_without_retry():
    llm = FakeLLM(answers=[NO_EVIDENCE_REPLY])

    result = AnswerGenerator(llm).generate("q", CHUNKS)

    assert result.answer == NO_EVIDENCE_REPLY
    assert _feedbacks(llm) == [None]
