from dataclasses import dataclass, field

from loguru import logger
from src.generation.citations import CitationReport, validate_citations
from src.generation.context import assemble_context
from src.generation.messages import NO_EVIDENCE_REPLY
from src.llm.base import LLMProvider
from src.retrieval.schemas import Citation, RetrievedChunk


@dataclass
class GenerationResult:
    answer: str
    citations: list[Citation] = field(default_factory=list)
    invalid_citations: list[str] = field(default_factory=list)


class AnswerGenerator:
    def __init__(self, llm: LLMProvider) -> None:
        self._llm = llm

    def generate(self, query: str, chunks: list[RetrievedChunk]) -> GenerationResult:
        context = assemble_context(chunks)
        logger.info(
            "generating answer | chunks={} context_chars={}", len(chunks), len(context)
        )
        answer = self._llm.generate_answer(query, context)
        report = validate_citations(answer, chunks)

        # One retry only: a second bad answer is handled below, not looped on, so
        # a stubborn model can't burn the free-tier quota on a single turn.
        feedback = _citation_feedback(answer, report)
        if feedback:
            logger.warning(
                "answer citations failed validation | invalid={} | regenerating",
                report.invalid,
            )
            answer = self._llm.generate_answer(query, context, feedback=feedback)
            report = validate_citations(answer, chunks)

        # An answer that cites none of the passages it was given is not grounded
        # in them, so refuse instead of passing it off as evidence-backed.
        if not report.citations and not _is_no_evidence(answer):
            logger.warning("answer has no valid citations | refusing")
            return GenerationResult(
                answer=NO_EVIDENCE_REPLY, invalid_citations=report.invalid
            )

        logger.info(
            "answer generated | chars={} citations={} invalid={}",
            len(answer),
            len(report.citations),
            len(report.invalid),
        )
        return GenerationResult(
            answer=answer,
            citations=report.citations,
            invalid_citations=report.invalid,
        )


def _is_no_evidence(answer: str) -> bool:
    return answer.strip().strip('"') == NO_EVIDENCE_REPLY


def _citation_feedback(answer: str, report: CitationReport) -> str | None:
    """The correction to send back to the model, or None if the answer is fine."""
    if report.invalid:
        return (
            "Your previous answer cited "
            + ", ".join(report.invalid)
            + ", which were not in the retrieved context. Re-answer using only "
            "the source tags shown above the passages."
        )
    if not report.citations and not _is_no_evidence(answer):
        return (
            "Your previous answer had no source tags. Put the source tag of the "
            "supporting passage after every factual claim, or give the no-evidence "
            "reply if the context does not answer the question."
        )
    return None
