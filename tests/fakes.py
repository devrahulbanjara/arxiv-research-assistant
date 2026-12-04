"""Hand-rolled stand-ins for the LLM, embedder, reranker and retrieval service."""

from pathlib import Path

from src.core.embeddings import BGEM3Output
from src.llm.base import LLMProvider
from src.llm.schemas import MetadataQuery, QueryClassification
from src.retrieval.schemas import RetrievedChunk


class FakeLLM(LLMProvider):
    """Returns canned values and records every call; set an attribute to an
    exception instance to make that call raise it."""

    def __init__(
        self,
        classification: QueryClassification | Exception | None = None,
        answers: list[str] | None = None,
        variations: list[str] | Exception | None = None,
        sub_questions: list[str] | Exception | None = None,
        metadata_query: MetadataQuery | Exception | None = None,
    ) -> None:
        self.classification = classification
        self.answers = list(answers or [])
        self.variations = variations or []
        self.sub_questions = sub_questions or []
        self.metadata_query = metadata_query
        self.calls: list[tuple[str, dict]] = []

    def _return(self, value):
        if isinstance(value, Exception):
            raise value
        return value

    def classify_query(self, query: str) -> QueryClassification:
        self.calls.append(("classify_query", {"query": query}))
        return self._return(self.classification)

    def expand_query(self, query: str, count: int) -> list[str]:
        self.calls.append(("expand_query", {"query": query, "count": count}))
        return self._return(self.variations)

    def decompose_query(self, query: str) -> list[str]:
        self.calls.append(("decompose_query", {"query": query}))
        return self._return(self.sub_questions)

    def extract_metadata_query(self, query: str) -> MetadataQuery:
        self.calls.append(("extract_metadata_query", {"query": query}))
        return self._return(self.metadata_query)

    def generate_answer(
        self, query: str, context: str, feedback: str | None = None
    ) -> str:
        self.calls.append(
            (
                "generate_answer",
                {"query": query, "context": context, "feedback": feedback},
            )
        )
        return self._return(self.answers.pop(0))

    def describe_table(self, markdown: str, caption: str | None = None) -> str:
        raise NotImplementedError

    def describe_figure(self, image_path: Path, caption: str | None = None) -> str:
        raise NotImplementedError

    def describe_equation(self, latex: str, context: str | None = None) -> str:
        raise NotImplementedError

    def extract_keywords(self, text: str) -> list[str]:
        raise NotImplementedError

    def generate_questions(self, text: str) -> list[str]:
        raise NotImplementedError


class FakeRetrieval:
    """Replaces `RetrievalService`: returns fixed chunks, records the request."""

    def __init__(self, chunks: list[RetrievedChunk] | None = None) -> None:
        self.chunks = chunks or []
        self.calls: list[dict] = []

    def retrieve(self, anchor_query, search_queries, **kwargs):
        self.calls.append(
            {"anchor_query": anchor_query, "search_queries": search_queries, **kwargs}
        )
        return self.chunks


class FakeEmbedder:
    """Maps each text to a fixed dense vector (unknown texts get a default)."""

    def __init__(self, vectors: dict[str, list[float]] | None = None) -> None:
        self.vectors = vectors or {}

    def embed(self, texts, *, return_dense=True, return_sparse=True, **_):
        dense = [self.vectors.get(text, [1.0, 0.0]) for text in texts]
        return BGEM3Output(
            dense=dense if return_dense else None,
            sparse=None,
        )


class FakeReranker:
    """Scores a passage by looking it up in a dict."""

    def __init__(self, scores: dict[str, float]) -> None:
        self.scores = scores

    def rerank(self, query: str, passages: list[str]) -> list[float]:
        return [self.scores[passage] for passage in passages]


def make_chunk(
    text: str = "Some passage.",
    arxiv_id: str = "1706.03762",
    chunk_type: str = "paragraph",
    section_path: list[str] | None = None,
    score: float = 0.9,
    **extra,
) -> RetrievedChunk:
    return RetrievedChunk(
        text=text,
        reranker_score=score,
        arxiv_id=arxiv_id,
        chunk_type=chunk_type,
        section_path=section_path if section_path is not None else ["3 Model"],
        **extra,
    )
