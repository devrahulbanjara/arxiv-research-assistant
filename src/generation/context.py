import re
from collections import defaultdict

from src.retrieval.schemas import RetrievedChunk

# Docling captions usually open with their own label, e.g. "Table 2: BLEU scores".
_ELEMENT_LABEL_RE = re.compile(
    r"^Caption:\s*(?P<kind>Table|Figure|Fig\.?)\s*(?P<number>[A-Z]?\d+)",
    re.MULTILINE | re.IGNORECASE,
)


def assemble_context(chunks: list[RetrievedChunk]) -> str:
    """Format retrieved chunks into one context block the generation LLM reads.

    Chunks are grouped under their paper so same-paper evidence stays adjacent,
    and each passage carries a source tag the model copies into its citations.
    """
    chunks_by_paper: dict[str, list[RetrievedChunk]] = defaultdict(list)
    for chunk in chunks:
        chunks_by_paper[chunk.arxiv_id].append(chunk)

    papers = []
    for arxiv_id, paper_chunks in chunks_by_paper.items():
        title = paper_chunks[0].title
        header = f"## Paper arxiv:{arxiv_id}" + (f" — {title}" if title else "")
        passages = [_passage(chunk) for chunk in paper_chunks]
        papers.append(f"{header}\n\n" + "\n\n".join(passages))
    return "\n\n---\n\n".join(papers)


def _passage(chunk: RetrievedChunk) -> str:
    # A figure chunk's text is only its caption; the ingest-time description of
    # the image is what lets the model answer questions about the plot itself.
    body = chunk.text
    if chunk.description:
        body += f"\n\nDescription: {chunk.description}"
    return f"{source_tag(chunk)}\n{body}"


def element_label(chunk: RetrievedChunk) -> str | None:
    """The paper's own label for a table/figure chunk, e.g. "Table 2"."""
    if chunk.chunk_type not in ("table", "figure"):
        return None
    match = _ELEMENT_LABEL_RE.search(chunk.text)
    if not match:
        return None
    kind = "Table" if match["kind"].lower() == "table" else "Figure"
    return f"{kind} {match['number']}"


def source_tag(chunk: RetrievedChunk) -> str:
    """The citation tag shown above a passage, e.g. [arxiv:1706.03762, Section 3.1].

    Tables and figures are tagged by their own label ("Table 2") so the answer
    can point readers at the exact element instead of the section around it.
    Falls back to the chunk type when a passage has no section path (some tables
    and figures sit outside the section tree).
    """
    location = element_label(chunk)
    if location is None:
        location = (
            " > ".join(chunk.section_path) if chunk.section_path else chunk.chunk_type
        )
    return f"[arxiv:{chunk.arxiv_id}, {location}]"
