"""Check the answer's source tags against the passages it was actually given.

The generation prompt tells the model to copy the tag above each passage, e.g.
`[arxiv:1706.03762, Table 2]`. A tag that matches no retrieved chunk was made
up, so it gets reported (and triggers one regeneration upstream).
"""

import re
from dataclasses import dataclass, field

from src.generation.context import element_label, source_tag
from src.retrieval.schemas import Citation, RetrievedChunk

# One bracket may hold several sources: [arxiv:A, Section 3; arxiv:B, Table 1].
_BRACKET_RE = re.compile(r"\[([^\[\]]*arxiv:[^\[\]]*)\]", re.IGNORECASE)
_SOURCE_RE = re.compile(r"arxiv:\s*(?P<arxiv_id>[^\s,;\]]+)\s*,\s*(?P<location>[^;]+)")


@dataclass
class CitationReport:
    citations: list[Citation] = field(default_factory=list)
    invalid: list[str] = field(default_factory=list)


def _normalize(tag: str) -> str:
    return " ".join(tag.lower().split())


def extract_citations(answer: str) -> list[str]:
    """Every source the answer cites, in order, as canonical `[arxiv:ID, location]` tags."""
    tags: list[str] = []
    for bracket in _BRACKET_RE.finditer(answer):
        for part in bracket.group(1).split(";"):
            match = _SOURCE_RE.search(part)
            if match:
                location = match["location"].strip()
                tags.append(f"[arxiv:{match['arxiv_id']}, {location}]")
    return tags


def validate_citations(answer: str, chunks: list[RetrievedChunk]) -> CitationReport:
    """Map each cited tag to the chunks that carry it; collect the ones that match none."""
    chunks_by_tag: dict[str, list[int]] = {}
    for index, chunk in enumerate(chunks):
        for tag in _accepted_tags(chunk):
            chunks_by_tag.setdefault(_normalize(tag), []).append(index)

    report = CitationReport()
    seen: set[str] = set()
    for tag in extract_citations(answer):
        key = _normalize(tag)
        if key in seen:
            continue
        seen.add(key)
        indices = chunks_by_tag.get(key)
        if indices:
            report.citations.append(Citation(source_tag=tag, chunk_indices=indices))
        else:
            report.invalid.append(tag)
    return report


def _accepted_tags(chunk: RetrievedChunk) -> list[str]:
    """Tags that point at this chunk.

    A table/figure is shown as "[arxiv:ID, Table 2]", but citing the section it
    sits in still points at real evidence, so that isn't treated as made up.
    """
    tags = [source_tag(chunk)]
    if element_label(chunk) is not None and chunk.section_path:
        tags.append(f"[arxiv:{chunk.arxiv_id}, {' > '.join(chunk.section_path)}]")
    return tags
