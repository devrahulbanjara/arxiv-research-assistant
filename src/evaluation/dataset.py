"""Gold eval set: one JSON object per line (see `evals/seed.jsonl`).

Gold evidence is described by what a chunk *is* (paper, element label, section)
rather than by Qdrant point id, so the set survives a re-index.
"""

import json
from pathlib import Path

from pydantic import BaseModel
from src.generation.context import element_label
from src.retrieval.schemas import RetrievedChunk


class GoldEvidence(BaseModel):
    arxiv_id: str
    # e.g. "Table 2" / "Figure 1". Matches the chunk's own caption label.
    label: str | None = None
    # Case-insensitive substring of the chunk's section path, e.g. "3.2".
    section: str | None = None
    chunk_type: str | None = None

    def matches(self, chunk: RetrievedChunk) -> bool:
        if chunk.arxiv_id != self.arxiv_id:
            return False
        if self.chunk_type and chunk.chunk_type != self.chunk_type:
            return False
        if self.label:
            label = element_label(chunk)
            if label is None or label.lower() != self.label.lower():
                return False
        if self.section:
            path = " > ".join(chunk.section_path).lower()
            if self.section.lower() not in path:
                return False
        return True


class EvalCase(BaseModel):
    id: str
    query: str
    category: str
    # Substrings the answer must contain (case-insensitive). Empty = not checked.
    expected_answer_contains: list[str] = []
    relevant: list[GoldEvidence] = []
    should_refuse: bool = False


def load_cases(path: Path) -> list[EvalCase]:
    cases = []
    for line_number, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        try:
            cases.append(EvalCase(**json.loads(line)))
        except (ValueError, TypeError) as error:
            raise ValueError(
                f"{path}:{line_number}: invalid eval case: {error}"
            ) from error
    return cases
