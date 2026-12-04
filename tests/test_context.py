from src.generation.context import assemble_context
from tests.fakes import make_chunk


def test_chunks_are_grouped_by_paper_with_source_tags():
    context = assemble_context(
        [
            make_chunk("A1", arxiv_id="1706.03762", section_path=["3 Model", "3.1"]),
            make_chunk("B1", arxiv_id="2106.09685", section_path=["4 Method"]),
            make_chunk("A2", arxiv_id="1706.03762", section_path=["5 Training"]),
        ]
    )

    first, second = context.split("\n\n---\n\n")
    assert first.startswith("## Paper arxiv:1706.03762")
    assert "[arxiv:1706.03762, 3 Model > 3.1]\nA1" in first
    assert "[arxiv:1706.03762, 5 Training]\nA2" in first
    assert second.startswith("## Paper arxiv:2106.09685")
    assert "[arxiv:2106.09685, 4 Method]\nB1" in second


def test_chunk_without_section_is_tagged_by_type():
    context = assemble_context([make_chunk("T", chunk_type="table", section_path=[])])
    assert "[arxiv:1706.03762, table]\nT" in context
