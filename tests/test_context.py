from src.generation.context import assemble_context, element_label, source_tag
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


def test_table_and_figure_are_tagged_by_their_own_label():
    table = make_chunk(
        "[Paper: 1706.03762 | Section: 6 Results | Table: Table 2: BLEU]\n"
        "Caption: Table 2: BLEU scores\n\n| model | BLEU |",
        chunk_type="table",
        section_path=["6 Results"],
    )
    figure = make_chunk(
        "Caption: Fig. 1. The Transformer architecture",
        chunk_type="figure",
    )
    assert source_tag(table) == "[arxiv:1706.03762, Table 2]"
    assert source_tag(figure) == "[arxiv:1706.03762, Figure 1]"


def test_paragraph_mentioning_a_table_keeps_its_section_tag():
    chunk = make_chunk("Caption: Table 3 is discussed here.", section_path=["6"])
    assert element_label(chunk) is None
    assert source_tag(chunk) == "[arxiv:1706.03762, 6]"


def test_unlabelled_caption_falls_back_to_section():
    chunk = make_chunk("Caption: Attention maps", chunk_type="figure")
    assert source_tag(chunk) == "[arxiv:1706.03762, 3 Model]"


def test_context_carries_paper_title_and_element_description():
    chunk = make_chunk(
        "Caption: Figure 2: Scaled dot-product attention",
        chunk_type="figure",
        title="Attention Is All You Need",
        description="Diagram of Q, K, V flowing through MatMul and SoftMax.",
    )
    context = assemble_context([chunk])
    assert context.startswith("## Paper arxiv:1706.03762 — Attention Is All You Need")
    assert "[arxiv:1706.03762, Figure 2]" in context
    assert "Description: Diagram of Q, K, V" in context
