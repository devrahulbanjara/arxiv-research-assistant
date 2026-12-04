from src.generation.citations import extract_citations, validate_citations
from tests.fakes import make_chunk


def test_extracts_single_and_grouped_citations():
    answer = (
        "Claim one [arxiv:1706.03762, 3 Model]. Claim two "
        "[arxiv:1706.03762, Table 2; arxiv:2106.09685, 4 Method]."
    )
    assert extract_citations(answer) == [
        "[arxiv:1706.03762, 3 Model]",
        "[arxiv:1706.03762, Table 2]",
        "[arxiv:2106.09685, 4 Method]",
    ]


def test_ignores_brackets_that_are_not_citations():
    assert extract_citations("Values in [0, 1] and refs [12].") == []


def test_valid_citations_map_to_chunk_indices():
    chunks = [
        make_chunk("a", section_path=["3 Model"]),
        make_chunk("b", section_path=["3 Model"]),
        make_chunk("Caption: Table 2: BLEU", chunk_type="table", section_path=["6"]),
    ]
    report = validate_citations(
        "x [arxiv:1706.03762, 3 Model]. y [arxiv:1706.03762,  table 2].", chunks
    )

    assert [(c.source_tag, c.chunk_indices) for c in report.citations] == [
        ("[arxiv:1706.03762, 3 Model]", [0, 1]),
        ("[arxiv:1706.03762, table 2]", [2]),
    ]
    assert report.invalid == []


def test_section_tag_of_a_table_counts_as_valid():
    chunks = [
        make_chunk("Caption: Table 2: BLEU", chunk_type="table", section_path=["6"])
    ]
    report = validate_citations("x [arxiv:1706.03762, 6]", chunks)
    assert report.invalid == []
    assert report.citations[0].chunk_indices == [0]


def test_unknown_paper_or_location_is_invalid_and_deduplicated():
    chunks = [make_chunk(section_path=["3 Model"])]
    answer = (
        "x [arxiv:9999.00001, 3 Model]. y [arxiv:1706.03762, Table 9]. "
        "z [arxiv:9999.00001, 3 Model]."
    )
    report = validate_citations(answer, chunks)
    assert report.citations == []
    assert report.invalid == [
        "[arxiv:9999.00001, 3 Model]",
        "[arxiv:1706.03762, Table 9]",
    ]
