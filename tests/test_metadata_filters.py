from src.llm.schemas import MetadataQuery
from src.retrieval.metadata_filters import build_qdrant_filter


def test_no_constraints_means_no_filter():
    query = MetadataQuery(semantic_query="attention", latest_only=False)
    assert build_qdrant_filter(query) is None


def test_every_constraint_becomes_a_must_condition():
    query = MetadataQuery(
        semantic_query="state space models",
        primary_category="cs.LG",
        author_names=["Albert Gu"],
        year_from=2023,
        year_to=2024,
    )
    qdrant_filter = build_qdrant_filter(query)

    assert qdrant_filter is not None
    by_key = {condition.key: condition for condition in qdrant_filter.must}
    assert by_key["primary_category"].match.value == "cs.LG"
    assert by_key["authors"].match.value == "Albert Gu"
    assert by_key["submitted_year"].range.gte == 2023
    assert by_key["submitted_year"].range.lte == 2024
    assert by_key["is_latest_version"].match.value is True
