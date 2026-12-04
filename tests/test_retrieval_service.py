from types import SimpleNamespace

from src.retrieval.service import RetrievalService
from tests.fakes import FakeEmbedder, FakeReranker


def _point(point_id: str, text: str):
    payload = {"text": text, "arxiv_id": "1706.03762", "chunk_type": "paragraph"}
    return SimpleNamespace(id=point_id, payload=payload)


def _service(scores: dict[str, float], vectors=None) -> RetrievalService:
    return RetrievalService(
        qdrant=None,  # type: ignore[arg-type]
        embedder=FakeEmbedder(vectors),  # type: ignore[arg-type]
        reranker=FakeReranker(scores),  # type: ignore[arg-type]
        collection_name="test",
    )


def test_rrf_rewards_points_found_by_several_lanes():
    service = _service({})
    lane_a = [_point("1", "a"), _point("2", "b")]
    lane_b = [_point("3", "c"), _point("2", "b")]

    merged = service._merge_results([lane_a, lane_b], pool=3)

    assert [chunk["text"] for chunk in merged] == ["b", "a", "c"]


def test_rrf_respects_pool_size():
    service = _service({})
    lane = [_point(str(i), str(i)) for i in range(10)]
    assert len(service._merge_results([lane], pool=4)) == 4


def test_rerank_sorts_by_score_and_drops_below_floor():
    service = _service({"a": 0.6, "b": 0.95, "c": 0.1})
    payloads = [_point(i, t).payload for i, t in [("1", "a"), ("2", "b"), ("3", "c")]]

    kept = service._rerank("q", payloads, limit=5, mmr_lambda=None)

    assert [chunk.text for chunk in kept] == ["b", "a"]
    assert kept[0].reranker_score == 0.95


def test_rerank_text_includes_description():
    service = _service({})
    chunk = {"text": "Caption: Table 2", "description": "BLEU per model."}
    assert (
        service._chunk_text(chunk) == "Caption: Table 2\n\nDescription: BLEU per model."
    )


def test_returned_chunks_carry_title_description_and_figure_path():
    service = _service({"a\n\nDescription: Architecture diagram.": 0.9})
    payload = _point("1", "a").payload | {
        "chunk_type": "figure",
        "title": "Attention Is All You Need",
        "description": "Architecture diagram.",
        "image_path": "data/figures/1706.03762/fig_0.png",
    }

    [chunk] = service._rerank("q", [payload], limit=1, mmr_lambda=None)

    assert chunk.title == "Attention Is All You Need"
    assert chunk.description == "Architecture diagram."
    assert chunk.image_path == "data/figures/1706.03762/fig_0.png"


def test_below_floor_chunk_cannot_take_an_mmr_slot():
    # "dup" is a near-copy of "top"; "low" is diverse but under the floor.
    # Before the fix MMR picked ["top", "low"] and the floor then dropped "low",
    # returning one chunk although an eligible second one ("dup") existed.
    service = _service(
        {"top": 0.95, "dup": 0.9, "low": 0.1},
        vectors={"top": [1.0, 0.0], "dup": [1.0, 0.05], "low": [0.0, 1.0]},
    )
    payloads = [_point(t, t).payload for t in ["top", "dup", "low"]]

    kept = service._rerank("q", payloads, limit=2, mmr_lambda=0.5)

    assert [chunk.text for chunk in kept] == ["top", "dup"]


def test_all_below_floor_returns_nothing():
    service = _service({"a": 0.1, "b": 0.2})
    payloads = [_point(t, t).payload for t in ["a", "b"]]
    assert service._rerank("q", payloads, limit=2, mmr_lambda=0.5) == []
