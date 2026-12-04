from src.retrieval.mmr import mmr_select_diverse


def test_first_pick_is_most_relevant():
    picked = mmr_select_diverse([0.2, 0.9, 0.5], [[1, 0], [0, 1], [1, 1]], k=1, lam=0.5)
    assert picked == [1]


def test_near_duplicate_loses_to_diverse_item():
    # Items 0 and 1 point the same way; 2 is orthogonal but a bit less relevant.
    relevance = [0.9, 0.85, 0.7]
    vectors = [[1.0, 0.0], [1.0, 0.01], [0.0, 1.0]]
    assert mmr_select_diverse(relevance, vectors, k=2, lam=0.5) == [0, 2]


def test_lambda_one_is_plain_relevance_order():
    relevance = [0.9, 0.85, 0.7]
    vectors = [[1.0, 0.0], [1.0, 0.01], [0.0, 1.0]]
    assert mmr_select_diverse(relevance, vectors, k=3, lam=1.0) == [0, 1, 2]


def test_k_larger_than_candidates_returns_all():
    assert sorted(mmr_select_diverse([0.5, 0.4], [[1, 0], [0, 1]], k=5, lam=0.5)) == [
        0,
        1,
    ]


def test_no_candidates_returns_empty():
    assert mmr_select_diverse([], [], k=3, lam=0.5) == []
