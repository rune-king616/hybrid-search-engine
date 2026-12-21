import pytest
from src.metrics import recall_at_k, mrr_at_k, ndcg_at_k


def test_standard_ranking():
    ranked = ["d3", "d1", "d7", "d2", "d5"]
    relevant = ["d1", "d2", "d9"]

    assert recall_at_k(ranked, relevant, 5) == pytest.approx(2 / 3)
    assert mrr_at_k(ranked, relevant, 5) == pytest.approx(0.5)
    assert ndcg_at_k(ranked, relevant, 5) == pytest.approx(0.498, abs=1e-3)


def test_no_relevant_found():
    ranked = ["d3", "d7", "d5"]
    relevant = ["d1", "d2"]

    assert recall_at_k(ranked, relevant, 3) == pytest.approx(0)
    assert mrr_at_k(ranked, relevant, 3) == pytest.approx(0)
    assert ndcg_at_k(ranked, relevant, 3) == pytest.approx(0)

def test_perfect_ranking():
    ranked = ["d1", "d2", "d9", "d3"]
    relevant = ["d1", "d2", "d9"]

    assert recall_at_k(ranked, relevant, 5) == pytest.approx(1)
    assert mrr_at_k(ranked, relevant, 5) == pytest.approx(1)
    assert ndcg_at_k(ranked, relevant, 5) == pytest.approx(1)