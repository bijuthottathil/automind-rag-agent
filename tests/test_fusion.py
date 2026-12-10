from regrag.retrieval.fusion import rrf


def test_rrf_rewards_items_in_both_lists():
    fused = rrf([[1, 2, 3], [3, 4, 1]], k=60)
    ids = [i for i, _ in fused]
    assert ids[0] in {1, 3}
    assert set(ids) == {1, 2, 3, 4}


def test_rrf_empty():
    assert rrf([[], []]) == []
