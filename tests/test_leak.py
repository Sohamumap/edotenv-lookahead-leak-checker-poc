from leakcheck import check_features, walk_forward, sma, centered_sma, zscore_full, next_return, momentum
S = [100.0 + (i % 17) + i * 0.3 for i in range(200)]

def test_causal_features_pass():
    assert check_features({"sma": sma, "mom": momentum}, S) == {}

def test_leaky_features_caught():
    assert set(check_features({"c": centered_sma, "z": zscore_full, "n": next_return}, S)) == {"c", "z", "n"}

def test_walk_forward_no_overlap_and_ordered():
    for (a, b), (c, d) in walk_forward(100, 50, 10, gap=2):
        assert b + 2 == c and c < d <= 100
