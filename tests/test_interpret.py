import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from market_value.interpret import group_importance, partial_dependence, segment_errors, value_band


def frame(n=400, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"a": rng.normal(size=n), "a_twin": rng.normal(size=n), "noise": rng.normal(size=n)})
    y = 3 * X["a"] + X["a_twin"]
    return X, y, LinearRegression().fit(X, y)


def mae(model, X, y):
    return float(np.mean(np.abs(model.predict(X) - y)))


def test_shuffling_a_used_group_raises_the_loss_and_noise_does_not():
    X, y, model = frame()
    table = group_importance(model, X, y, {"signal": ["a", "a_twin"], "noise": ["noise"]}, mae)
    assert table.index[0] == "signal"
    assert table.loc["signal", "rise"] > 1
    assert abs(table.loc["noise", "rise"]) < 1e-6


def test_group_columns_are_shuffled_together_and_the_input_is_untouched():
    X, y, _ = frame()
    before = X.copy()
    seen = []

    class Spy:
        def predict(self, data):
            seen.append(data)
            return np.zeros(len(data))

    group_importance(Spy(), X, y, {"pair": ["a", "a_twin"]}, mae, n_repeats=1)
    shuffled = seen[1]
    pairs = set(zip(X["a"], X["a_twin"], strict=True))
    assert set(zip(shuffled["a"], shuffled["a_twin"], strict=True)) == pairs  # rows moved as pairs
    assert not shuffled["a"].equals(X["a"])
    pd.testing.assert_frame_equal(X, before)


def test_partial_dependence_follows_the_feature():
    X, _, model = frame()
    table = partial_dependence(model.predict, X, "a")
    assert list(table.index) == ["5%", "25%", "50%", "75%", "95%"]
    assert table["prediction"].is_monotonic_increasing
    expected = 3 * table["value"] + model.predict(X).mean() - 3 * X["a"].mean()
    assert np.allclose(table["prediction"], expected, atol=0.05)


def test_segment_errors_and_value_bands():
    table = segment_errors([0.0, 0.0, 1.0], [0.1, -0.1, 1.0], pd.Series(["x", "x", "y"]))
    assert table.loc["x", "rows"] == 2 and np.isclose(table.loc["x", "mae"], 0.1)
    assert np.isclose(table.loc["x", "bias"], 0.0) and table.loc["y", "mae"] == 0
    bands = value_band(pd.Series([5e5, 1e6, 2.5e7]))
    assert bands.tolist() == ["under €1m", "€1-5m", "€20m+"]


def test_segments_keep_the_order_of_bands():
    segments = pd.Series(["€20m+", "under €1m", "€1-5m"])
    table = segment_errors([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], segments)
    assert list(table.index) == ["under €1m", "€1-5m", "€20m+"]
