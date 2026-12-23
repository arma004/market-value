import numpy as np
import pandas as pd
import pytest

from market_value.baseline import GroupMedianRegressor, age_band
from market_value.evaluate import markdown, mdape, score


def test_age_bands_cover_all_ages():
    ages = pd.Series([17.9, 20.99, 21.0, 26.5, 32.9, 33.0, 40.0, np.nan])
    assert age_band(ages).tolist() == ["<=20", "<=20", "21-23", "24-26", "30-32", "33+", "33+", "unknown"]


def frame(league, position, age):
    return pd.DataFrame({"league": league, "position": position, "age": age})


def test_lookup_uses_the_median_of_the_training_cell():
    X = frame(["GB1"] * 3 + ["ES1"], ["Attack"] * 4, [25, 25.5, 26, 25])
    y = [6.0, 7.0, 9.0, 5.0]
    model = GroupMedianRegressor().fit(X, y)
    assert model.predict(frame(["GB1", "ES1"], ["Attack", "Attack"], [24, 26])).tolist() == [7.0, 5.0]


def test_empty_cells_fall_back_to_coarser_groups():
    X = frame(["GB1", "GB1", "ES1"], ["Attack", "Defender", "Attack"], [25, 25, 25])
    model = GroupMedianRegressor().fit(X, [6.0, 8.0, 4.0])
    new = frame(["GB1", "GB1", "IT1"], ["Attack", "Attack", "Goalkeeper"], [35, 25, 25])
    # GB1 attacker aged 35: no cell, league x position gives 6; Serie A goalkeeper: overall median 6
    assert model.predict(new).tolist() == [6.0, 6.0, 6.0]
    assert model.predict(frame(["GB1"], ["Goalkeeper"], [25])).tolist() == [7.0]  # league median


def test_lookup_learns_nothing_from_rows_it_did_not_fit():
    X = frame(["GB1"] * 3, ["Attack"] * 3, [25, 25, 25])
    model = GroupMedianRegressor().fit(X, [6.0, 6.5, 7.0])
    before = model.predict(X)
    model.predict(frame(["GB1"], ["Attack"], [25]))
    assert (model.predict(X) == before).all()


def test_mdape_is_the_median_relative_error_in_euros():
    true = np.log10([1e6, 2e6, 4e6])
    pred = np.log10([1.5e6, 2e6, 2e6])  # errors 50 %, 0 %, 50 %
    assert mdape(true, pred) == pytest.approx(0.5)


def test_score_splits_known_and_new_players_and_value_bands():
    true = np.log10([5e5, 3e6, 3e7])
    pred = true + np.array([0.1, -0.2, 0.0])
    out = score(true, pred, known=[True, True, False])
    assert out["mae"] == pytest.approx(0.1)
    assert out["bias"] == pytest.approx(-0.1 / 3)
    assert out["mae_known"] == pytest.approx(0.15)
    assert out["mae_new"] == pytest.approx(0.0)
    assert out["mdape_<1m"] == pytest.approx(10**0.1 - 1)
    assert np.isnan(out["mdape_5-20m"])


def test_markdown_table():
    table = pd.DataFrame({"mae": [0.1234]}, index=pd.Index(["ridge"], name="model"))
    assert markdown(table) == "| model | mae |\n|---|---|\n| ridge | 0.123 |"
