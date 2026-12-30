from datetime import date

import numpy as np
import pandas as pd
from synthetic_rows import synthetic

from market_value import fees
from market_value.fees import (
    CHOSEN,
    FEE_TARGET,
    TRANSFER_FEATURES,
    ValueRatioRegressor,
    build_transfers,
    fee_columns,
    fee_folds,
    frozen_fee_models,
    paid_transfers,
    score_fee_test,
    window_opens,
)
from market_value.forecast import GAP


def record(player, season, window, movement, league, fee, is_loan=False, club="A", dealing_club="B"):
    return {
        "season": season,
        "league": league,
        "club": club,
        "window": window,
        "movement": movement,
        "player_id": player,
        "dealing_club": dealing_club,
        "fee": fee,
        "is_loan": is_loan,
    }


def test_the_cut_off_is_the_window_opening():
    assert window_opens(2020, "summer") == date(2020, 6, 1)
    assert window_opens(2020, "winter") == date(2021, 1, 1)


def test_a_move_between_two_covered_clubs_counts_once_with_the_buyers_league():
    transfers = pd.DataFrame(
        [
            record(1, 2020, "summer", "out", "Serie A", 5e6),
            record(1, 2020, "summer", "in", "Premier League", 5e6),
            record(2, 2020, "summer", "out", "Laliga", 2e6),  # sold outside the eight leagues
            record(3, 2020, "summer", "out", "Laliga", 1e6, is_loan=True),
            record(4, 2020, "summer", "out", "Laliga", 0.0),
            record(5, 2020, "summer", "in", "Serie A", 3e6),  # bought and sold on in one window
            record(5, 2020, "summer", "out", "Serie A", 4e6),
        ]
    )
    moves = paid_transfers(transfers).set_index("player_id")
    assert list(moves.index) == [1, 2]
    assert moves.loc[1, "buyer_league"] == "Premier League"
    assert moves.loc[1, "seller_league"] == "Serie A"
    assert moves.loc[2, "buyer_league"] == "Other"
    assert moves.loc[1, "cutoff"] == pd.Timestamp("2020-06-01")


def test_the_buyers_league_comes_from_the_club_name_when_only_the_seller_lists_the_move():
    transfers = pd.DataFrame(
        [
            record(1, 2024, "summer", "out", "Premier League", 3e7, club="Chelsea", dealing_club="Napoli"),
            record(2, 2024, "summer", "in", "Serie A", 1e6, club="Napoli", dealing_club="Bari"),
        ]
    )
    moves = paid_transfers(transfers).set_index("player_id")
    assert moves.loc[1, "buyer_league"] == "Serie A"
    assert moves.loc[2, "seller_league"] == "Other"


def valuations():
    """Player 1 valued before and after the 2020 summer window, player 2 only long before it."""
    rows = synthetic(4, seed=3)
    rows["player_id"] = [1, 1, 1, 2]
    rows["date"] = pd.to_datetime(["2019-11-01", "2020-03-01", "2020-08-01", "2019-01-01"])
    rows["season"] = [2019, 2019, 2020, 2018]
    rows["league_name"] = "Serie A"
    rows["log_value"] = [6.5, 6.8, 7.2, 6.0]
    rows["value"] = 10.0 ** rows["log_value"]
    return rows


def test_features_come_from_the_last_valuation_before_the_window_opens():
    transfers = pd.DataFrame(
        [
            record(1, 2020, "summer", "out", "Serie A", 8e6),
            record(1, 2020, "summer", "in", "Serie A", 8e6),
            record(2, 2020, "summer", "out", "Serie A", 1e6),  # last valuation over a year earlier
        ]
    )
    rows = valuations()
    estimate = pd.Series([6.6, 7.0, 7.5, 6.1], index=rows.index)
    moves = build_transfers(rows, transfers, estimate)
    assert len(moves) == 1
    move = moves.iloc[0]
    assert move["date"] == pd.Timestamp("2020-03-01")  # not the August row
    assert np.isclose(move["log_value"], 6.8)
    assert np.isclose(move[GAP], 0.2)
    assert move["days_since_valuation"] == 92
    assert move["same_league"] == 1.0 and move["buyer_top5"] == 1.0
    assert np.isclose(move[FEE_TARGET], np.log10(8e6))


def fee_rows(n, seed, seasons):
    df = synthetic(n, seed=seed)
    rng = np.random.default_rng(seed)
    df["season"] = np.repeat(seasons, n // len(seasons))
    df["value"] = 10.0 ** df["log_value"]
    df[GAP] = rng.normal(0, 0.1, n)
    df["days_since_valuation"] = rng.uniform(0, 365, n)
    df["winter"] = rng.integers(0, 2, n).astype("float64")
    df["buyer_league"] = rng.choice(["Premier League", "Serie A", "Other"], n)
    df["buyer_top5"] = (df["buyer_league"] != "Other").astype("float64")
    df["buyer_premier_league"] = (df["buyer_league"] == "Premier League").astype("float64")
    df["buyer_saudi"] = 0.0
    df["same_league"] = 0.0
    df[FEE_TARGET] = df["log_value"] + 0.1 * df["buyer_premier_league"] + rng.normal(0, 0.2, n)
    df["fee"] = 10.0 ** df[FEE_TARGET]
    return df


def test_folds_train_only_on_earlier_seasons():
    moves = fee_rows(240, 0, np.arange(2015, 2023))
    folds = fee_folds(moves)
    assert [int(moves["season"].iloc[v[0]]) for _, v in folds] == [2019, 2020, 2021, 2022]
    for train, valid in folds:
        assert moves["season"].iloc[train].max() < moves["season"].iloc[valid].min()


def test_the_ratio_baseline_adds_the_median_log_ratio():
    X = pd.DataFrame({"log_value": [6.0, 7.0, 8.0]})
    model = ValueRatioRegressor().fit(X, [5.9, 7.1, 7.9])
    assert np.isclose(model.log_ratio_, -0.1)
    assert np.allclose(model.predict(X), [5.9, 6.9, 7.9])


def test_frozen_models_are_scored_on_the_test_season(monkeypatch):
    small = {**fees.CHOSEN_PARAMS, "max_iter": 5}
    monkeypatch.setattr(fees, "CHOSEN_PARAMS", small)
    dev, test = fee_rows(320, 1, np.arange(2017, 2025)), fee_rows(90, 2, [2025])
    results = score_fee_test(frozen_fee_models(), dev, test)
    scores = results["scores"]
    assert list(scores.index)[-1] == CHOSEN
    assert (scores["rows"] == len(test)).all()
    last_value = np.abs(test["log_value"] - test[FEE_TARGET]).mean()
    assert np.isclose(scores.loc["fee = last value", "mae"], last_value)
    segments = results["segments"]
    buyers = segments[(segments["kind"] == "buyer") & (segments["model"] == CHOSEN)]
    assert buyers["rows"].sum() == len(test)
    assert set(fee_columns()) >= set(TRANSFER_FEATURES)
