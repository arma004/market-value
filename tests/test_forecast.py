import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from synthetic_rows import synthetic

from market_value.forecast import (
    FORECAST_TARGET,
    GAP,
    ChangeLookupRegressor,
    DirectionLookupClassifier,
    add_neighbours,
    build_pairs,
    direction,
    forecast_columns,
    forecast_models,
    forecast_score,
    out_of_time_estimates,
    target_folds,
    two_part_model,
    two_part_scores,
)
from market_value.preprocessing import TARGET


def history():
    return pd.DataFrame({
        "player_id": [1, 1, 1, 1, 2],
        "date": pd.to_datetime(["2020-01-01", "2020-06-01", "2020-12-01", "2022-06-01", "2020-06-01"]),
        "value": [1e6, 2e6, 4e6, 8e6, 5e6],
    })  # fmt: skip


def origins():
    return pd.DataFrame({
        "player_id": [1, 1, 2],
        "date": pd.to_datetime(["2020-06-01", "2020-12-01", "2020-06-01"]),
        TARGET: np.log10([2e6, 4e6, 5e6]),
    })  # fmt: skip


def test_neighbours_are_strictly_before_and_after_the_origin():
    rows = add_neighbours(origins(), history())
    assert rows["previous_value"].tolist()[:2] == [1e6, 2e6]
    assert rows["next_value"].tolist()[:2] == [4e6, 8e6]
    assert rows[["previous_value", "next_value"]].iloc[2].isna().all()


def test_pairs_hold_the_change_and_drop_far_or_missing_next_valuations():
    pairs = build_pairs(origins(), history(), pd.Series([6.0, 6.5, 7.0]))
    assert len(pairs) == 1  # 2020-12-01 -> 2022-06-01 is too far, player 2 has no next valuation
    row = pairs.iloc[0]
    assert np.isclose(row[FORECAST_TARGET], np.log10(2))
    assert np.isclose(row["last_change"], np.log10(2))
    assert row["days_since_update"] == 152 and row["target_season"] == 2020
    assert np.isclose(row[GAP], 6.0 - np.log10(2e6))


def test_target_folds_train_only_on_earlier_targets():
    pairs = pd.DataFrame({"target_season": np.repeat(np.arange(2016, 2025), 10)})
    folds = target_folds(pairs)
    assert [int(pairs.target_season.iloc[v[0]]) for _, v in folds] == [2021, 2022, 2023, 2024]
    for train, valid in folds:
        assert pairs.target_season.iloc[train].max() < pairs.target_season.iloc[valid].min()
        assert 2019 not in set(pairs.target_season.iloc[train])  # the pandemic cuts stay out


def test_out_of_time_estimates_only_use_earlier_seasons():
    df = synthetic(120)
    df["season"] = np.repeat([2014, 2015, 2016, 2017], 30)
    estimate = out_of_time_estimates(df, DummyRegressor(strategy="mean"), first_season=2016)
    assert estimate[df.season < 2016].isna().all()
    assert np.allclose(estimate[df.season == 2016], df.loc[df.season < 2016, TARGET].mean())
    assert np.allclose(estimate[df.season == 2017], df.loc[df.season < 2017, TARGET].mean())


def test_change_lookup_uses_age_and_value_band_with_fallback():
    X = pd.DataFrame({"age": [22, 22, 34, 34], "log_value": np.log10([5e5, 5e5, 3e7, 3e7])})
    model = ChangeLookupRegressor().fit(X, [0.1, 0.3, -0.2, -0.4])
    new = pd.DataFrame({"age": [22, 34, 34], "log_value": np.log10([5e5, 3e7, 5e5])})
    assert np.allclose(model.predict(new), [0.2, -0.3, -0.3])  # last row falls back to its age band


def test_direction_and_scores():
    assert direction([0.05, 0.01, -0.03]).tolist() == [1, 0, -1]
    out = forecast_score([0.1, -0.1, 0.0, -0.1], [0.05, -0.05, 0.0, 0.0], current=[6, 6, 6, 6])
    assert out["direction_accuracy"] == 0.75 and out["recall_down"] == 0.5 and out["recall_up"] == 1.0
    assert np.isclose(out["mae"], 0.05)


def test_forecast_models_fit_on_forecast_columns(tmp_path):
    df = synthetic(200)
    df["last_change"], df["days_since_update"] = 0.0, 150.0
    df[GAP] = np.where(np.arange(200) < 50, np.nan, 0.1)
    y = np.random.default_rng(0).normal(0, 0.1, 200)
    for name, model in forecast_models(tmp_path / "missing.json", {"max_iter": 5}).items():
        prediction = model.fit(df[forecast_columns()], y).predict(df[forecast_columns()])
        assert np.isfinite(prediction).all(), name


def test_direction_lookup_falls_back_to_the_age_band():
    X = pd.DataFrame({"age": [22, 22, 22, 34], "log_value": np.log10([5e5, 5e5, 3e7, 3e7])})
    model = DirectionLookupClassifier().fit(X, [-0.1, 0.1, 0.0, -0.1])
    new = pd.DataFrame({"age": [22, 34, 40], "log_value": np.log10([5e5, 5e5, 5e5])})
    proba = model.predict_proba(new)
    assert np.allclose(proba[0], [0.5, 0.0, 0.5])  # own cell
    assert np.allclose(proba[1], [1.0, 0.0, 0.0])  # age band 33+ only has a downgrade
    assert np.allclose(proba.sum(axis=1), 1)


def test_two_part_forecaster_combines_chances_and_sizes():
    df = synthetic(300)
    df["last_change"], df["days_since_update"], df[GAP] = 0.0, 150.0, 0.0
    y = np.random.default_rng(1).choice([-0.2, 0.0, 0.1], 300)
    model = two_part_model({"max_iter": 5}, {"max_iter": 5}, {"max_iter": 5}).fit(df[forecast_columns()], y)
    X = df[forecast_columns()]
    proba, size = model.predict_proba(X), model.predict_size(X)
    assert np.allclose(proba.sum(axis=1), 1)
    assert (size[:, 0] <= 0).all() and (size[:, 1] >= 0).all()
    expected = proba[:, 0] * size[:, 0] + proba[:, 1] * model.unchanged_ + proba[:, 2] * size[:, 1]
    assert np.allclose(model.predict(X), expected)


def test_two_part_scores_cover_every_fold_and_baseline():
    df = synthetic(400)
    df["last_change"], df["days_since_update"], df[GAP] = 0.0, 150.0, 0.0
    df[FORECAST_TARGET] = np.random.default_rng(2).choice([-0.2, 0.0, 0.1], 400)
    df["target_season"] = np.repeat(np.arange(2017, 2025), 50)
    scores, calibration = two_part_scores(
        df, two_part_model({"max_iter": 5}, {"max_iter": 5}, {"max_iter": 5})
    )
    assert len(scores) == 4 * 3 and scores["log_loss"].gt(0).all()
    assert scores.loc[scores.model == "overall shares", "mae_size_down"].isna().all()
    assert calibration["pairs"].sum() == 200


def test_subset_folds_map_positions_into_the_subset():
    from market_value.forecast_tuning import subset_folds

    folds = [(np.arange(0, 6), np.arange(6, 10))]
    mask = np.array([1, 0, 1, 1, 0, 0, 1, 0, 1, 1], bool)
    ((train, valid),) = subset_folds(folds, mask)
    assert train.tolist() == [0, 1, 2] and valid.tolist() == [3, 4, 5]


def test_search_table_names_the_metric():
    from market_value.tuning import candidates_table, search

    df = synthetic(300)
    df["last_change"], df["days_since_update"], df[GAP] = 0.0, 150.0, 0.0
    y = direction(np.random.default_rng(3).choice([-0.2, 0.0, 0.1], 300))
    folds = [(np.arange(100), np.arange(100, 200)), (np.arange(200), np.arange(200, 300))]
    model = forecast_models()["two-part boosting"].classifier
    searcher = search(
        model, {"model__max_iter": [3, 5]}, df[forecast_columns()], y, folds, scoring="neg_log_loss"
    )
    table = candidates_table(searcher, "log_loss")
    assert {"train_log_loss", "validation_log_loss"} <= set(table.columns)
    assert (table["validation_log_loss"] > 0).all()


def test_tuned_forecasts_join_the_comparison(tmp_path):
    import json

    small = {"max_iter": 5}
    path = tmp_path / "forecast_params.json"
    path.write_text(json.dumps({"classifier": small, "down": small, "up": small, "regressor": small}))
    models = forecast_models(path)
    assert {"gradient boosting (tuned)", "two-part boosting (tuned)"} <= set(models)
    two_part = models["two-part boosting (tuned)"]
    assert two_part.classifier.get_params()["model__max_iter"] == 5
    assert "two-part boosting (tuned)" not in forecast_models(tmp_path / "missing.json")
