import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor

from market_value.config import DATASET_PATH
from market_value.preprocessing import (
    AWARD_YEARS,
    INDEX_COLUMN,
    INPUT_COLUMNS,
    NEVER_YEARS,
    NOT_FEATURES,
    TARGET,
    DriftAdjustedRegressor,
    build_model,
    fill_structural,
    model_columns,
)
from market_value.split import season_folds, split_test


def synthetic(n: int, seed: int = 0) -> pd.DataFrame:
    """Rows with every model column; numeric values random, a few gaps of each kind."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({c: rng.uniform(0, 10, n) for c in INPUT_COLUMNS})
    df["league"] = rng.choice(["GB1", "ES1", "IT1", "L1", "FR1"], n)
    df["position"] = rng.choice(["Attack", "Midfield", "Defender", "Goalkeeper"], n)
    df["sub_position"] = df["position"]
    df["foot"] = rng.choice(["right", "left", "both"], n)
    df["country_of_citizenship"] = rng.choice(["Spain", "France", "Germany"], n)
    df["eu_citizen"] = pd.array(rng.integers(0, 2, n).astype(bool), dtype="boolean")
    df[INDEX_COLUMN] = rng.uniform(5_000, 15_000, n)
    df[TARGET] = 6 + rng.normal(0, 0.5, n)
    return df


def test_every_dataset_column_is_an_input_or_listed_as_not_a_feature():
    if not DATASET_PATH.exists():
        pytest.skip("dataset not built")
    columns = set(pd.read_parquet(DATASET_PATH).columns)
    assert columns == set(INPUT_COLUMNS) | set(NOT_FEATURES)


def test_structural_gaps_get_their_meaning():
    df = synthetic(3)
    df.loc[0, ["last_paid_fee", "max_paid_fee", "years_since_transfer", AWARD_YEARS[0]]] = np.nan
    out = fill_structural(df)
    assert out.loc[0, "last_paid_fee"] == 0 and out.loc[0, "max_paid_fee"] == 0
    assert out.loc[0, "has_paid_fee"] == 0 and out.loc[1, "has_paid_fee"] == 1
    assert out.loc[0, "years_since_transfer"] == NEVER_YEARS and out.loc[0, "has_moved"] == 0
    assert out.loc[0, AWARD_YEARS[0]] == NEVER_YEARS
    assert out.loc[1, "last_paid_fee"] == df.loc[1, "last_paid_fee"]


def test_calendar_gaps_stay_missing_for_boosting():
    df = synthetic(200)
    df.loc[:49, "page_views_12m"] = np.nan
    model = build_model("boosting", max_iter=5).fit(df[model_columns()], df[TARGET])
    seen = model[:-1].transform(df[model_columns()])
    assert seen["page_views_12m"].isna().sum() == 50


@pytest.mark.parametrize("kind", ["boosting", "ridge"])
def test_imputation_learns_from_training_rows_only(kind):
    train, other = synthetic(300, seed=1), synthetic(300, seed=2)
    train.loc[:9, "age"] = np.nan
    other["age"] = 99.0  # would move the median if it leaked into the fit
    model = build_model(kind).fit(train[model_columns()], train[TARGET])
    imputer = model.named_steps["columns"].named_transformers_["profile"]
    imputer = imputer[0] if hasattr(imputer, "steps") else imputer
    assert imputer.statistics_[0] == pytest.approx(train["age"].median())
    model.predict(other[model_columns()])  # fitted state is not touched by new rows
    assert imputer.statistics_[0] == pytest.approx(train["age"].median())


def test_rare_and_unseen_citizenships_are_pooled():
    train = synthetic(2_000)
    train.loc[0, "country_of_citizenship"] = "Iceland"  # one row: below the minimum share
    model = build_model("ridge").fit(train[model_columns()], train[TARGET])
    names = list(model[:-1].get_feature_names_out())
    assert "country_of_citizenship_Iceland" not in names
    assert "country_of_citizenship_infrequent_sklearn" in names
    new = synthetic(5, seed=3)
    new["country_of_citizenship"] = "Bhutan"  # never seen in training
    assert np.isfinite(model.predict(new[model_columns()])).all()


def test_drift_adjustment_adds_the_index_back():
    df = synthetic(100)
    model = DriftAdjustedRegressor(DummyRegressor()).fit(df[model_columns()], df[TARGET])
    adjusted_mean = (df[TARGET] - np.log10(df[INDEX_COLUMN])).mean()
    new = synthetic(4, seed=5)
    expected = adjusted_mean + np.log10(new[INDEX_COLUMN])
    assert model.predict(new[model_columns()]) == pytest.approx(expected.to_numpy())


def test_drift_adjustment_needs_a_known_index():
    df = synthetic(10)
    df.loc[0, INDEX_COLUMN] = np.nan
    with pytest.raises(ValueError, match=INDEX_COLUMN):
        DriftAdjustedRegressor(DummyRegressor()).fit(df[model_columns()], df[TARGET])


@pytest.mark.parametrize("kind", ["boosting", "ridge"])
def test_pipelines_run_on_the_dataset_folds(kind):
    if not DATASET_PATH.exists():
        pytest.skip("dataset not built")
    dev, _ = split_test(pd.read_parquet(DATASET_PATH))
    train, valid = season_folds(dev)[-1]
    params = {"max_iter": 20} if kind == "boosting" else {}
    model = build_model(kind, **params).fit(dev.iloc[train][model_columns()], dev.iloc[train][TARGET])
    predictions = model.predict(dev.iloc[valid][model_columns()])
    assert np.isfinite(predictions).all()
    assert np.abs(predictions - dev.iloc[valid][TARGET]).mean() < 0.4
