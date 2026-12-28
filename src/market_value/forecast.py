"""Forecast the next market value update: ``python -m market_value.forecast``.

Each valuation of a top-5 league player is a forecast origin. The target is the change to the
player's next Transfermarkt valuation, ``log10(next value / current value)``, wherever he plays
then. Unlike the market value model, the forecast may use the current value: it is published on
the origin date. Everything else is still taken from before the origin date:

- all dataset features of the origin row
- ``log_value``: the current value
- ``last_change`` and ``days_since_update``: change from and time since the previous valuation
- ``model_gap``: the market value model's estimate minus the current value. The estimate for a
  row in season *s* comes from a model fitted on seasons before *s* only, so no row is scored by
  a model that saw it.

Pairs are split by the date of the *target* update: validation season *s* holds the pairs whose
next valuation falls in season *s*, and its training part only pairs whose next valuation came
before season *s* started. No training target overlaps a validation or test period.

The two-part model gives the chance of a downgrade, no change or an upgrade and the size of the
change if it comes; its expected change is scored like the single regressors.

Writes ``reports/forecast_cv_results.*``, ``reports/forecast_two_part.*`` and
``reports/forecast_gap_by_age.md``;
caches the out-of-time model estimates in ``data/processed/model_gap.parquet``.
"""

import argparse
import json

import duckdb
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.dummy import DummyRegressor
from sklearn.metrics import log_loss

from market_value.baseline import GroupMedianRegressor, age_band
from market_value.config import DATASET_PATH, PROCESSED_DIR, RAW_DB, TEST_START
from market_value.evaluate import REPORTS_DIR, markdown, mdape, tuned_model
from market_value.preprocessing import TARGET, build_model, model_columns
from market_value.split import season_of

FORECAST_TARGET = "log_change"
MAX_HORIZON_DAYS = 365
FIRST_GAP_SEASON = 2016  # the market value model needs two seasons of history
GAP_PATH = PROCESSED_DIR / "model_gap.parquet"
FORECAST_PARAMS_PATH = REPORTS_DIR / "forecast_params.json"  # written by market_value.forecast_tuning
CURRENT = ["log_value", "last_change", "days_since_update"]
GAP = "model_gap"
# Changes smaller than this (log10, about 5 %) count as "unchanged" for the direction accuracy.
DEAD_ZONE = 0.02
VALUE_BANDS = (0, 1e6, 5e6, 20e6, np.inf)
TEST_SEASON = TEST_START.year
# Target seasons left out of every training set: in spring 2020 Transfermarkt cut almost every value
# for the pandemic (64 % downgrades against about 40 % otherwise), a one-off shock that made the
# downgrade chances too high in later seasons (decision log, 2026-12-27).
SHOCK_SEASONS = (2019,)


def valuation_history(db_path=RAW_DB) -> pd.DataFrame:
    """Every Transfermarkt valuation of every player in the snapshot, any league."""
    con = duckdb.connect(str(db_path), read_only=True)
    history = con.sql(
        "SELECT player_id, date, market_value_in_eur AS value FROM player_valuations "
        "WHERE market_value_in_eur > 0"
    ).df()
    con.close()
    history["date"] = pd.to_datetime(history["date"])
    history["player_id"] = history["player_id"].astype("int64")
    return history.sort_values(["player_id", "date"]).drop_duplicates(["player_id", "date"], keep="last")


def add_neighbours(dataset: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
    """Add the previous and the next valuation of each row's player, strictly before and after it."""
    rows = dataset.assign(
        date=pd.to_datetime(dataset["date"]), player_id=dataset["player_id"].astype("int64")
    )
    rows = rows.reset_index(drop=True)
    history = history.assign(player_id=history["player_id"].astype("int64"))
    order = rows.sort_values("date").index
    for side, direction in (("previous", "backward"), ("next", "forward")):
        other = history.rename(columns={"date": f"{side}_date", "value": f"{side}_value"})
        found = pd.merge_asof(
            rows.loc[order, ["player_id", "date"]],
            other.sort_values(f"{side}_date"),
            left_on="date",
            right_on=f"{side}_date",
            by="player_id",
            direction=direction,
            allow_exact_matches=False,
        )
        found.index = order
        rows[[f"{side}_date", f"{side}_value"]] = found[[f"{side}_date", f"{side}_value"]]
    return rows


def out_of_time_estimates(
    dataset: pd.DataFrame, model=None, first_season: int = FIRST_GAP_SEASON
) -> pd.Series:
    """Market value estimate per row from a model fitted on the seasons before the row's season.

    Rows of seasons before ``first_season`` get NaN.
    """
    model = tuned_model("boosting") if model is None else model
    estimate = pd.Series(np.nan, index=dataset.index)
    for season in sorted(s for s in dataset["season"].unique() if s >= first_season):
        train, rows = dataset["season"] < season, dataset["season"] == season
        fitted = clone(model).fit(dataset.loc[train, model_columns()], dataset.loc[train, TARGET])
        estimate[rows] = fitted.predict(dataset.loc[rows, model_columns()])
    return estimate


def build_pairs(dataset: pd.DataFrame, history: pd.DataFrame, estimate: pd.Series) -> pd.DataFrame:
    """Forecast pairs: origin row, its forecast features and the change to the next valuation.

    ``estimate`` is aligned with ``dataset``'s index. Origins without a next valuation within
    ``MAX_HORIZON_DAYS`` are left out.
    """
    rows = add_neighbours(dataset, history)
    rows[GAP] = estimate.to_numpy() - rows[TARGET].to_numpy()
    rows["last_change"] = rows[TARGET] - np.log10(rows["previous_value"])
    rows["days_since_update"] = (rows["date"] - rows["previous_date"]).dt.days.astype("float64")
    rows["horizon_days"] = (rows["next_date"] - rows["date"]).dt.days
    rows[FORECAST_TARGET] = np.log10(rows["next_value"]) - rows[TARGET]
    rows["target_season"] = season_of(rows["next_date"].fillna(rows["date"]))
    keep = rows["next_value"].notna() & (rows["horizon_days"] <= MAX_HORIZON_DAYS)
    return rows.loc[keep].reset_index(drop=True)


def split_forecast_test(pairs: pd.DataFrame, test_season: int = TEST_SEASON):
    """Development pairs (next valuation before the test season) and test pairs (next valuation in it)."""
    is_test = pairs["target_season"] >= test_season
    return pairs.loc[~is_test].reset_index(drop=True), pairs.loc[is_test].reset_index(drop=True)


def training_rows(pairs: pd.DataFrame) -> np.ndarray:
    """Pairs a forecast model may learn from: all but those whose next valuation is in a shock season."""
    return ~pairs["target_season"].isin(SHOCK_SEASONS).to_numpy()


def target_folds(pairs: pd.DataFrame, n_folds: int = 4) -> list[tuple[np.ndarray, np.ndarray]]:
    """Validate on the pairs whose next valuation falls in season *s*; train on pairs whose next
    valuation came before season *s* began, without the shock seasons. The last ``n_folds`` target
    seasons are validated."""
    seasons = np.sort(pairs["target_season"].unique())[-n_folds:]
    target, usable = pairs["target_season"].to_numpy(), training_rows(pairs)
    return [(np.flatnonzero((target < s) & usable), np.flatnonzero(target == s)) for s in seasons]


class ChangeLookupRegressor(GroupMedianRegressor):
    """Median change to the next valuation per age band × current value band of the training pairs."""

    def __init__(self, groups: tuple[str, ...] = ("age_band", "value_band")) -> None:
        super().__init__(groups)

    @staticmethod
    def _keys(X: pd.DataFrame) -> pd.DataFrame:
        bands = pd.cut(10.0 ** X["log_value"], VALUE_BANDS, right=False, labels=False)
        return pd.DataFrame({"age_band": age_band(X["age"]), "value_band": bands.fillna(-1)}, index=X.index)


DIRECTIONS = (-1, 0, 1)  # down, unchanged, up


class DirectionLookupClassifier(BaseEstimator):
    """Share of downgrades, unchanged values and upgrades per age band × value band of the training
    pairs; cells without training pairs fall back to the age band, then to the overall shares."""

    def fit(self, X: pd.DataFrame, y) -> "DirectionLookupClassifier":
        keys = ChangeLookupRegressor._keys(X)
        moves = pd.get_dummies(pd.Categorical(direction(y), categories=DIRECTIONS)).astype("float64")
        moves.index = keys.index
        self.cells_ = moves.groupby([keys["age_band"], keys["value_band"]]).mean()
        self.ages_ = moves.groupby(keys["age_band"]).mean()
        self.overall_ = moves.mean()
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        keys = ChangeLookupRegressor._keys(X)
        cell = self.cells_.reindex(pd.MultiIndex.from_frame(keys)).to_numpy()
        age = self.ages_.reindex(keys["age_band"]).to_numpy()
        found = np.where(np.isnan(cell), age, cell)
        return np.where(np.isnan(found), self.overall_.to_numpy(), found)


class TwoPartForecaster(RegressorMixin, BaseEstimator):
    """Chance of a downgrade, no change or an upgrade, and the size of the change if it comes.

    ``predict`` returns the expected change, so the model can be scored like a single regressor;
    ``predict_proba`` and ``predict_size`` give the two parts.

    Parameters
    ----------
    classifier : estimator
        Predicts the direction (-1, 0, 1) with ``predict_proba``.
    down, up : estimator
        Regressors fitted on the downgrades and on the upgrades of the training pairs only.
    """

    def __init__(self, classifier, down, up) -> None:
        self.classifier = classifier
        self.down = down
        self.up = up

    def fit(self, X: pd.DataFrame, y) -> "TwoPartForecaster":
        y = np.asarray(y, dtype="float64")
        moves = direction(y)
        self.classifier_ = clone(self.classifier).fit(X, moves)
        self.down_ = clone(self.down).fit(X[moves == -1], y[moves == -1])
        self.up_ = clone(self.up).fit(X[moves == 1], y[moves == 1])
        self.unchanged_ = float(np.median(y[moves == 0])) if (moves == 0).any() else 0.0
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Columns: chance of a downgrade, of no change, of an upgrade."""
        proba = self.classifier_.predict_proba(X)
        order = [list(self.classifier_.classes_).index(c) for c in DIRECTIONS]
        return proba[:, order]

    def predict_size(self, X: pd.DataFrame) -> np.ndarray:
        """Columns: log10 change if downgraded (capped at 0), if upgraded (at least 0)."""
        return np.column_stack([np.minimum(self.down_.predict(X), 0.0), np.maximum(self.up_.predict(X), 0.0)])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        proba, size = self.predict_proba(X), self.predict_size(X)
        return proba[:, 0] * size[:, 0] + proba[:, 1] * self.unchanged_ + proba[:, 2] * size[:, 1]


def two_part_model(classifier: dict | None = None, down: dict | None = None, up: dict | None = None):
    """The two-part forecast with gradient boosting in every part; each part takes its own parameters."""
    extra = [*CURRENT, GAP]
    return TwoPartForecaster(
        classifier=build_model("boosting_classifier", extra=extra, **(classifier or {})),
        down=build_model("boosting", extra=extra, **(down or {})),
        up=build_model("boosting", extra=extra, **(up or {})),
    )


def tuned_forecasts(path=None) -> dict:
    """The single regressor and the two-part model with the parameters from ``forecast_tuning``."""
    chosen = json.loads((path or FORECAST_PARAMS_PATH).read_text())
    return {
        "gradient boosting (tuned)": build_model("boosting", extra=[*CURRENT, GAP], **chosen["regressor"]),
        "two-part boosting (tuned)": two_part_model(chosen["classifier"], chosen["down"], chosen["up"]),
    }


def part_scores(model, X_train, y_train, X_valid, y_valid) -> tuple[list[dict], pd.DataFrame]:
    """Fit the two-part model and its lookup baselines on one training set, score both parts on one
    validation set.

    Returns
    -------
    tuple
        One row per model with the log loss of the direction and the MAE of the size within the
        actual downgrades and upgrades; and the downgrade chance of the two-part model next to
        whether a downgrade came, for the calibration table.
    """
    y_train, y_valid = np.asarray(y_train, dtype="float64"), np.asarray(y_valid, dtype="float64")
    moves, train_moves = direction(y_valid), direction(y_train)
    fitted = clone(model).fit(X_train, y_train)
    lookup = DirectionLookupClassifier().fit(X_train, y_train)
    sizes = [
        ChangeLookupRegressor().fit(X_train[train_moves == value], y_train[train_moves == value])
        for value in (-1, 1)
    ]
    prior = np.tile([(train_moves == c).mean() for c in DIRECTIONS], (len(y_valid), 1))
    proba = fitted.predict_proba(X_valid)
    candidates = {
        "overall shares": (prior, None),
        "lookup age x value": (
            lookup.predict_proba(X_valid),
            np.column_stack([size.predict(X_valid) for size in sizes]),
        ),
        "two-part boosting": (proba, fitted.predict_size(X_valid)),
    }
    rows = []
    for name, (chance, size) in candidates.items():
        row = {"model": name, "log_loss": log_loss(moves, chance, labels=list(DIRECTIONS))}
        for column, (part, value) in enumerate((("down", -1), ("up", 1))):
            hit = moves == value
            row[f"mae_size_{part}"] = (
                float(np.mean(np.abs(size[hit, column] - y_valid[hit]))) if size is not None else np.nan
            )
        rows.append(row)
    return rows, pd.DataFrame({"p_down": proba[:, 0], "down": moves == -1})


def calibration_table(pooled: pd.DataFrame) -> pd.DataFrame:
    """Pairs, mean predicted and actual downgrade share per tenth of the predicted chance."""
    pooled = pooled.assign(bin=pd.cut(pooled["p_down"], np.linspace(0, 1, 11), include_lowest=True))
    return pooled.groupby("bin", observed=True).agg(
        pairs=("down", "size"), predicted=("p_down", "mean"), actual=("down", "mean")
    )


def two_part_scores(dev: pd.DataFrame, model=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score both parts in the target folds against their lookup baselines.

    Returns
    -------
    tuple of pandas.DataFrame
        Per model and fold: log loss of the direction and MAE of the size within the actual
        downgrades and upgrades; and the calibration of the downgrade chance (all folds pooled).
    """
    model = two_part_model() if model is None else model
    X, y = dev[forecast_columns()], dev[FORECAST_TARGET].to_numpy()
    rows, calibration = [], []
    for train, valid in target_folds(dev):
        season = int(dev["target_season"].iloc[valid[0]])
        fold_rows, chances = part_scores(model, X.iloc[train], y[train], X.iloc[valid], y[valid])
        rows += [{**row, "season": season} for row in fold_rows]
        calibration.append(chances)
    return pd.DataFrame(rows), calibration_table(pd.concat(calibration))


def forecast_columns() -> list[str]:
    """Columns the forecast models take as ``X``."""
    return [*model_columns(), *CURRENT, GAP]


def forecast_models(path=None, boosting_params: dict | None = None) -> dict:
    """Both baselines and the candidate models with default settings, with and without the market
    value model's gap; the tuned models join once ``reports/forecast_params.json`` exists."""
    params, path = boosting_params or {}, path or FORECAST_PARAMS_PATH
    models = {
        "unchanged": DummyRegressor(strategy="constant", constant=0.0),
        "lookup age x value": ChangeLookupRegressor(),
        "ridge": build_model("ridge", extra=[*CURRENT, GAP]),
        "gradient boosting without gap": build_model("boosting", extra=CURRENT, **params),
        "gradient boosting": build_model("boosting", extra=[*CURRENT, GAP], **params),
        "two-part boosting": two_part_model(down=params, up=params),
    }
    if path.exists():
        models.update(tuned_forecasts(path))
    return models


def direction(change: np.ndarray) -> np.ndarray:
    """-1 for down, 0 for unchanged (within the dead zone), 1 for up."""
    change = np.asarray(change, dtype="float64")
    return np.where(change > DEAD_ZONE, 1, np.where(change < -DEAD_ZONE, -1, 0))


def forecast_score(y_true, y_pred, current) -> dict:
    """Error of the forecast change and of the forecast next value, plus direction accuracy."""
    y_true, y_pred = np.asarray(y_true, dtype="float64"), np.asarray(y_pred, dtype="float64")
    current = np.asarray(current, dtype="float64")
    truth, guess = direction(y_true), direction(y_pred)
    out = {
        "rows": len(y_true),
        "mae": float(np.mean(np.abs(y_pred - y_true))),
        "bias": float(np.mean(y_pred - y_true)),
        "mdape": mdape(current + y_true, current + y_pred),
        "direction_accuracy": float(np.mean(truth == guess)),
    }
    for name, value in (("down", -1), ("up", 1)):
        hit = guess[truth == value] == value
        out[f"recall_{name}"] = float(hit.mean()) if hit.size else np.nan
    return out


def cross_validate_forecasts(models: dict, dev: pd.DataFrame) -> pd.DataFrame:
    """Fit every model on the training pairs of each target fold and score its validation season."""
    X, y = dev[forecast_columns()], dev[FORECAST_TARGET]
    rows = []
    for train, valid in target_folds(dev):
        season = int(dev["target_season"].iloc[valid[0]])
        for name, model in models.items():
            fitted = clone(model).fit(X.iloc[train], y.iloc[train])
            prediction = fitted.predict(X.iloc[valid])
            current = dev[TARGET].iloc[valid]
            rows.append(
                {"model": name, "season": season, **forecast_score(y.iloc[valid], prediction, current)}
            )
    return pd.DataFrame(rows)


def gap_by_age(dev: pd.DataFrame) -> pd.DataFrame:
    """Share of downgrades and upgrades at the next valuation per model gap fifth and age band."""
    data = dev.dropna(subset=[GAP]).copy()
    data["gap"] = pd.qcut(
        data[GAP], 5, labels=["model far below", "below", "close", "above", "model far above"]
    )
    data["age"] = age_band(data["age"])
    moves = direction(data[FORECAST_TARGET])
    data["down"], data["up"] = moves == -1, moves == 1
    table = data.groupby(["age", "gap"], observed=True)[["down", "up"]].mean().unstack("gap")
    order = [
        band for band in age_band(pd.Series(range(15, 40), dtype="float64")).unique() if band in table.index
    ]
    return table.loc[order]  # players without an age are too few for a row


def _season_label(season: int) -> str:
    return f"{season}/{(season + 1) % 100:02d}"


def load_pairs(data_path=DATASET_PATH, refresh_gap: bool = False) -> pd.DataFrame:
    """All forecast pairs, with the out-of-time estimates taken from the cache when it exists."""
    dataset = pd.read_parquet(data_path)
    if GAP_PATH.exists() and not refresh_gap:
        cached = pd.read_parquet(GAP_PATH)
        keys = dataset[["player_id", "date"]]
        estimate = keys.merge(cached, on=["player_id", "date"], how="left")["estimate"]
    else:
        estimate = out_of_time_estimates(dataset)
        dataset[["player_id", "date"]].assign(estimate=estimate.to_numpy()).to_parquet(GAP_PATH)
    return build_pairs(dataset, valuation_history(), estimate)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default=DATASET_PATH, help="dataset built by market_value.data")
    parser.add_argument("--refresh-gap", action="store_true", help="recompute the out-of-time estimates")
    args = parser.parse_args()
    dev, _ = split_forecast_test(load_pairs(args.data, args.refresh_gap))  # test targets never scored here
    results = cross_validate_forecasts(forecast_models(), dev)
    REPORTS_DIR.mkdir(exist_ok=True)
    results.to_csv(REPORTS_DIR / "forecast_cv_results.csv", index=False)
    order = list(dict.fromkeys(results["model"]))
    metrics = [c for c in results.columns if c not in ("model", "season", "rows")]
    table = results.groupby("model")[metrics].mean().loc[order]
    per_fold = results.pivot_table(index="model", columns="season", values="mae", sort=False)
    per_fold.columns = [f"mae {_season_label(s)}" for s in per_fold.columns]
    seasons = sorted(results["season"].unique())
    text = (
        "# Next-update forecast: season-fold results\n\n"
        f"Pairs grouped by the season of the next valuation, validated on {_season_label(seasons[0])} to "
        f"{_season_label(seasons[-1])}. `mae` and `bias` of the log10 change, `mdape` of the next value, "
        f"directions with changes under {DEAD_ZONE} (about 5 %) counted as unchanged.\n\n"
        + markdown(table)
        + "\n\n## MAE per validation season\n\n"
        + markdown(per_fold)
        + "\n"
    )
    (REPORTS_DIR / "forecast_cv_results.md").write_text(text)
    gaps = gap_by_age(dev)
    gaps.columns = [f"{kind} · {gap}" for kind, gap in gaps.columns]
    (REPORTS_DIR / "forecast_gap_by_age.md").write_text(
        "# Next valuation by model gap and age\n\n"
        "Development pairs. Gap = market value model estimate (fitted on earlier seasons) minus the "
        "current value, in fifths; shares of downgrades and upgrades at the next valuation.\n\n"
        + markdown(gaps)
        + "\n"
    )
    two_part = tuned_forecasts()["two-part boosting (tuned)"] if FORECAST_PARAMS_PATH.exists() else None
    parts, calibration = two_part_scores(dev, two_part)
    parts.to_csv(REPORTS_DIR / "forecast_two_part.csv", index=False)
    part_means = parts.groupby("model")[["log_loss", "mae_size_down", "mae_size_up"]].mean()
    calibration.index = calibration.index.astype(str)
    (REPORTS_DIR / "forecast_two_part.md").write_text(
        "# Two-part forecast: direction and size\n\n"
        "Season folds as above. `log_loss` of the chance of a downgrade, no change or an upgrade; "
        "`mae_size_*`: log10 error of the predicted size within the actual downgrades and upgrades.\n\n"
        + markdown(part_means.loc[list(dict.fromkeys(parts["model"]))])
        + "\n\n## Calibration of the downgrade chance\n\n"
        + markdown(calibration.rename_axis("predicted chance"))
        + "\n"
    )
    print(text)
    print(markdown(gaps))
    print(markdown(part_means))
    print(markdown(calibration))


if __name__ == "__main__":
    main()
