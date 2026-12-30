"""Predict transfer fees: ``python -m market_value.fees``.

The unit is a permanent transfer with a paid fee (loans left out) of a player who has a top-5 league
valuation in the 365 days before the transfer window opens. Fees and the population come from
eordo/transfermarkt-data, whose coverage does not depend on how a career went on later.

The source names the window, not the day, so the cut-off is the window opening: 1 June for the
summer, 1 January for the winter. Every feature is taken from before it:

- the market value model inputs of the player's last top-5 valuation row before the cut-off
- ``log_value``: that valuation; here it is allowed, the fee is a different quantity
- ``model_gap``: the out-of-time market value estimate minus that valuation (as in the forecast)
- ``days_since_valuation``, ``winter`` and four flags on the buying club's league; the buyer is
  treated as known, as in a negotiation

Transfers are split by season, like the valuations: validation on 2021/22 to 2024/25, each fold
trained on the seasons before it; the test season 2025/26 is scored once with ``--final-test``.
The source ends after the summer window 2025, so the test season holds that window only.

Writes ``reports/fee_cv_results.*``; with ``--final-test`` ``reports/fee_test_results.*`` and
``reports/fee_test_segments.csv``. A second test run is refused unless ``--rerun`` is passed.
"""

import argparse
from datetime import date

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone

from market_value.config import DATASET_PATH, TEST_START
from market_value.evaluate import REPORTS_DIR, markdown, mdape
from market_value.forecast import GAP, GAP_PATH
from market_value.preprocessing import TARGET, DriftAdjustedRegressor, build_model, model_columns
from market_value.sources.transfers import TRANSFERS_PATH

FEE_TARGET = "log_fee"
LOOKBACK_DAYS = 365
FIRST_SEASON = 2014  # the dataset starts in August 2014
TEST_SEASON = TEST_START.year
N_FOLDS = 4
VALUE = "value"  # last valuation in euros, the offset of the value-relative models
TOP5 = {"Premier League", "Laliga", "Bundesliga", "Serie A", "Ligue 1"}
# The dataset spells La Liga differently from eordo.
LEAGUE_NAMES = {"LaLiga": "Laliga"}
TRANSFER_FEATURES = [
    "log_value",
    GAP,
    "days_since_valuation",
    "winter",
    "buyer_top5",
    "buyer_premier_league",
    "buyer_saudi",
    "same_league",
]
# Fee shares the predictions should hit: within 25 % of the actual fee.
CLOSE = 0.25
RESULTS_PATH = REPORTS_DIR / "fee_test_results.csv"


def window_opens(season: int, window: str) -> date:
    """Cut-off of a transfer: the day its window opens."""
    return date(season, 6, 1) if window == "summer" else date(season + 1, 1, 1)


def paid_transfers(transfers: pd.DataFrame, first_season: int = FIRST_SEASON) -> pd.DataFrame:
    """One row per permanent paid transfer: player, season, window, fee and the buyer's league.

    A move between two clubs of the source can appear twice (once per club). The buyer's league is
    "Other" when the buying club is not among the clubs of the eight leagues that season.
    Windows in which a player was paid for twice (bought and sold on) are ambiguous and dropped.
    """
    paid = transfers[(transfers["fee"] > 0) & ~transfers["is_loan"] & (transfers["season"] >= first_season)]
    # The source often lists a move under one of the two clubs only; the other club's league then
    # comes from the clubs the source lists per league and season.
    clubs = transfers.drop_duplicates(["season", "club"]).set_index(["season", "club"])["league"]
    other = pd.MultiIndex.from_arrays([paid["season"], paid["dealing_club"]])
    dealing_league = pd.Series(clubs.reindex(other).to_numpy(), index=paid.index)
    is_in = paid["movement"] == "in"
    paid = paid.assign(
        buyer_league=paid["league"].where(is_in, dealing_league),
        seller_league=dealing_league.where(is_in, paid["league"]),
    )
    keys = ["player_id", "season", "window"]
    grouped = paid.groupby(keys)
    one_fee = grouped["fee"].transform("nunique") == 1
    paid = paid[one_fee]
    out = paid.groupby(keys).agg(  # "first" skips the missing league of the other club's record
        fee=("fee", "first"), buyer_league=("buyer_league", "first"), seller_league=("seller_league", "first")
    )
    out = out.fillna({"buyer_league": "Other", "seller_league": "Other"}).reset_index()
    cutoffs = [window_opens(s, w) for s, w in zip(out["season"], out["window"], strict=True)]
    out["cutoff"] = pd.to_datetime(cutoffs).astype("datetime64[ns]")
    out["player_id"] = out["player_id"].astype("int64")
    return out


def build_transfers(dataset: pd.DataFrame, transfers: pd.DataFrame, estimate: pd.Series) -> pd.DataFrame:
    """Transfer rows with the features of the player's last valuation row before the cut-off.

    ``estimate`` is aligned with ``dataset``'s index. Transfers without a valuation row in the
    ``LOOKBACK_DAYS`` before the cut-off are left out.
    """
    rows = dataset.assign(
        date=pd.to_datetime(dataset["date"]).astype("datetime64[ns]"),
        player_id=dataset["player_id"].astype("int64"),
        estimate=estimate.to_numpy(),
    )
    moves = paid_transfers(transfers).sort_values("cutoff")
    found = pd.merge_asof(
        moves,
        rows.sort_values("date"),
        left_on="cutoff",
        right_on="date",
        by="player_id",
        direction="backward",
        allow_exact_matches=False,
        tolerance=pd.Timedelta(days=LOOKBACK_DAYS),
        suffixes=("", "_valuation"),
    )
    found = found[found["date"].notna()].copy()
    found = found.drop(columns="season_valuation")
    found[GAP] = found["estimate"] - found[TARGET]
    found["days_since_valuation"] = (found["cutoff"] - found["date"]).dt.days.astype("float64")
    found["winter"] = (found["window"] == "winter").astype("float64")
    found["buyer_top5"] = found["buyer_league"].isin(TOP5).astype("float64")
    found["buyer_premier_league"] = (found["buyer_league"] == "Premier League").astype("float64")
    found["buyer_saudi"] = (found["buyer_league"] == "Saudi Pro League").astype("float64")
    league = found["league_name"].replace(LEAGUE_NAMES)
    found["same_league"] = (found["buyer_league"] == league).astype("float64")
    found[FEE_TARGET] = np.log10(found["fee"])
    return found.sort_values(["season", "cutoff", "player_id"]).reset_index(drop=True)


def split_fee_test(moves: pd.DataFrame, test_season: int = TEST_SEASON):
    """Development transfers (seasons before the test season) and test transfers."""
    is_test = moves["season"] >= test_season
    return moves.loc[~is_test].reset_index(drop=True), moves.loc[is_test].reset_index(drop=True)


def fee_folds(moves: pd.DataFrame, n_folds: int = N_FOLDS) -> list[tuple[np.ndarray, np.ndarray]]:
    """Validate on transfer season *s*, train on the seasons before it; the last ``n_folds`` seasons."""
    season = moves["season"].to_numpy()
    return [(np.flatnonzero(season < s), np.flatnonzero(season == s)) for s in np.unique(season)[-n_folds:]]


def fee_columns() -> list[str]:
    """Columns the fee models take as ``X``."""
    return [*model_columns(), *TRANSFER_FEATURES, VALUE]


class ValueRatioRegressor(RegressorMixin, BaseEstimator):
    """The last market value times the median fee/value ratio of the training transfers."""

    def fit(self, X: pd.DataFrame, y) -> "ValueRatioRegressor":
        self.log_ratio_ = float(np.median(np.asarray(y, dtype="float64") - X["log_value"].to_numpy()))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return X["log_value"].to_numpy(dtype="float64") + self.log_ratio_


class LastValueRegressor(RegressorMixin, BaseEstimator):
    """Fee = last market value."""

    def fit(self, X: pd.DataFrame, y) -> "LastValueRegressor":
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return X["log_value"].to_numpy(dtype="float64")


def relative(model) -> DriftAdjustedRegressor:
    """``model`` fitted on log10(fee / last value); the value is added back on predict."""
    return DriftAdjustedRegressor(model, index_column=VALUE)


# Few rows (about 400 per season), so the boosting grid stays small and strongly regularised.
BOOSTING_GRID = [
    {"learning_rate": 0.05, "max_iter": it, "max_leaf_nodes": leaves, "min_samples_leaf": leaf,
     "l2_regularization": 1.0}
    for it in (150, 400)
    for leaves in (7, 15)
    for leaf in (20, 50)
]  # fmt: skip
RIDGE_ALPHAS = (10.0, 100.0, 1000.0)


def _boosting_name(p: dict) -> str:
    return f"{p['max_iter']} trees, {p['max_leaf_nodes']} leaves, min leaf {p['min_samples_leaf']}"


def fee_models() -> dict:
    """Both baselines and the candidates: Ridge and boosting, on the fee and relative to the value."""
    models = {"fee = last value": LastValueRegressor(), "value x median ratio": ValueRatioRegressor()}
    for alpha in RIDGE_ALPHAS:
        ridge = build_model("ridge", extra=TRANSFER_FEATURES, alpha=alpha)
        models[f"ridge alpha {alpha:g}"] = ridge
        models[f"ridge alpha {alpha:g} (relative)"] = relative(ridge)
    for params in BOOSTING_GRID:
        boosting = build_model("boosting", extra=TRANSFER_FEATURES, **params)
        models[f"boosting {_boosting_name(params)}"] = boosting
        models[f"boosting {_boosting_name(params)} (relative)"] = relative(boosting)
    return models


# Chosen in the season folds (decision log, 2026-12-30): the smallest boosting setting, also the best
# mean MAE and MdAPE; the relative Ridge, 0.001 behind, stays as the linear reference.
CHOSEN = "boosting 150 trees, 7 leaves, min leaf 50"
CHOSEN_PARAMS = {"learning_rate": 0.05, "max_iter": 150, "max_leaf_nodes": 7, "min_samples_leaf": 50,
                 "l2_regularization": 1.0}  # fmt: skip
REFERENCE = "ridge alpha 1000 (relative)"


def frozen_fee_models() -> dict:
    """The chosen model, the linear reference and both baselines, as frozen for the test season."""
    return {
        "fee = last value": LastValueRegressor(),
        "value x median ratio": ValueRatioRegressor(),
        REFERENCE: relative(build_model("ridge", extra=TRANSFER_FEATURES, alpha=1000.0)),
        CHOSEN: build_model("boosting", extra=TRANSFER_FEATURES, **CHOSEN_PARAMS),
    }


def buyer_group(moves: pd.DataFrame) -> pd.Series:
    """Premier League, other top-5 league or outside the top five, by the buying club."""
    group = np.where(moves["buyer_league"] == "Premier League", "Premier League", "other top-5 league")
    return pd.Series(np.where(moves["buyer_top5"] == 1, group, "outside the top five"), index=moves.index)


FEE_BANDS = ["under €1m", "€1-5m", "€5-20m", "€20m+"]
SEGMENT_ORDER = ["Premier League", "other top-5 league", "outside the top five", *FEE_BANDS]


def fee_band(fee: pd.Series) -> pd.Series:
    """Fee bands in euros, lower bounds inclusive."""
    return pd.cut(fee, [0, 1e6, 5e6, 20e6, np.inf], right=False, labels=FEE_BANDS).astype(str)


def score_fee_test(models: dict, dev: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Fit every model on all development transfers and score the test transfers.

    Returns
    -------
    dict
        ``scores``: one row of metrics per model; ``segments``: MAE and bias of each model per buyer
        group and fee band; ``fitted``: the fitted models by name.
    """
    X_test, y_test = test[fee_columns()], test[FEE_TARGET].to_numpy()
    segments = {"buyer": buyer_group(test).to_numpy(), "fee band": fee_band(test["fee"]).to_numpy()}
    rows, fitted, parts = [], {}, []
    for name, model in models.items():
        fitted[name] = clone(model).fit(dev[fee_columns()], dev[FEE_TARGET])
        prediction = fitted[name].predict(X_test)
        rows.append({"model": name, **fee_score(y_test, prediction)})
        error = pd.Series(prediction - y_test)
        for kind, labels in segments.items():
            stats = error.groupby(labels).agg(rows="size", mae=lambda e: e.abs().mean(), bias="mean")
            parts.append(stats.assign(model=name, kind=kind).rename_axis("segment").reset_index())
    return {
        "scores": pd.DataFrame(rows).set_index("model"),
        "segments": pd.concat(parts, ignore_index=True),
        "fitted": fitted,
    }


def test_report(results: dict, test: pd.DataFrame, validation: pd.DataFrame | None) -> str:
    """The Markdown report of the test season."""
    scores = results["scores"]
    text = (
        "# Transfer fees: test season results\n\n"
        f"Models fitted on every development season and scored once on the {len(test):,} transfers of "
        f"season {_season_label(int(test['season'].min()))} (the source ends after the summer window). "
        f"`mae` and `bias` of log10(fee), `mdape` of the fee, `within_25`: share of fees predicted within "
        f"{CLOSE:.0%}.\n\n" + markdown(scores.drop(columns="rows"))
    )
    if validation is not None:
        compare = pd.DataFrame(
            {"validation mae": validation["mae"], "test mae": scores["mae"],
             "validation mdape": validation["mdape"], "test mdape": scores["mdape"]}
        ).loc[scores.index]  # fmt: skip
        text += "\n\n## Test against validation\n\nValidation: mean over the four season folds.\n\n"
        text += markdown(compare)
    segments = results["segments"]
    for kind in segments["kind"].unique():
        part = segments[segments["kind"] == kind]
        table = part.pivot_table(index="segment", columns="model", values="mae", sort=False)
        table = table.loc[[g for g in SEGMENT_ORDER if g in table.index], list(scores.index)]
        table.insert(0, "transfers", part.drop_duplicates("segment").set_index("segment")["rows"])
        bias = part[part["model"] == CHOSEN].set_index("segment")["bias"]
        table[f"bias {CHOSEN}"] = bias
        text += f"\n\n## MAE per {kind}\n\n" + markdown(table)
    return text + "\n"


def fee_score(y_true, y_pred) -> dict:
    """Log10 error, bias, median percentage error and the share within ``CLOSE`` of the fee."""
    y_true, y_pred = np.asarray(y_true, dtype="float64"), np.asarray(y_pred, dtype="float64")
    ratio = 10.0 ** (y_pred - y_true)
    return {
        "rows": len(y_true),
        "mae": float(np.mean(np.abs(y_pred - y_true))),
        "bias": float(np.mean(y_pred - y_true)),
        "mdape": mdape(y_true, y_pred),
        "within_25": float(np.mean(np.abs(ratio - 1) <= CLOSE)),
    }


def cross_validate_fees(models: dict, dev: pd.DataFrame) -> pd.DataFrame:
    """Fit every model on the seasons before each validation season and score that season."""
    X, y = dev[fee_columns()], dev[FEE_TARGET]
    rows = []
    for train, valid in fee_folds(dev):
        season = int(dev["season"].iloc[valid[0]])
        for name, model in models.items():
            fitted = clone(model).fit(X.iloc[train], y.iloc[train])
            scores = fee_score(y.iloc[valid], fitted.predict(X.iloc[valid]))
            rows.append({"model": name, "season": season, **scores})
    return pd.DataFrame(rows)


def load_transfers(data_path=DATASET_PATH, transfers_path=TRANSFERS_PATH) -> pd.DataFrame:
    """All fee rows; the out-of-time estimates come from the forecast's cache."""
    if not GAP_PATH.exists():
        raise FileNotFoundError(f"{GAP_PATH} is missing; run `python -m market_value.forecast` first")
    dataset = pd.read_parquet(data_path)
    cached = pd.read_parquet(GAP_PATH)
    estimate = dataset[["player_id", "date"]].merge(cached, on=["player_id", "date"], how="left")["estimate"]
    return build_transfers(dataset, pd.read_parquet(transfers_path), estimate)


def _season_label(season: int) -> str:
    return f"{season}/{(season + 1) % 100:02d}"


def cv_report(results: pd.DataFrame) -> str:
    order = list(dict.fromkeys(results["model"]))
    metrics = ["mae", "bias", "mdape", "within_25"]
    table = results.groupby("model")[metrics].mean().loc[order]
    per_fold = results.pivot_table(index="model", columns="season", values="mae", sort=False)
    per_fold.columns = [f"mae {_season_label(s)}" for s in per_fold.columns]
    counts = results.drop_duplicates("season").set_index("season")["rows"]
    seasons = ", ".join(f"{_season_label(s)}: {n}" for s, n in counts.items())
    return (
        "# Transfer fees: season-fold results\n\n"
        f"Transfers per validation season: {seasons}. `mae` and `bias` of log10(fee), `mdape` of the fee, "
        f"`within_25`: share of fees predicted within {CLOSE:.0%}. `(relative)` models learn "
        "log10(fee / last value).\n\n"
        + markdown(table)
        + "\n\n## MAE per validation season\n\n"
        + markdown(per_fold)
        + "\n"
    )


def final_test(dev: pd.DataFrame, test: pd.DataFrame) -> str:
    """Score the frozen models once on the test season and write ``reports/fee_test_results.*``."""
    results = score_fee_test(frozen_fee_models(), dev, test)
    cv_path = REPORTS_DIR / "fee_cv_results.csv"
    validation = None
    if cv_path.exists():
        validation = pd.read_csv(cv_path).groupby("model")[["mae", "mdape"]].mean()
        validation = validation.reindex(results["scores"].index)
    REPORTS_DIR.mkdir(exist_ok=True)
    results["scores"].to_csv(RESULTS_PATH)
    results["segments"].to_csv(REPORTS_DIR / "fee_test_segments.csv", index=False)
    text = test_report(results, test, validation)
    (REPORTS_DIR / "fee_test_results.md").write_text(text)
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default=DATASET_PATH, help="dataset built by market_value.data")
    parser.add_argument("--final-test", action="store_true", help="score the frozen models on 2025/26")
    parser.add_argument("--rerun", action="store_true", help="with --final-test: score the test season again")
    args = parser.parse_args()
    dev, test = split_fee_test(load_transfers(args.data))
    if args.final_test:
        if RESULTS_PATH.exists() and not args.rerun:
            raise SystemExit(f"{RESULTS_PATH} exists: the test season has been scored; pass --rerun.")
        print(final_test(dev, test))
        return
    # Without --final-test the test season is never scored.
    results = cross_validate_fees(fee_models(), dev)
    REPORTS_DIR.mkdir(exist_ok=True)
    results.to_csv(REPORTS_DIR / "fee_cv_results.csv", index=False)
    text = cv_report(results)
    (REPORTS_DIR / "fee_cv_results.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
