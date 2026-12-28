"""Score the frozen forecast once on the test pairs: ``python -m market_value.forecast_final_test``.

The test pairs are those whose next valuation falls in season 2025/26. The models chosen in the
target folds (decision log, 2026-12-27) are fitted on every development pair, without the pandemic
season 2019/20, and scored on the test pairs with the validation metrics of
``market_value.forecast``. A second run is refused unless ``--rerun`` is passed, so that a repeat
is a deliberate act.

Writes ``reports/forecast_test_results.csv`` and ``reports/forecast_test_results.md``: the
forecast errors per model next to the validation means, the bias per quarter of the next
valuation, both parts of the two-part model against their baselines and the calibration of the
downgrade chance.
"""

import argparse

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyRegressor

from market_value.config import DATASET_PATH
from market_value.evaluate import REPORTS_DIR, markdown
from market_value.forecast import (
    FORECAST_PARAMS_PATH,
    FORECAST_TARGET,
    ChangeLookupRegressor,
    calibration_table,
    direction,
    forecast_columns,
    forecast_score,
    load_pairs,
    part_scores,
    split_forecast_test,
    training_rows,
    tuned_forecasts,
)
from market_value.preprocessing import TARGET

RESULTS_PATH = REPORTS_DIR / "forecast_test_results.csv"
CHOSEN = "two-part boosting (tuned)"


def frozen_forecasts(path=FORECAST_PARAMS_PATH) -> dict:
    """Both baselines, the tuned single regressor and the chosen two-part model."""
    return {
        "unchanged": DummyRegressor(strategy="constant", constant=0.0),
        "lookup age x value": ChangeLookupRegressor(),
        **tuned_forecasts(path),
    }


def score_test_pairs(models: dict, dev: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Fit every model on the usable development pairs and score it on the test pairs.

    Parameters
    ----------
    models : dict
        Unfitted estimators by name; ``CHOSEN`` must be a ``TwoPartForecaster``.
    dev, test : pandas.DataFrame
        Development and test pairs from ``split_forecast_test``.

    Returns
    -------
    dict
        ``scores``: forecast metrics per model; ``bias``: mean signed log10 error per model and
        calendar quarter of the next valuation; ``parts``: log loss and size errors of the
        two-part model and its baselines; ``calibration``: the downgrade chance against the
        actual downgrade share.
    """
    usable = training_rows(dev)
    X_train, y_train = dev.loc[usable, forecast_columns()], dev.loc[usable, FORECAST_TARGET].to_numpy()
    X_test, y_test = test[forecast_columns()], test[FORECAST_TARGET].to_numpy()
    quarter = pd.to_datetime(test["next_date"]).dt.to_period("Q").astype(str).to_numpy()
    rows, bias = [], {}
    for name, model in models.items():
        prediction = clone(model).fit(X_train, y_train).predict(X_test)
        rows.append({"model": name, **forecast_score(y_test, prediction, test[TARGET])})
        bias[name] = pd.Series(prediction - y_test).groupby(quarter).mean()
    parts, chances = part_scores(models[CHOSEN], X_train, y_train, X_test, y_test)
    return {
        "scores": pd.DataFrame(rows).set_index("model"),
        "bias": pd.DataFrame(bias).T.rename_axis("model"),
        "parts": pd.DataFrame(parts).set_index("model"),
        "calibration": calibration_table(chances),
    }


def validation_means() -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    """Fold means from ``python -m market_value.forecast``, if its reports exist."""
    paths = REPORTS_DIR / "forecast_cv_results.csv", REPORTS_DIR / "forecast_two_part.csv"
    return tuple(
        pd.read_csv(path).drop(columns="season").groupby("model").mean() if path.exists() else None
        for path in paths
    )


def report(results: dict, test: pd.DataFrame, validation=(None, None)) -> str:
    """The Markdown report: test metrics, the validation means for comparison, both parts."""
    scores, parts = results["scores"], results["parts"]
    start, end = pd.to_datetime(test["next_date"]).agg(["min", "max"])
    text = (
        "# Next-update forecast: test results\n\n"
        f"Models fitted on every development pair (2019/20 left out) and scored once on {len(test):,} "
        f"pairs whose next valuation falls between {start:%Y-%m-%d} and {end:%Y-%m-%d}. `mae` and `bias` "
        "of the log10 change, `mdape` of the next value.\n\n" + markdown(scores.drop(columns="rows"))
    )
    cv, cv_parts = validation
    if cv is not None:
        compare = pd.DataFrame(
            {
                "validation mae": cv["mae"],
                "test mae": scores["mae"],
                "validation mdape": cv["mdape"],
                "test mdape": scores["mdape"],
                "validation direction": cv["direction_accuracy"],
                "test direction": scores["direction_accuracy"],
            }
        ).loc[scores.index]
        text += "\n\n## Test against validation\n\nValidation: mean over the four target folds.\n\n"
        text += markdown(compare)
    text += "\n\n## Bias per quarter of the next valuation\n\n" + markdown(results["bias"])
    text += (
        "\n\n## Direction and size\n\n`log_loss` of the chance of a downgrade, no change or an upgrade; "
        "`mae_size_*`: log10 error of the predicted size within the actual downgrades and upgrades.\n\n"
    )
    if cv_parts is not None:
        parts = parts.join(cv_parts.add_prefix("validation "))
    text += markdown(parts)
    calibration = results["calibration"].rename_axis("predicted chance")
    calibration.index = calibration.index.astype(str)
    text += "\n\n## Calibration of the downgrade chance\n\n" + markdown(calibration)
    return text + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default=DATASET_PATH, help="dataset built by market_value.data")
    parser.add_argument("--rerun", action="store_true", help="score the test pairs again")
    args = parser.parse_args()
    if RESULTS_PATH.exists() and not args.rerun:
        raise SystemExit(f"{RESULTS_PATH} exists: the test pairs have been scored. Pass --rerun to repeat.")
    dev, test = split_forecast_test(load_pairs(args.data))
    results = score_test_pairs(frozen_forecasts(), dev, test)
    REPORTS_DIR.mkdir(exist_ok=True)
    results["scores"].to_csv(RESULTS_PATH)
    text = report(results, test, validation_means())
    (REPORTS_DIR / "forecast_test_results.md").write_text(text)
    print(text)
    print(f"test pairs: {len(test):,}; downgrade share {np.mean(direction(test[FORECAST_TARGET]) == -1):.1%}")


if __name__ == "__main__":
    main()
