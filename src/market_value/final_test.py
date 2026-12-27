"""Score the frozen models once on the test season: ``python -m market_value.final_test``.

The models chosen in the season folds (decision log, 2026-12-26) are fitted on every development
season and scored on the held-out season with the validation metrics of ``market_value.evaluate``.
Nothing here feeds back into model choices: the test season is used once, after the models are
frozen. A second run is refused unless ``--rerun`` is passed, so that a repeat is a deliberate act.

Writes:

- ``reports/test_results.csv`` and ``reports/test_results.md``: test metrics per model, next to the
  validation means, plus the bias per quarter of the test season
- ``models/gradient_boosting.joblib``: the fitted gradient boosting pipeline (not in git)
"""

import argparse

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyRegressor

from market_value.baseline import GroupMedianRegressor
from market_value.config import DATASET_PATH, PROJECT_ROOT
from market_value.evaluate import PARAMS_PATH, REPORTS_DIR, markdown, score, tuned_model
from market_value.preprocessing import TARGET, model_columns
from market_value.split import split_test

MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_PATH = REPORTS_DIR / "test_results.csv"
CHOSEN = "gradient boosting (tuned)"


def frozen_models(path=PARAMS_PATH) -> dict:
    """The chosen model and its references, with the settings fixed in the season folds."""
    return {
        "overall median": DummyRegressor(strategy="median"),
        "lookup baseline": GroupMedianRegressor(),
        "ridge (tuned)": tuned_model("ridge", path),
        CHOSEN: tuned_model("boosting", path),
    }


def score_test_season(
    models: dict, dev: pd.DataFrame, test: pd.DataFrame
) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    """Fit every model on the development set and score it on the test set.

    Parameters
    ----------
    models : dict
        Unfitted estimators by name.
    dev, test : pandas.DataFrame
        Development and test rows from ``split_test``.

    Returns
    -------
    tuple
        ``(scores, fitted, bias)``: one row of metrics per model, the fitted models by name, and
        the mean signed log10 error per model and calendar quarter of the test period.
    """
    X_test, y_test = test[model_columns()], test[TARGET]
    known = test["player_id"].isin(dev["player_id"]).to_numpy()
    quarter = pd.to_datetime(test["date"]).dt.to_period("Q").astype(str)
    rows, fitted, bias = [], {}, {}
    for name, model in models.items():
        fitted[name] = clone(model).fit(dev[model_columns()], dev[TARGET])
        prediction = fitted[name].predict(X_test)
        rows.append({"model": name, **score(y_test, prediction, known)})
        bias[name] = pd.Series(prediction - y_test.to_numpy()).groupby(quarter.to_numpy()).mean()
    return pd.DataFrame(rows).set_index("model"), fitted, pd.DataFrame(bias).T


def report(
    scores: pd.DataFrame, bias: pd.DataFrame, validation: pd.DataFrame | None, test: pd.DataFrame
) -> str:
    """The Markdown report: test metrics, the validation means for comparison, bias per quarter."""
    start, end = pd.to_datetime(test["date"]).agg(["min", "max"])
    text = (
        "# Test season results\n\n"
        f"Models fitted on every development season and scored once on {len(test):,} valuations "
        f"from {start:%Y-%m-%d} to {end:%Y-%m-%d}. `mae` and `bias` on the log10 scale, `mdape` as a "
        "share of the value; `known` players have rows in the development set.\n\n"
        + markdown(scores.drop(columns="rows"))
    )
    if validation is not None:
        compare = pd.DataFrame(
            {
                "validation mae": validation["mae"],
                "test mae": scores["mae"],
                "validation mdape": validation["mdape"],
                "test mdape": scores["mdape"],
            }
        ).loc[scores.index]
        text += "\n\n## Test against validation\n\nValidation: mean over the four season folds.\n\n"
        text += markdown(compare)
    bias.columns = [str(c) for c in bias.columns]
    text += "\n\n## Bias per quarter of the test season\n\n" + markdown(bias.rename_axis("model")) + "\n"
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default=DATASET_PATH, help="dataset built by market_value.data")
    parser.add_argument("--rerun", action="store_true", help="score the test season again")
    args = parser.parse_args()
    if RESULTS_PATH.exists() and not args.rerun:
        raise SystemExit(f"{RESULTS_PATH} exists: the test season has been scored. Pass --rerun to repeat.")
    dev, test = split_test(pd.read_parquet(args.data))
    scores, fitted, bias = score_test_season(frozen_models(), dev, test)
    cv_path = REPORTS_DIR / "cv_results.csv"
    validation = pd.read_csv(cv_path).groupby("model")[["mae", "mdape"]].mean() if cv_path.exists() else None
    if validation is not None:
        validation = validation.reindex(scores.index)
    REPORTS_DIR.mkdir(exist_ok=True)
    scores.to_csv(RESULTS_PATH)
    text = report(scores, bias, validation, test)
    (REPORTS_DIR / "test_results.md").write_text(text)
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(fitted[CHOSEN], MODELS_DIR / "gradient_boosting.joblib")
    print(text)


if __name__ == "__main__":
    main()
