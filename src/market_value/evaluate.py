"""Score models in the season folds: ``python -m market_value.evaluate``.

Metrics, all on the validation season of each fold:

- ``mae``: mean absolute error of ``log10(value)``; 0.1 means the prediction is off by a factor of
  about 1.26 on average.
- ``mdape``: median absolute percentage error of the value in euros, overall and per value band.
- both again for players with rows in the training part (``known``) and without (``new``).

Writes ``reports/cv_results.csv`` (one row per model and fold) and ``reports/cv_results.md``.
"""

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyRegressor

from market_value.baseline import GroupMedianRegressor
from market_value.config import DATASET_PATH, PROJECT_ROOT
from market_value.preprocessing import FEATURE_GROUPS, TARGET, build_model, model_columns
from market_value.split import season_folds, split_test

REPORTS_DIR = PROJECT_ROOT / "reports"
PARAMS_PATH = REPORTS_DIR / "tuned_params.json"
# Value bands in euros for the percentage error, lower bounds inclusive.
VALUE_BANDS = {"<1m": (0, 1e6), "1-5m": (1e6, 5e6), "5-20m": (5e6, 20e6), "20m+": (20e6, np.inf)}


def tuned_model(kind: str, path=PARAMS_PATH):
    """The model of ``kind`` with the parameters and feature groups chosen by ``market_value.tuning``."""
    chosen = json.loads(path.read_text())[kind]
    drop = [c for group in chosen["drop_groups"] for c in FEATURE_GROUPS[group]]
    return build_model(kind, drop=drop, **chosen["params"])


def candidates(path=PARAMS_PATH) -> dict:
    """Baselines and models with default settings, plus the tuned models once they exist."""
    models = {
        "overall median": DummyRegressor(strategy="median"),
        "lookup baseline": GroupMedianRegressor(),
        "ridge": build_model("ridge"),
        "gradient boosting": build_model("boosting"),
    }
    if path.exists():
        models["ridge (tuned)"] = tuned_model("ridge", path)
        models["gradient boosting (tuned)"] = tuned_model("boosting", path)
    return models


def mdape(y_true_log: np.ndarray, y_pred_log: np.ndarray) -> float:
    """Median absolute percentage error of the values behind two log10 arrays."""
    true = 10.0 ** np.asarray(y_true_log, dtype="float64")
    pred = 10.0 ** np.asarray(y_pred_log, dtype="float64")
    return float(np.median(np.abs(pred - true) / true))


def score(y_true_log, y_pred_log, known) -> dict:
    """All metrics for one validation season."""
    y_true_log, y_pred_log = np.asarray(y_true_log, dtype="float64"), np.asarray(y_pred_log, dtype="float64")
    known = np.asarray(known, dtype=bool)
    value = 10.0**y_true_log
    out = {"rows": len(y_true_log), "mae": float(np.mean(np.abs(y_pred_log - y_true_log)))}
    out["bias"] = float(np.mean(y_pred_log - y_true_log))
    out["mdape"] = mdape(y_true_log, y_pred_log)
    error = np.abs(y_pred_log - y_true_log)
    for name, mask in (("known", known), ("new", ~known)):
        out[f"mae_{name}"] = float(error[mask].mean()) if mask.any() else np.nan
    for band, (lo, hi) in VALUE_BANDS.items():
        mask = (value >= lo) & (value < hi)
        out[f"mdape_{band}"] = mdape(y_true_log[mask], y_pred_log[mask]) if mask.any() else np.nan
    return out


def markdown(table: pd.DataFrame) -> str:
    """A small Markdown table with the index as the first column (no extra dependency)."""
    header = [table.index.name or "", *map(str, table.columns)]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for index, *row in table.itertuples(name=None):  # keeps integer columns integer
        cells = [f"{v:.3f}" if isinstance(v, float) else str(v) for v in row]
        lines.append("| " + " | ".join([str(index), *cells]) + " |")
    return "\n".join(lines)


def cross_validate_models(models: dict, dev: pd.DataFrame) -> pd.DataFrame:
    """Fit every model on the training part of each season fold and score its validation season."""
    X, y = dev[model_columns()], dev[TARGET]
    rows = []
    for train, valid in season_folds(dev):
        season = int(dev["season"].iloc[valid[0]])
        known = dev["player_id"].iloc[valid].isin(dev["player_id"].iloc[train]).to_numpy()
        for name, model in models.items():
            fitted = clone(model).fit(X.iloc[train], y.iloc[train])
            prediction = fitted.predict(X.iloc[valid])
            rows.append({"model": name, "season": season, **score(y.iloc[valid], prediction, known)})
    return pd.DataFrame(rows)


def summary(results: pd.DataFrame) -> pd.DataFrame:
    """Mean of each metric over the folds, one row per model, in the order the models were given."""
    order = list(dict.fromkeys(results["model"]))
    metrics = [c for c in results.columns if c not in ("model", "season", "rows")]
    return results.groupby("model")[metrics].mean().loc[order]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default=DATASET_PATH, help="dataset built by market_value.data")
    args = parser.parse_args()
    dev, _ = split_test(pd.read_parquet(args.data))  # the test season is never scored here
    results = cross_validate_models(candidates(), dev)
    REPORTS_DIR.mkdir(exist_ok=True)
    results.to_csv(REPORTS_DIR / "cv_results.csv", index=False)
    table = summary(results)
    per_fold = results.pivot_table(index="model", columns="season", values="mae", sort=False)
    per_fold.columns = [f"mae {s}/{(s + 1) % 100:02d}" for s in per_fold.columns]
    text = (
        "# Season-fold results\n\n"
        "Mean over the validation seasons "
        f"{results.season.min()}/{(results.season.min() + 1) % 100:02d} to "
        f"{results.season.max()}/{(results.season.max() + 1) % 100:02d}. "
        "`mae` and `bias` on the log10 scale, `mdape` as a share of the value.\n\n"
        + markdown(table)
        + "\n\n## MAE per validation season\n\n"
        + markdown(per_fold)
        + "\n"
    )
    (REPORTS_DIR / "cv_results.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
