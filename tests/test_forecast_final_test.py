import json
import sys

import numpy as np
import pandas as pd
import pytest
from synthetic_rows import synthetic

from market_value import forecast_final_test
from market_value.forecast import FORECAST_TARGET, GAP
from market_value.forecast_final_test import CHOSEN, frozen_forecasts, report, score_test_pairs


@pytest.fixture
def params(tmp_path):
    small = {"max_iter": 5}
    path = tmp_path / "forecast_params.json"
    path.write_text(json.dumps({"classifier": small, "down": small, "up": small, "regressor": small}))
    return path


def pairs(n, seed, seasons, start):
    df = synthetic(n, seed=seed)
    df["last_change"], df["days_since_update"], df[GAP] = 0.0, 150.0, 0.0
    df[FORECAST_TARGET] = np.random.default_rng(seed).choice([-0.2, 0.0, 0.1], n)
    df["target_season"] = np.repeat(seasons, n // len(seasons))
    df["next_date"] = pd.date_range(start, periods=n, freq="3D")
    return df


def split_pairs():
    """Development pairs with targets in 2017/18 to 2024/25, test pairs with targets in 2025/26."""
    return pairs(400, 1, np.arange(2017, 2025), "2017-07-01"), pairs(120, 2, [2025], "2025-07-01")


def test_every_model_is_scored_on_the_test_pairs(params):
    dev, test = split_pairs()
    results = score_test_pairs(frozen_forecasts(params), dev, test)
    scores = results["scores"]
    assert list(scores.index) == ["unchanged", "lookup age x value", "gradient boosting (tuned)", CHOSEN]
    assert (scores["rows"] == len(test)).all()
    unchanged = np.abs(test[FORECAST_TARGET]).mean()
    assert np.isclose(scores.loc["unchanged", "mae"], unchanged)
    assert set(results["parts"].index) == {"overall shares", "lookup age x value", "two-part boosting"}
    assert results["calibration"]["pairs"].sum() == len(test)


def test_the_pandemic_season_stays_out_of_training(params):
    dev, test = split_pairs()
    dev.loc[dev["target_season"] == 2019, FORECAST_TARGET] = -5.0  # would dominate the shares
    shares = score_test_pairs(frozen_forecasts(params), dev, test)["parts"]
    clean = dev[dev["target_season"] != 2019]
    expected = score_test_pairs(frozen_forecasts(params), clean, test)["parts"]
    assert np.isclose(shares.loc["overall shares", "log_loss"], expected.loc["overall shares", "log_loss"])


def test_bias_is_reported_per_quarter_of_the_next_valuation(params):
    dev, test = split_pairs()
    results = score_test_pairs(frozen_forecasts(params), dev, test)
    assert list(results["bias"].columns) == ["2025Q3", "2025Q4", "2026Q1", "2026Q2"]
    text = report(results, test)
    assert "Bias per quarter" in text and "Calibration" in text and "2025Q3" in text


def test_a_second_run_is_refused(tmp_path, monkeypatch):
    done = tmp_path / "forecast_test_results.csv"
    done.write_text("model\n")
    monkeypatch.setattr(forecast_final_test, "RESULTS_PATH", done)
    monkeypatch.setattr(sys, "argv", ["forecast_final_test"])
    with pytest.raises(SystemExit, match="--rerun"):
        forecast_final_test.main()
