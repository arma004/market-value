"""Synthetic dataset rows shared by the preprocessing and tuning tests."""

import numpy as np
import pandas as pd

from market_value.preprocessing import INDEX_COLUMN, INPUT_COLUMNS, TARGET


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
