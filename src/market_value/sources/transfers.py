"""Transfer history from eordo/transfermarkt-data, collected per club and season.

The snapshot's own ``transfers`` table only covers players who were still active in 2023 or later,
so it cannot be used for features (see the decision log). This source lists every transfer of the
clubs of eight leagues (top five, Netherlands, Turkey, Saudi Arabia) per season since 1992/93,
whatever became of the players later, and carries Transfermarkt player ids.

Only season and window are known, not the day. A transfer is treated as known from the end of its
window (15 September for summer, 15 February for winter), which is never earlier than the move.

Run ``python -m market_value.sources.transfers`` to write ``data/external/transfers/``.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from io import StringIO

import pandas as pd

from market_value.config import EXTERNAL_DIR
from market_value.sources.http import Client

OUT_DIR = EXTERNAL_DIR / "transfers"
TRANSFERS_PATH = OUT_DIR / "transfers.parquet"
REPO = "https://raw.githubusercontent.com/eordo/transfermarkt-data/master"
LEAGUES = [
    "premier_league",
    "laliga",
    "bundesliga",
    "serie_a",
    "ligue_1",
    "eredivisie",
    "super_lig",
    "saudi_pro_league",
]
FIRST_SEASON = 1992
# Columns kept; the market value column is a past valuation and is dropped on download.
COLUMNS = ["season", "league", "club", "window", "movement", "player_id", "dealing_club", "fee", "is_loan"]


def known_from(season: int, window: str) -> date:
    """Date from which a transfer is treated as public: the end of its transfer window."""
    return date(season, 9, 15) if window == "summer" else date(season + 1, 2, 15)


def download(last_season: int | None = None) -> pd.DataFrame:
    """Download all league-season files, deduplicate and write ``TRANSFERS_PATH``."""
    last_season = last_season or date.today().year - (date.today().month < 7)
    client = Client(min_interval=0.1)
    jobs = [(lg, s) for lg in LEAGUES for s in range(FIRST_SEASON, last_season + 1)]

    def fetch(job: tuple[str, int]) -> pd.DataFrame | None:
        league, season = job
        response = client.get(f"{REPO}/{league}/{season}.csv")
        if response.status_code == 404:
            return None
        return pd.read_csv(StringIO(response.text), usecols=lambda c: c in COLUMNS)

    with ThreadPoolExecutor(max_workers=4) as pool:
        frames = [f for f in pool.map(fetch, jobs) if f is not None]
    raw = pd.concat(frames, ignore_index=True)

    raw["fee"] = pd.to_numeric(raw["fee"], errors="coerce")
    raw["is_loan"] = raw["is_loan"].astype(bool)
    raw = raw.dropna(subset=["player_id"]).astype({"player_id": int, "season": int})
    # A move between two covered clubs appears twice (once per club): keep one row per move.
    raw["clubs"] = raw.apply(lambda r: " | ".join(sorted([str(r["club"]), str(r["dealing_club"])])), axis=1)
    moves = raw.drop_duplicates(["player_id", "season", "window", "clubs", "is_loan"]).drop(columns="clubs")
    moves["known_from"] = pd.to_datetime(
        [known_from(s, w) for s, w in zip(moves["season"], moves["window"], strict=True)]
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    moves.to_parquet(TRANSFERS_PATH, index=False)
    n_players = moves["player_id"].nunique()
    print(f"{len(frames)} files, {len(moves):,} moves of {n_players:,} players -> {TRANSFERS_PATH}")
    return moves


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--last-season", type=int, default=None, help="last season to fetch")
    args = parser.parse_args()
    download(args.last_season)


if __name__ == "__main__":
    main()
