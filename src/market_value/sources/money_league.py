"""Deloitte Football Money League: club revenues per season, from its Wikipedia list.

The Money League for season X/X+1 is published in January of X+2. Each edition is treated as known
from 1 February of that year. Clubs are matched through their Wikipedia article and the
Transfermarkt club id in Wikidata (P7223).

Run ``python -m market_value.sources.money_league`` to write ``data/external/money_league/``.
"""

import argparse
import re
from datetime import date
from urllib.parse import unquote

import pandas as pd
from lxml import html as lxml_html

from market_value.config import EXTERNAL_DIR
from market_value.sources.awards import fetch_html, rank_value, sections, table_grid
from market_value.sources.http import Client
from market_value.sources.wikidata import ids_for_articles

OUT_DIR = EXTERNAL_DIR / "money_league"
MONEY_LEAGUE_PATH = OUT_DIR / "money_league.csv"
PAGE = "Deloitte Football Money League"
# Ranks are counted up to 30 in every edition; older editions listed only 20 clubs.
PLACES = 30
COUNTRY_LEAGUE = {"England": "GB1", "Spain": "ES1", "Italy": "IT1", "Germany": "L1", "France": "FR1"}
SEASON_HEADING = re.compile(r"^(\d{4})[–-]\d{2}$")


def club_title(cell) -> str | None:
    titles = [
        a.get("href", "")[6:]
        for a in cell.xpath(".//a")
        if a.get("href", "").startswith("/wiki/") and ":" not in a.get("href", "")[6:]
    ]
    return unquote(titles[-1]).replace("_", " ") if titles else None


def parse(text: str) -> pd.DataFrame:
    """Club tables of every edition: season, rank, club article, revenue in € million, country."""
    rows = []
    for heading, table in sections(lxml_html.fromstring(text)):
        match = SEASON_HEADING.match(heading)
        if not match:
            continue
        grid = table_grid(table)
        header = [c.text_content().strip().lower() for c in grid[0]]
        if "club" not in header:
            continue
        club_col = header.index("club")
        revenue_col = next(i for i, h in enumerate(header) if h.startswith(("revenue", "income")))
        country_col = header.index("country")
        season = int(match.group(1))
        for row in grid[1:]:
            rank = rank_value(row[0].text_content())
            revenue = re.sub(r"[^\d.]", "", row[revenue_col].text_content().split("[")[0])
            if rank is None or not revenue or len(row) <= country_col:
                continue
            rows.append(
                {
                    "season": season,
                    "known_from": date(season + 2, 2, 1),
                    "rank": rank,
                    "title": club_title(row[club_col]),
                    "revenue_m": float(revenue),
                    "country": row[country_col].text_content().strip(),
                }
            )
    return pd.DataFrame(rows)


def download() -> pd.DataFrame:
    client = Client(min_interval=1.0)
    table = parse(fetch_html(PAGE, client))
    ids = ids_for_articles("en", table["title"].dropna().unique(), "P7223", client)
    table = table.merge(ids[["title", "id"]].rename(columns={"id": "club_id"}), on="title", how="left")
    table["league"] = table["country"].map(COUNTRY_LEAGUE)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(MONEY_LEAGUE_PATH, index=False)
    print(
        f"{table.season.nunique()} editions, {len(table):,} club rows, "
        f"{table.club_id.notna().mean():.1%} matched -> {MONEY_LEAGUE_PATH}"
    )
    return table


def main() -> None:
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()
    download()


if __name__ == "__main__":
    main()
