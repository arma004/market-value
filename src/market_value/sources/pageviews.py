"""Monthly Wikipedia page views of every player who was in a top-5 league matchday squad.

Steps: Transfermarkt id → Wikidata item → English and German article (``wikidata.py``); all
redirects to each article, so views under former titles count; monthly user views from the Wikimedia
page view API (available from July 2015) for the article and its redirects.

Run ``python -m market_value.sources.pageviews`` to write ``data/external/wikipedia/``.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path
from urllib.parse import quote

import duckdb
import pandas as pd

from market_value.config import EXTERNAL_DIR, RAW_DB, TOP5_LEAGUES
from market_value.sources.http import CONTACT, Client
from market_value.sources.wikidata import LANGUAGES, articles_for_players

OUT_DIR = EXTERNAL_DIR / "wikipedia"
LINKS_PATH = OUT_DIR / "player_articles.csv"
VIEWS_PATH = OUT_DIR / "pageviews_monthly.parquet"
REDIRECTS_PATH = OUT_DIR / "article_titles.csv"
# Views are fetched in parts that are saved as they finish, so an interrupted download resumes.
PARTS_DIR = OUT_DIR / "parts"
PART_SIZE = 1000
FIRST_MONTH = date(2015, 7, 1)
REST = "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article"


def top5_players(db_path: Path = RAW_DB) -> list[int]:
    """Players with at least one top-5 league matchday squad in the snapshot."""
    leagues = ", ".join(f"'{code}'" for code in TOP5_LEAGUES)
    con = duckdb.connect()
    con.execute(f"ATTACH '{Path(db_path).as_posix()}' AS tm (READ_ONLY)")
    ids = con.execute(
        f"""SELECT DISTINCT l.player_id FROM tm.game_lineups l
            JOIN tm.games g ON g.game_id = l.game_id WHERE g.competition_id IN ({leagues})"""
    ).fetchall()
    con.close()
    return [int(i) for (i,) in ids]


def redirects(lang: str, titles: list[str], client: Client) -> dict[str, list[str]]:
    """Map each article title to the titles of all main-namespace redirects pointing to it."""
    api = f"https://{lang}.wikipedia.org/w/api.php"
    found: dict[str, list[str]] = {t: [] for t in titles}
    for start in range(0, len(titles), 50):
        params = {
            "action": "query",
            "format": "json",
            "formatversion": 2,
            "prop": "redirects",
            "rdnamespace": 0,
            "rdlimit": "max",
            "titles": "|".join(titles[start : start + 50]),
        }
        while True:
            data = client.get(api, params=params).json()
            if "query" not in data:
                raise RuntimeError(f"unexpected API answer: {str(data)[:200]}")
            normalized = {n["to"]: n["from"] for n in data["query"].get("normalized", [])}
            for page in data["query"]["pages"]:
                original = normalized.get(page["title"], page["title"])
                found.setdefault(original, []).extend(r["title"] for r in page.get("redirects", []))
            if "continue" not in data:
                break
            params.update(data["continue"])
        if start % 1000 == 0:
            print(f"redirects {lang}: {start:,}/{len(titles):,}", flush=True)
    return found


def monthly_views(lang: str, title: str, end: date, client: Client) -> list[tuple[str, int]]:
    """Monthly user views of one title; an empty list if the title had no views in the period."""
    article = quote(title.replace(" ", "_"), safe="")
    url = f"{REST}/{lang}.wikipedia/all-access/user/{article}/monthly/{FIRST_MONTH:%Y%m%d}00/{end:%Y%m%d}00"
    response = client.get(url)
    if response.status_code == 404:
        return []
    return [(item["timestamp"][:8], item["views"]) for item in response.json()["items"]]


def download(db_path: Path = RAW_DB, end: date | None = None, workers: int = 3) -> pd.DataFrame:
    """Fetch links and monthly views for all top-5 players and write them to ``OUT_DIR``."""
    # Last complete month, so no partial month is ever stored.
    end = end or (date.today().replace(day=1) - timedelta(days=1)).replace(day=1)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if LINKS_PATH.exists():
        links = pd.read_csv(LINKS_PATH)
    else:
        links = articles_for_players(top5_players(db_path))
        links.to_csv(LINKS_PATH, index=False)

    # Wikimedia allows 200 requests per minute to a client with a contact in its user agent
    # (10 without) and at most 3 parallel requests.
    if not CONTACT:
        raise SystemExit("Set MARKET_VALUE_CONTACT to an email or URL; Wikimedia throttles anonymous bots.")
    wiki_api = Client(min_interval=1.0)
    client = Client(min_interval=0.32)
    if REDIRECTS_PATH.exists():
        titles = pd.read_csv(REDIRECTS_PATH)
    else:
        parts = []
        for lang in LANGUAGES:
            articles = links.dropna(subset=[f"title_{lang}"])
            aliases = redirects(lang, articles[f"title_{lang}"].tolist(), wiki_api)
            for player_id, title in zip(articles.player_id, articles[f"title_{lang}"], strict=True):
                parts += [(player_id, lang, name) for name in [title, *aliases.get(title, [])]]
        titles = pd.DataFrame(parts, columns=["player_id", "lang", "title"])
        titles.to_csv(REDIRECTS_PATH, index=False)
    jobs = list(titles.itertuples(index=False, name=None))

    def fetch(job: tuple[int, str, str]) -> list[tuple[int, str, str, int]]:
        player_id, lang, name = job
        return [(player_id, lang, month, views) for month, views in monthly_views(lang, name, end, client)]

    PARTS_DIR.mkdir(exist_ok=True)
    columns = ["player_id", "lang", "month", "views"]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for first in range(0, len(jobs), PART_SIZE):
            part = PARTS_DIR / f"{end:%Y%m}_{first // PART_SIZE:04d}.parquet"
            if part.exists():
                continue
            batch = jobs[first : first + PART_SIZE]
            rows = [row for result in pool.map(fetch, batch) for row in result]
            pd.DataFrame(rows, columns=columns).to_parquet(part, index=False)
            print(
                f"page views: {first + len(batch):,}/{len(jobs):,} titles, {client.retried} retries",
                flush=True,
            )

    parts = sorted(PARTS_DIR.glob(f"{end:%Y%m}_*.parquet"))
    views = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    views["month"] = pd.to_datetime(views["month"], format="%Y%m%d")
    views = views.groupby(["player_id", "lang", "month"], as_index=False)["views"].sum()
    views.to_parquet(VIEWS_PATH, index=False)
    print(f"{len(links):,} players linked, {len(jobs):,} titles, {len(views):,} player-months -> {OUT_DIR}")
    return views


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--db", type=Path, default=RAW_DB, help="raw DuckDB snapshot")
    args = parser.parse_args()
    download(args.db)


if __name__ == "__main__":
    main()
