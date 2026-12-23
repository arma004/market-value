"""Individual awards from Wikipedia, matched to Transfermarkt player ids through Wikidata.

Each award entry gets the date it became public. Where a page gives the ceremony date, that date
is used; where it does not, a conservative date that is certainly after the announcement is used
(see ``ANNOUNCEMENT_RULES``), so an award can only reach valuations after it was known.

Run ``python -m market_value.sources.awards`` to write ``data/external/awards/awards.csv``.
"""

import argparse
import re
from datetime import date
from urllib.parse import unquote

import pandas as pd
from lxml import html as lxml_html

from market_value.config import EXTERNAL_DIR
from market_value.sources.http import Client
from market_value.sources.wikidata import players_for_articles

OUT_DIR = EXTERNAL_DIR / "awards"
AWARDS_PATH = OUT_DIR / "awards.csv"
HTML_DIR = OUT_DIR / "html"
FIRST_EDITION_YEAR = 2007

# Award → (kind, number of ranked places). Ranked awards score ``places + 1 - rank``, list awards 1.
# League awards exist per league, from their first edition in that league.
AWARDS = {
    "ballon_dor": ("ranked", 30),
    "kopa_trophy": ("ranked", 10),
    "yashin_trophy": ("ranked", 10),
    "world_xi": ("list", None),
    "golden_boy": ("list", None),
    "player_of_the_month": ("league", None),
    "player_of_the_season": ("league", None),
}

# Sections of the yearly Ballon d'Or pages, matched on the heading above each table.
BALLON_DOR_SECTIONS = {
    "ballon_dor": re.compile(r"^(fifa ballon d'or|ballon d'or|men's ballon d'or|rankings)$"),
    "kopa_trophy": re.compile(r"kopa trophy|young talent of the year"),
    "yashin_trophy": re.compile(r"yashin trophy|goalkeeper of the year"),
}
WOMEN = re.compile(r"women|féminin")

ANNOUNCEMENT_RULES = {
    "player_of_the_month": "first day of the second month after the award month",
    "player_of_the_season": "1 July after the season",
    "golden_boy": "31 December of the award year",
    "world_xi": "ceremony date of the FIFA Ballon d'Or (2010-2015) or The Best (from 2016); "
    "31 December of the award year before 2010",
}

MONTHS = {
    m: i
    for i, m in enumerate(
        [
            "january",
            "february",
            "march",
            "april",
            "may",
            "june",
            "july",
            "august",
            "september",
            "october",
            "november",
            "december",
        ],
        start=1,
    )
}
DATE_TEXT = re.compile(r"(\d{1,2}) (" + "|".join(MONTHS) + r") (\d{4})", re.IGNORECASE)


def fetch_html(page: str, client: Client, lang: str = "en") -> str | None:
    """Rendered HTML of a Wikipedia page (cached in ``HTML_DIR``), or None if it does not exist."""
    HTML_DIR.mkdir(parents=True, exist_ok=True)
    cache = HTML_DIR / f"{lang}_{re.sub(r'[^A-Za-z0-9]+', '_', page)}.html"
    if cache.exists():
        return cache.read_text()
    params = {
        "action": "parse",
        "page": page,
        "prop": "text",
        "format": "json",
        "formatversion": 2,
        "redirects": 1,
    }
    data = client.get(f"https://{lang}.wikipedia.org/w/api.php", params=params).json()
    if "error" in data:
        return None
    text = data["parse"]["text"]
    cache.write_text(text)
    return text


def table_grid(table) -> list[list]:
    """Expand a table into rows of cells, repeating cells that span several rows or columns."""
    grid: list[list] = []
    pending: dict[int, tuple[object, int]] = {}
    for tr in table.xpath("./tr|./thead/tr|./tbody/tr"):
        row, col = [], 0
        cells = list(tr.xpath("./td|./th"))
        while cells or col in pending:
            if col in pending:
                cell, left = pending.pop(col)
                row.append(cell)
                if left > 1:
                    pending[col] = (cell, left - 1)
                col += 1
                continue
            cell = cells.pop(0)
            span = int(re.sub(r"\D", "", cell.get("colspan", "1")) or 1)
            down = int(re.sub(r"\D", "", cell.get("rowspan", "1")) or 1)
            for _ in range(span):
                row.append(cell)
                if down > 1:
                    pending[col] = (cell, down - 1)
                col += 1
        grid.append(row)
    return grid


def article_titles(cell) -> list[str]:
    """Titles of all plain article links in a cell, in order."""
    return [
        unquote(a.get("href", "")[6:]).replace("_", " ")
        for a in cell.xpath(".//a")
        if a.get("href", "").startswith("/wiki/") and ":" not in a.get("href", "")[6:]
    ]


def player_title(cell) -> str | None:
    """Article title of the player in a cell: the last plain article link (flags come first)."""
    titles = [
        unquote(a.get("href", "")[6:]).replace("_", " ")
        for a in cell.xpath(".//a")
        if a.get("href", "").startswith("/wiki/") and ":" not in a.get("href", "")[6:]
    ]
    return titles[-1] if titles else None


def sections(doc) -> list[tuple[str, object]]:
    """Pairs of (heading above the table, table) for every wikitable on a page."""
    heading, out = "", []
    for el in doc.iter():
        if el.tag in ("h2", "h3", "h4"):
            heading = el.text_content().strip().lower()
        if el.tag == "table" and "wikitable" in (el.get("class") or ""):
            out.append((heading, el))
    return out


def header_index(grid: list[list], *names: str) -> int | None:
    header = [c.text_content().strip().lower() for c in grid[0]]
    for i, h in enumerate(header):
        if any(h.startswith(n) for n in names):
            return i
    return None


def infobox_date(doc) -> date | None:
    for tr in doc.xpath("//table[contains(@class,'infobox')]//tr"):
        th, td = tr.xpath("./th"), tr.xpath("./td")
        if th and td and th[0].text_content().strip().lower() in ("date", "dates"):
            m = DATE_TEXT.search(td[0].text_content().replace("\xa0", " "))
            if m:
                return date(int(m.group(3)), MONTHS[m.group(2).lower()], int(m.group(1)))
    return None


def rank_value(text: str) -> int | None:
    digits = re.match(r"\D*(\d+)", text)
    return int(digits.group(1)) if digits else None


def ballon_dor_editions(client: Client, last_year: int) -> list[dict]:
    """Ballon d'Or, Kopa Trophy, Yashin Trophy and (2010-2015) World XI from the yearly pages."""
    rows = []
    for year in range(FIRST_EDITION_YEAR, last_year + 1):
        page = f"{year} FIFA Ballon d'Or" if 2010 <= year <= 2015 else f"{year} Ballon d'Or"
        text = fetch_html(page, client)
        if text is None:
            continue
        doc = lxml_html.fromstring(text)
        announced = infobox_date(doc)
        if announced is None:  # e.g. 2020, when the award was cancelled
            print(f"skipped '{page}': no ceremony date")
            continue
        for heading, table in sections(doc):
            award = next((a for a, p in BALLON_DOR_SECTIONS.items() if p.search(heading)), None)
            if award is None or WOMEN.search(heading):
                continue
            grid = table_grid(table)
            player_col, rank_col = header_index(grid, "player"), header_index(grid, "rank")
            if player_col is None or (AWARDS[award][0] == "ranked" and rank_col is None):
                continue
            for row in grid[1:]:
                if len(row) <= player_col:
                    continue
                title = player_title(row[player_col])
                rank = rank_value(row[rank_col].text_content()) if rank_col is not None else None
                if title:
                    rows.append(
                        {
                            "award": award,
                            "edition": str(year),
                            "date": announced,
                            "title": title,
                            "rank": rank,
                        }
                    )
    return rows


def golden_boy(client: Client) -> list[dict]:
    doc = lxml_html.fromstring(fetch_html("Golden Boy (award)", client))
    rows = []
    for _, table in sections(doc):
        grid = table_grid(table)
        year_col, winner_col = header_index(grid, "year"), header_index(grid, "winner")
        if year_col is None or winner_col is None:
            continue
        for row in grid[1:]:
            year = rank_value(row[year_col].text_content())
            title = player_title(row[winner_col])
            if year and title:
                rows.append(
                    {
                        "award": "golden_boy",
                        "edition": str(year),
                        "date": date(year, 12, 31),
                        "title": title,
                        "rank": None,
                    }
                )
        break
    return rows


def world_xi(client: Client) -> list[dict]:
    """FIFA FIFPRO World 11 per year (men's table). Club links in the cells drop out later, as clubs
    have no Transfermarkt player id."""
    doc = lxml_html.fromstring(fetch_html("FIFA FIFPRO World 11", client))
    grid = table_grid(next(t for h, t in sections(doc) if h == "winners"))
    rows = []
    for row in grid[1:]:
        year = rank_value(row[0].text_content())
        if year is None:
            continue
        if year < 2010:
            announced = date(year, 12, 31)
        else:
            page = f"{year} FIFA Ballon d'Or" if year <= 2015 else f"The Best FIFA Football Awards {year}"
            text = fetch_html(page, client)
            announced = infobox_date(lxml_html.fromstring(text)) if text else None
            if announced is None:
                continue
        titles = sorted({t for cell in row[1:] for t in article_titles(cell)})
        rows += [
            {"award": "world_xi", "edition": str(year), "date": announced, "title": t, "rank": None}
            for t in titles
        ]
    return rows


def season_start(text: str) -> int | None:
    m = re.search(r"(\d{4})\s*[–-]", text)
    return int(m.group(1)) if m else None


def monthly_award(page: str, league: str, client: Client) -> list[dict]:
    """Player of the month lists: one row per month with Month, Year or Season and Player columns."""
    text = fetch_html(page, client)
    if text is None:
        return []
    rows = []
    for _, table in sections(lxml_html.fromstring(text)):
        grid = table_grid(table)
        month_col, player_col = header_index(grid, "month"), header_index(grid, "player")
        year_col, season_col = header_index(grid, "year"), header_index(grid, "season")
        if month_col is None or player_col is None or (year_col is None and season_col is None):
            continue
        for row in grid[1:]:
            if len(row) <= max(c for c in (month_col, player_col, year_col, season_col) if c is not None):
                continue
            month_name = row[month_col].text_content().strip().lower().split()[0:1]
            month = MONTHS.get(month_name[0]) if month_name else None
            if year_col is not None:
                # Year cells may start with a hidden sort key such as "2026.92026".
                found = re.search(r"(\d{4})\D*$", row[year_col].text_content().strip())
                year = int(found.group(1)) if found else None
            else:
                start = season_start(row[season_col].text_content())
                year = None if start is None or month is None else start + (month < 7)
            title = player_title(row[player_col])
            if month and year and title:
                announced = date(year + (month + 2 > 12), (month + 1) % 12 + 1, 1)
                rows.append(
                    {
                        "award": "player_of_the_month",
                        "edition": f"{league} {year}-{month:02d}",
                        "date": announced,
                        "title": title,
                        "rank": None,
                        "league": league,
                    }
                )
    return rows


def seasonal_award(page: str, award: str, client: Client, league: str | None = None) -> list[dict]:
    """Lists with a Season column and one or more player columns (team or player of the season)."""
    text = fetch_html(page, client)
    if text is None:
        return []
    rows = []
    for _, table in sections(lxml_html.fromstring(text)):
        grid = table_grid(table)
        season_col = header_index(grid, "season", "year")
        if season_col is None:
            continue
        player_cols = [
            i
            for i, c in enumerate(grid[0])
            if re.match(
                r"(player|winner|goalkeeper|defender|midfielder|forward)", c.text_content().strip().lower()
            )
        ]
        for row in grid[1:]:
            if len(row) <= season_col:
                continue
            start = season_start(row[season_col].text_content())
            if start is None:
                continue
            titles = {player_title(row[i]) for i in player_cols if i < len(row)}
            for title in titles - {None}:
                rows.append(
                    {
                        "award": award,
                        "edition": f"{start}",
                        "date": date(start + 1, 7, 1),
                        "title": title,
                        "rank": None,
                        "league": league,
                    }
                )
    return rows


def download(last_year: int | None = None) -> pd.DataFrame:
    """Collect all award lists, resolve players and write ``AWARDS_PATH``."""
    last_year = last_year or date.today().year
    client = Client(min_interval=1.0)
    rows = ballon_dor_editions(client, last_year) + golden_boy(client) + world_xi(client)
    for page, league in MONTHLY_PAGES.items():
        rows += monthly_award(page, league, client)
    for page, (award, league) in SEASONAL_PAGES.items():
        rows += seasonal_award(page, award, client, league)

    awards = pd.DataFrame(rows)
    resolved = players_for_articles("en", awards["title"].unique(), client)
    awards = awards.merge(resolved[["title", "player_id"]], on="title", how="left")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    awards.to_csv(AWARDS_PATH, index=False)
    matched = awards["player_id"].notna().mean()
    print(f"{len(awards):,} award entries, {matched:.1%} matched to a Transfermarkt id -> {AWARDS_PATH}")
    return awards


# English Wikipedia has no list for the Bundesliga player of the month, no season award list outside
# the Premier League and no Champions League team of the season.
MONTHLY_PAGES = {
    "Premier League Player of the Month": "GB1",
    "La Liga Player of the Month": "ES1",
    "Serie A Player of the Month": "IT1",
    "UNFP Player of the Month": "FR1",
}
SEASONAL_PAGES = {"Premier League Player of the Season": ("player_of_the_season", "GB1")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--last-year", type=int, default=None, help="last Ballon d'Or edition to fetch")
    args = parser.parse_args()
    download(args.last_year)


if __name__ == "__main__":
    main()
