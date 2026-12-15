"""Download every external source: ``python -m market_value.sources``.

Each step can also run on its own, e.g. ``python -m market_value.sources.awards``. Steps whose output
already exists are skipped unless ``--refresh`` is given.
"""

import argparse

from market_value.sources import awards, money_league, pageviews, transfers

STEPS = [
    ("transfers", transfers.TRANSFERS_PATH, transfers.download),
    ("money league", money_league.MONEY_LEAGUE_PATH, money_league.download),
    ("awards", awards.AWARDS_PATH, awards.download),
    ("page views", pageviews.VIEWS_PATH, pageviews.download),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--refresh", action="store_true", help="download again even if files exist")
    args = parser.parse_args()
    for name, path, download in STEPS:
        if path.exists() and not args.refresh:
            print(f"{name}: {path} exists, skipped")
            continue
        print(f"{name}: downloading")
        download()


if __name__ == "__main__":
    main()
