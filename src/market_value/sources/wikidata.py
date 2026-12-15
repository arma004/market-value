"""Link Transfermarkt player ids to Wikidata items and Wikipedia articles.

Wikidata stores the Transfermarkt player id as property P2446, so players are matched by id, never by
name. The reverse direction (Wikipedia article → Transfermarkt id) serves award lists.
"""

from collections.abc import Iterable

import pandas as pd

from market_value.sources.http import Client

SPARQL_URL = "https://query.wikidata.org/sparql"
LANGUAGES = ("en", "de")
BATCH = 400


def _chunks(items: list, size: int) -> Iterable[list]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def articles_for_players(player_ids: Iterable[int], client: Client | None = None) -> pd.DataFrame:
    """Return Wikidata item and English/German article title for each Transfermarkt player id.

    Returns
    -------
    pandas.DataFrame
        Columns ``player_id``, ``qid``, ``title_en``, ``title_de``; players without a Wikidata item
        are absent, titles are NaN where no article exists.
    """
    client = client or Client(min_interval=1.0)
    rows = []
    for batch in _chunks(sorted({int(p) for p in player_ids}), BATCH):
        values = " ".join(f'"{p}"' for p in batch)
        optional = " ".join(
            f"OPTIONAL {{ ?a_{lang} schema:about ?item; "
            f"schema:isPartOf <https://{lang}.wikipedia.org/>; schema:name ?title_{lang} }}"
            for lang in LANGUAGES
        )
        query = (
            f"SELECT ?tm ?item {' '.join(f'?title_{lang}' for lang in LANGUAGES)} WHERE {{ "
            f"VALUES ?tm {{ {values} }} ?item wdt:P2446 ?tm . {optional} }}"
        )
        response = client.get(
            SPARQL_URL, params={"query": query}, headers={"Accept": "application/sparql-results+json"}
        )
        for b in response.json()["results"]["bindings"]:
            row = {"player_id": int(b["tm"]["value"]), "qid": b["item"]["value"].rsplit("/", 1)[1]}
            for lang in LANGUAGES:
                row[f"title_{lang}"] = b.get(f"title_{lang}", {}).get("value")
            rows.append(row)

    out = pd.DataFrame(rows, columns=["player_id", "qid", *(f"title_{lang}" for lang in LANGUAGES)])
    # A player id can sit on duplicate items; keep the item with the most articles.
    out["n_articles"] = out[[f"title_{lang}" for lang in LANGUAGES]].notna().sum(axis=1)
    out = out.sort_values(["player_id", "n_articles", "qid"], ascending=[True, False, True])
    return out.drop_duplicates("player_id").drop(columns="n_articles").reset_index(drop=True)


def ids_for_articles(
    lang: str, titles: Iterable[str], prop: str = "P2446", client: Client | None = None
) -> pd.DataFrame:
    """Resolve Wikipedia article titles (redirects followed) to a Wikidata id property.

    ``P2446`` is the Transfermarkt player id, ``P7223`` the Transfermarkt club id.

    Returns
    -------
    pandas.DataFrame
        Columns ``title`` (as given), ``qid`` and ``id`` (NaN without a claim for ``prop``).
    """
    client = client or Client(min_interval=0.2)
    api = f"https://{lang}.wikipedia.org/w/api.php"
    title_to_qid: dict[str, str | None] = {}
    for batch in _chunks(sorted(set(titles)), 50):
        params = {
            "action": "query",
            "format": "json",
            "formatversion": 2,
            "redirects": 1,
            "prop": "pageprops",
            "ppprop": "wikibase_item",
            "titles": "|".join(batch),
        }
        data = client.get(api, params=params).json()["query"]
        alias = {n["from"]: n["to"] for n in data.get("normalized", [])}
        redirect = {r["from"]: r["to"] for r in data.get("redirects", [])}
        resolved = {p["title"]: p.get("pageprops", {}).get("wikibase_item") for p in data["pages"]}
        for title in batch:
            t = alias.get(title, title)
            t = redirect.get(t, t)
            title_to_qid[title] = resolved.get(t)

    qids = sorted({q for q in title_to_qid.values() if q})
    qid_to_id: dict[str, int] = {}
    for batch in _chunks(qids, BATCH):
        query = (
            "SELECT ?item ?id WHERE { VALUES ?item { "
            + " ".join(f"wd:{q}" for q in batch)
            + f" }} ?item wdt:{prop} ?id . }}"
        )
        response = client.get(
            SPARQL_URL, params={"query": query}, headers={"Accept": "application/sparql-results+json"}
        )
        for b in response.json()["results"]["bindings"]:
            qid = b["item"]["value"].rsplit("/", 1)[1]
            if b["id"]["value"].isdigit():
                qid_to_id.setdefault(qid, int(b["id"]["value"]))

    out = pd.DataFrame({"title": list(title_to_qid), "qid": list(title_to_qid.values())})
    out["id"] = out["qid"].map(qid_to_id).astype("Int64")
    return out


def players_for_articles(lang: str, titles: Iterable[str], client: Client | None = None) -> pd.DataFrame:
    """Resolve Wikipedia article titles to Transfermarkt player ids (column ``player_id``)."""
    return ids_for_articles(lang, titles, "P2446", client).rename(columns={"id": "player_id"})
