# Data

Raw files in `raw/` are never edited. They are not tracked in git; the steps below restore them.

## transfermarkt_datasets.duckdb

| | |
|---|---|
| Source | [dcaribou/transfermarkt-datasets](https://github.com/dcaribou/transfermarkt-datasets), built from Transfermarkt pages |
| File | `https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data/transfermarkt-datasets.duckdb` |
| Accessed | 2026-12-14 (server `Last-Modified`: 2026-09-05) |
| Dataset version | commit `e44f186d6f06dd8452aaf54c7921ba66c961f637` (table `version`) |
| SHA-256 | `ba1eff7337b8ca78cb533df0b6eba0d6fc58218e0767460f6770e0b37f5a2113` |
| Size | 211 MB |
| Licence | Repository licensed CC0-1.0. The underlying values originate from Transfermarkt, whose own terms may restrict reuse; this project uses the data for personal, non-commercial analysis only and does not redistribute it. |
| Update status | Upstream updates paused. Data is current to early July 2026 (valuations to 2026-06-12, top-5 league games to 2026-05-24). |

Download:

```sh
curl -L --fail -o data/raw/transfermarkt_datasets.duckdb \
  https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data/transfermarkt-datasets.duckdb
shasum -a 256 data/raw/transfermarkt_datasets.duckdb
```

### Tables used

| Table | Rows | Grain | Use |
|---|---|---|---|
| `player_valuations` | 656,301 | player × valuation date | Stage A target (`market_value_in_eur`) |
| `players` | 50,149 | player (state at scrape time) | Static profile: `date_of_birth`, `position`, `sub_position`, `foot`, `height_in_cm`, `country_of_citizenship` |
| `appearances` | 1,894,350 | player × game | Minutes, goals, assists, cards aggregated up to each cut-off date |
| `games`, `club_games` | 88,958 / 177,916 | game, club × game | Competition, season, club results and table position |
| `clubs`, `competitions` | 796 / 65 | club, competition | League membership |
| `transfers` | 175,165 | transfer | Stage B target (`transfer_fee`) and market value at transfer. Only recorded for players still active in 2023 or later |
| `game_events` | 1,274,469 | event in a game | Substitutions (on and off) |

Top-5 league ids: `GB1` Premier League, `ES1` LaLiga, `IT1` Serie A, `L1` Bundesliga, `FR1` Ligue 1. League games cover seasons 2012/13 to 2025/26.

### Columns that must not be used as features

- `players.market_value_in_eur`, `players.highest_market_value_in_eur`: derived from the target.
- `players.contract_expiration_date`, `international_caps`, `current_club_*`, `agent_name`: only the value at scrape time is stored, so historical rows would see future information.
- `player_valuations.player_club_domestic_competition_id`: joined from the club's current league, not the league at valuation time. League membership comes from matchday squads instead (see `docs/decisions.md`).
- `clubs.total_market_value`, `net_transfer_record`, `squad_size`: club state at scrape time; total value is built from the target.
- `transfers.market_value_in_eur`: allowed for Stage B only, as the value known at the time of the transfer.
- Any Stage A feature built from `transfers` (fees, number of moves, time since the last move): transfers exist only for players still active in 2023 or later, so their presence reveals how a career continues.

## External sources (`external/`)

Downloaded with `python -m market_value.sources`; nothing in `external/` is tracked or redistributed. Every external value carries the date from which it was public, and features only use values public before the valuation date.

| Folder | Source | Licence / terms | Matching | Public from |
|---|---|---|---|---|
| `transfers/` | [eordo/transfermarkt-data](https://github.com/eordo/transfermarkt-data): every transfer of the clubs of eight leagues (top five, Netherlands, Turkey, Saudi Arabia) per season since 1992/93, collected from Transfermarkt club pages | No licence stated; values originate from Transfermarkt. Personal, non-commercial use only | Transfermarkt player id in the data | End of the transfer window: 15 September (summer), 15 February (winter) |
| `money_league/` | Wikipedia list of the Deloitte Football Money League (top 20 per season, top 30 from 2009/10) | Wikipedia text CC BY-SA 4.0; figures from Deloitte | Club article → Wikidata → Transfermarkt club id (P7223); 100 % of rows | 1 February after the edition's publication year (season X/X+1 is published in January X+2) |
| `awards/` | Wikipedia: yearly Ballon d'Or pages (with Kopa and Yashin Trophy), Golden Boy, FIFA FIFPRO World 11, player of the month (Premier League, LaLiga, Serie A, Ligue 1), Premier League player of the season | CC BY-SA 4.0 | Player article → Wikidata → Transfermarkt player id (P2446); 100 % of player entries | Ceremony date from the page; otherwise a conservative rule (see `ANNOUNCEMENT_RULES` in `sources/awards.py`) |
| `wikipedia/` | Wikimedia page view API: monthly user views of each player's English and German article and all redirects to it, from July 2015 | CC0 (page view data) | Transfermarkt player id → Wikidata item → articles | End of each month |

Columns that stay out: `market_value` in the eordo files and any market value in the award or Money League pages.

## processed/valuations.parquet

Built by `python -m market_value.data` from the snapshot above. One row per valuation in the population (see `docs/decisions.md`): 90,362 rows, 11,464 players, 2014-08-01 to 2026-06-11. Features cover the 365 days before the valuation date, excluding the date itself; the `prev_*` columns cover the year before that (days 366 to 730).

| Column | Meaning |
|---|---|
| `player_id`, `date`, `season` | Identifiers; `season` is the starting year of a July–June season |
| `value`, `log_value` | Target in euros and its log10 |
| `league`, `league_name`, `club_id` | League and club of the most recent top-5 league squad |
| `sub_position`, `position` | Most frequent lineup position in the window, and its group |
| `squad_games`, `starts` | Top-5 league matchday squads and starting appearances |
| `minutes`, `league_minutes` | Minutes in all competitions and in top-5 league games |
| `europe_minutes`, `champions_league_minutes` | Minutes in UEFA club competitions (qualifiers included) and in the Champions League proper |
| `europe_goal_contributions` | Goals plus assists in UEFA club competitions |
| `cup_minutes` | Minutes in domestic cups and super cups |
| `subbed_on`, `subbed_off` | Times brought on and taken off, all competitions |
| `prev_minutes`, `prev_league_minutes`, `prev_goal_contributions` | The same measures for the year before the window |
| `minutes_trend` | `minutes` − `prev_minutes` |
| `goals`, `assists`, `yellow_cards`, `red_cards` | Totals in all competitions |
| `club_league_games`, `availability` | Top-5 league games of the player's clubs during their spells, and squad games ÷ those games (max 1) |
| `longest_absence`, `current_absence` | Longest run of those club games without the player in the squad, and the run still going on at the valuation date |
| `missed_last_90_days` | Club league games without the player in the squad in the last 90 days |
| `club_ppg` | Points per top-5 league game of the current club |
| `club_league_position` | Table position of the current club after its last top-5 league game before the valuation |
| `club_elo` | Elo rating of the current club after its last game before the valuation (`src/market_value/elo.py`) |
| `opponent_elo` | Pre-game Elo of the opponents in the player's league and UEFA games in the window, weighted by minutes; NaN without such minutes |
| `league_elo` | Mean current Elo of the clubs that played in the league in the window |
| `n_clubs` | Number of top-5 clubs with a squad in the window |
| `club_revenue_rank`, `club_revenue_m` | Rank (31 if outside the top 30) and revenue in € million of the current club in the latest Money League |
| `league_top_revenue_m` | Summed revenue of the league's clubs in the latest Money League top 30 |
| `market_index_m` | Summed revenue of the whole Money League top 30 in the latest edition; a market index, not a model input (used only by the optional drift adjustment) |
| `n_transfers`, `years_since_transfer` | Moves between clubs (loans included) and years since the latest one; NaN without a recorded move |
| `last_paid_fee`, `max_paid_fee` | Latest and highest fee of a permanent move; NaN without a paid move |
| `page_views_12m`, `page_views_3m` | English plus German Wikipedia views in the complete months before the valuation month; NaN if the window starts before July 2015 |
| `<award>_points`, `<award>_count`, `<award>_years_since` | Per award (`ballon_dor`, `kopa_trophy`, `yashin_trophy`, `world_xi`, `golden_boy`, `player_of_the_month`, `player_of_the_season`): score in the latest edition (ranked: places + 1 − rank, lists: 1, league awards: wins in the last 365 days), career mentions, years since the latest mention. NaN where the award did not exist yet (league awards: in the player's league) |
| `age` | Age at the valuation date |
| `foot`, `height_in_cm`, `country_of_citizenship` | Static attributes from `players` |
| `eu_citizen` | Free movement in the EU at the valuation date (EU, EEA, Switzerland; UK nations until 2020-12-31), from the first citizenship only |
| `last_event_date`, `first_event_date` | Latest and earliest player event used for the row; exist for the leakage tests |
