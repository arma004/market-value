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
| `transfers` | 175,165 | transfer | Stage B target (`transfer_fee`) and market value at transfer |

Top-5 league ids: `GB1` Premier League, `ES1` LaLiga, `IT1` Serie A, `L1` Bundesliga, `FR1` Ligue 1. League games cover seasons 2012/13 to 2025/26.

### Columns that must not be used as features

- `players.market_value_in_eur`, `players.highest_market_value_in_eur`: derived from the target.
- `players.contract_expiration_date`, `international_caps`, `current_club_*`, `agent_name`: only the value at scrape time is stored, so historical rows would see future information.
- `player_valuations.player_club_domestic_competition_id`: joined from the club's current league, not the league at valuation time. League membership comes from matchday squads instead (see `docs/decisions.md`).
- `clubs.total_market_value`, `net_transfer_record`, `squad_size`: club state at scrape time; total value is built from the target.
- `transfers.market_value_in_eur`: allowed for Stage B only, as the value known at the time of the transfer.
