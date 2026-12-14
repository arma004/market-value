# Technical decisions

Each entry records one decision: date, decision, reasoning, alternatives considered, and the evidence behind it (metric, plot or source).

## 2026-12-14 · Problem framing

**Decision:** Split the task into two stages. Stage A predicts the market value of a top-5 league player at a cut-off date from profile and performance features measured before that date. Stage B predicts the transfer fee of completed transfers and uses the Stage A estimate as an input. Stage A comes first.

**Reasoning:** Market values exist for every top-5 league player (about 2,500 at any time), whereas disclosed transfer fees exist only for a few hundred transfers per season. Fees are also biased by selection, since only players who were sold have one. A fee model therefore depends on a good value estimate.

**Alternatives considered:** A fee-only model was rejected because there is too little data and the selection bias would dominate.

**Baselines to beat:** Stage A: the median value per league × position × age band. Stage B: fee = market value at the time of transfer.

**Metric:** MAE on log value, plus median absolute percentage error per value band. Values span three orders of magnitude, so an error in euros would be dominated by a few stars.

## 2026-12-14 · No past market values as features

**Decision:** Previous valuations of a player are excluded from the features.

**Reasoning:** With past values, the model mostly learns persistence and tracks the market. Without them, it explains value from profile and performance, which is the point of the project and makes it possible to spot players who look mispriced.

**Alternatives considered:** Including past values would give higher accuracy but less insight.

## 2026-12-14 · Deliverable

**Decision:** A Python package with runnable steps (fetch data → build features → train → predict) that can be rerun at any time to refresh predictions. Personal, non-commercial project.

**Reasoning:** Predictions should follow the current season, so the pipeline must be reproducible end to end, not a one-off notebook analysis.

## 2026-12-14 · Data source

**Decision:** Train on the transfermarkt-datasets snapshot (version `e44f186`, current to July 2026). Keep data loading behind a single interface so that a fresh source of values can replace it without changing the model code.

**Reasoning:** It is the only source found that holds market values, transfer fees, player profiles and per-game appearances in one place under a permissive repository licence. Its upstream updates are paused, so the target is frozen at June 2026. Predictions for the current season need current features only; new market values are needed only to retrain.

**Alternatives considered:** Collecting directly from Transfermarkt is fragile, and Transfermarkt's terms reportedly forbid automated collection (the terms page could not be fetched to confirm). Paid APIs (e.g. Sportmonks) offer statistics but no market values. FBref lost its advanced stats in January 2026. Understat (xG/xA for the top-5 leagues since 2014/15) remains a candidate for additional features.

**Evidence:** Schema and coverage checked on the downloaded file: 14 top-5 league seasons of games, 8k to 18k valuations per year for top-5 league players, 400 to 900 transfers per season with a positive fee involving a top-5 league club.

**Limitations found:** Contract expiry, international caps and current club exist only as the value at scrape time and cannot be used for historical training rows. No injury data. Valuation counts for top-5 league players drop by about half from 2024 onwards; to be explained in exploration before choosing the training window.

## 2026-12-14 · Availability instead of injury data

**Decision:** Derive an availability feature group from matchday squads (`game_lineups`) instead of sourcing injury records. For each player and cut-off date: the share of the club's league games in the matchday squad, the longest absence streak, and absences in the last 6 and 12 months. Red and yellow cards from `appearances` separate part of the suspensions.

**Reasoning:** `game_lineups` holds the full matchday squad (about 19–21 players per team) for every top-5 league game from 2013/14 to 2025/26. It comes from the same source as the rest of the data, can be computed up to any cut-off without leakage, and refreshes with it. For market value, whether a player is available matters more than why.

**Alternatives considered:** Transfermarkt injury history (terms reportedly forbid automated collection, and access is blocked); a Zenodo injury dataset (Premier League only); API-Football injuries (paid, only since 2021); Sportradar and TransferRoom (at most 3 seasons, or commercial).

**Limitation:** The feature cannot tell an injury from being dropped.

## 2026-12-14 · Population definition

**Decision:** A valuation belongs to the modelling population if the player was in a top-5 league matchday squad during the 365 days before the valuation date, and the player's most recent squad in any competition is with the same club. League and club are taken from that most recent squad.

**Reasoning:** `player_valuations.player_club_domestic_competition_id` comes from the club's current league in `clubs`, not the league at valuation time. It also includes youth and reserve players, whose valuations become rare from 2024 onwards; that causes the apparent halving of valuations. The squad-based rule uses only information available at the cut-off and gives a stable 7,000–10,000 valuations per year (90,362 in total, 11,464 players, 2014-08 to 2026-06).

**Alternatives considered:** The league column (not time-correct, and unstable). Players with any top-5 squad in the window, without the same-club check, would keep 6.9 % of valuations for players who had already left or were on loan outside the top-5 leagues.

**Evidence:** `notebooks/01_data_exploration.ipynb`, section 1; `reports/figures/01_population_scope.png`.

## 2026-12-14 · Split and validation

**Decision:** Split by time, using seasons from 1 July to 30 June.

- **Test:** every valuation from 2025-07-01 (season 2025/26, 7,346 rows, 8.1 %). It is evaluated once, after model selection is frozen.
- **Validation:** expanding-window cross-validation over the four seasons 2021/22 to 2024/25. Fold *k* trains on all seasons before its validation season and validates on that season (train 51k → 76k rows, validation 7–8k rows per fold). `season_folds()` returns these folds in the format scikit-learn accepts as `cv=`.
- **Final model:** refit on all seasons before the test period, then scored once on the test season.
- **Reporting:** test results are reported separately for players with and without rows in the development set (16 % of test rows belong to players the model has never seen).

**Reasoning:** Each player is valued about five times, and values drift upwards over time. A shuffled k-fold or a random 70/20/10 split puts near-copies of a player's training rows into validation, and lets the model see future market levels. Training only on the past and evaluating on the next season matches how predictions are used.

**How this relates to 70/20/10:** cut at season boundaries, a fixed chronological split comes out at 66/26/8 (train 2014/15–2021/22, validation 2022/23–2024/25, test 2025/26). The expanding window uses the same test season, but replaces the single validation block with four one-season folds. That gives four estimates instead of one and lets every fold train on as much past data as was available at the time.

**Why there is no gap between train and validation:** a training row's target is published before the validation season starts, and every validation feature uses only events before its own valuation date. Information known before a valuation is legitimately available when predicting it, even when it overlaps a training row's window.

**Leakage safeguards in the dataset:**

- Every feature comes from events strictly before the valuation date and at most 365 days earlier; `tests/test_dataset.py` checks this on every row.
- Scrape-time columns are excluded and tested to be absent.
- The position is taken from the most frequent lineup position in the window instead of `players.position`, which records the position at scrape time and would carry later positional changes back in time.
- Anything fitted on data (imputers, encoders, scaling, league-year levels for the drift) is fitted inside the pipeline on the training part of each fold only.

**Alternatives considered:** shuffled k-fold, and a random 70/20/10 split (both leak across a player's rows and hide the drift); GroupKFold by player (tests unseen players, but mixes time periods and would be optimistic under drift); a fixed chronological 66/26/8 holdout (valid, but a single estimate).

## 2026-12-14 · Availability denominator across clubs

**Decision:** Availability = top-5 league squad games ÷ top-5 league games of the clubs the player belonged to while belonging to them. A club spell runs from the first to the last squad with the club in any competition. The earliest spell starts at the window start; the latest runs to the valuation date. The ratio is capped at 1.

**Reasoning:** 12.8 % of rows have a club change inside the window. Counting only the current club's games would understate availability for players who joined mid-window from a league in the dataset, and overstate it for those who left a top-5 club.

**Limitation:** a player who joined from a league outside the dataset has no earlier spell, so the window start is assumed for the first top-5 club.
