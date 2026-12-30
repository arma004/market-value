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

- Every feature comes from events strictly before the valuation date and at most 730 days earlier (365 for most features); `tests/test_dataset.py` checks this on every row.
- Scrape-time columns are excluded and tested to be absent.
- The position is taken from the most frequent lineup position in the window instead of `players.position`, which records the position at scrape time and would carry later positional changes back in time.
- Anything fitted on data (imputers, encoders, scaling, league-year levels for the drift) is fitted inside the pipeline on the training part of each fold only.

**Alternatives considered:** shuffled k-fold, and a random 70/20/10 split (both leak across a player's rows and hide the drift); GroupKFold by player (tests unseen players, but mixes time periods and would be optimistic under drift); a fixed chronological 66/26/8 holdout (valid, but a single estimate).

## 2026-12-14 · Availability denominator across clubs

**Decision:** Availability = top-5 league squad games ÷ top-5 league games of the clubs the player belonged to while belonging to them. A club spell runs from the first to the last squad with the club in any competition. The earliest spell starts at the window start; the latest runs to the valuation date. The ratio is capped at 1.

**Reasoning:** 12.8 % of rows have a club change inside the window. Counting only the current club's games would understate availability for players who joined mid-window from a league in the dataset, and overstate it for those who left a top-5 club.

**Limitation:** a player who joined from a league outside the dataset has no earlier spell, so the window start is assumed for the first top-5 club.

## 2026-12-15 · More features from the snapshot

**Decision:** Add playing time in UEFA club competitions (all and Champions League only), goal contributions there, domestic cup minutes, substitutions on and off, the club's league position, and a second lookback year (`prev_minutes`, `prev_league_minutes`, `prev_goal_contributions`, `minutes_trend`).

**Reasoning:** The first dataset had about 15 effective features, several of them near duplicates. European play separates clubs and players within a league (28 % of valuations have European minutes in the window). A second year keeps a regular starter with one injury-hit season apart from a squad player. Appearances start in July 2012, so the two-year lookback is complete from the first valuation in August 2014.

**Evidence:** Spearman ρ with log value: `prev_minutes` 0.57, `subbed_off` 0.55, `europe_minutes` 0.52, `champions_league_minutes` 0.46, `cup_minutes` 0.42, `club_league_position` −0.36. Substitution events are complete for every season; the rise from 2020 reflects the five-substitute rule, not a coverage change.

## 2026-12-15 · Transfer history is not a Stage A feature

**Decision:** No feature is built from the `transfers` table: no previous fees, no number of moves, no time since the last move.

**Reasoning:** The snapshot only holds transfers of players who were still active in 2023 or later. Every population player whose last season is 2022 or earlier has no transfer at all; from 2023 on, almost all have one. A 2014 row with a transfer history therefore tells the model that the player will still be playing nine years later, which was not known in 2014. The share of rows with a known paid fee rises from 17 % (2014/15) to 74 % (2025/26) for the same reason.

**Evidence:**

| Last season of the player | Players | Share with any transfer |
|---|---|---|
| 2013 to 2022 | 4,965 | 0 % |
| 2023 | 729 | 100 % |
| 2024 | 985 | 79 % |
| 2025 | 4,785 | 98 % |

**Consequence for Stage B:** transfer fees as a target carry the same selection. Fees from older seasons only cover players whose careers lasted until 2023, so Stage B must be trained and judged with that in mind (for example on recent seasons only). Stage B therefore takes its fees from eordo (2026-12-30).

**Related:** `foot`, `height_in_cm` and `country_of_citizenship` are missing more often for players who stopped before 2023 (about 2 % against 0.4 %). Missing-value indicators for these columns would carry the same signal, so they are imputed without indicators.

## 2026-12-15 · National team data is a limitation

**Decision:** No national team features. International standing is only covered indirectly, through European club competitions.

**Reasoning:** The snapshot holds national team tournament results from 2006, but lineups and appearances only from 2024 (World Cup 2026, Euro 2024, Copa América 2024, Africa Cup of Nations, Asian Cup) and no qualifiers or friendlies. A feature built from them would be zero for every row before 2024, so the model would learn a change in coverage rather than a quality signal. `players.international_caps` is a value at scrape time and leaks.

**Alternatives considered:** No public dataset gives caps per player and date: martj42/international_results has match results without players, RSSSF and Wikipedia list only record holders. A full history would require collecting Transfermarkt national team pages, which is not done in this project.

## 2026-12-15 · Absences and EU status

**Decision:** Add the absence features that the availability entry above promised: the longest run of club league games missed (`longest_absence`), the run still going on at the valuation date (`current_absence`) and games missed in the last 90 days. Add `eu_citizen` for free movement in the EU at the valuation date.

**Reasoning:** The availability share cannot tell one long injury from many short absences, nor whether a player is out right now. Spearman ρ with log value: `longest_absence` −0.39, `current_absence` −0.33, `missed_last_90_days` −0.31. EU status decides whether a player needs a non-EU squad place in Spain and Italy, or a work permit in England after Brexit.

**Simplifications:** absences cannot tell injury from being dropped. Only the first citizenship is known, so dual nationals with an EU passport count as non-EU; agreements such as Cotonou are ignored.

## 2026-12-15 · Further sources in the queue

| Source | Factor from the literature | Issue |
|---|---|---|
| Wikipedia page views, matched through the Transfermarkt id in Wikidata (99.1 % of rows) | Popularity | #11 |
| ClubElo ratings per day | Club strength and level of opponents faced | #12 |
| EA FIFA/FC ratings | Expert rating; tested as a separate model variant, because it is close to a past valuation | #13 |
| Deloitte league and club revenues | Financial power of clubs and leagues; market inflation | #14 |
| Understat | Shot and chance quality | #7 |
| Awards | Individual recognition | #9 |
| Transfer fees from a club-season source | Past fees, market inflation, selling clubs | #10 |

Not obtainable without Opta data: passes, dribbles, duels. Not obtainable at the time of a valuation: contract length, national team caps.

## 2026-12-15 · Club Elo computed from the snapshot

**Decision:** Compute club Elo ratings from the snapshot's games (all club competitions since July 2012) instead of downloading ClubElo. Features: the current club's rating, the minute-weighted pre-game rating of the opponents in league and UEFA games (the "level of games played" from Poli 2024), and league strength as the mean rating of a league's clubs.

**Reasoning:** The ClubElo API (`api.clubelo.com`) timed out on 2026-12-15, and collecting the website page by page is not an acceptable substitute. Computing the ratings ourselves keeps Transfermarkt club ids (no name matching), updates with every snapshot and is as-of by construction: the rating before a game uses earlier games only.

**Method:** World Football Elo update (K = 20, home advantage 65, larger steps for wider goal differences). A club seen for the first time starts at the mean of the three lowest ratings in its competition, since newcomers are usually promoted sides. A first pass over the games before 2014-08-01 (the first valuation date) seeds the final pass, so ratings do not all start equal; the seeds use no game on or after that date. Cup games against lower-division clubs count for the clubs' ratings but not for `opponent_elo`, because clubs that only appear in cups have no reliable rating.

**Evidence:** Against the current ClubElo ranking for 26 top clubs matched by name: Pearson 0.91, Spearman 0.86. League strength follows the market drift (Premier League 1456 in 2014/15, 1597 in 2025/26). Spearman ρ with log value: `club_elo` 0.45, `opponent_elo` 0.23, `league_elo` 0.19.

## 2026-12-16 · Transfer fees from eordo/transfermarkt-data

**Decision:** Build the transfer history (number of moves, years since the latest move, latest and highest paid fee) from eordo/transfermarkt-data instead of the snapshot. A move counts from the end of its transfer window, because the source gives season and window but no day.

**Reasoning:** The source is collected per club and season, so a transfer is listed whatever became of the player later. Unlike the snapshot, its coverage does not depend on the future. It reaches from 1992/93 to 2025/26 and carries Transfermarkt ids, so no name matching is needed.

**Evidence:** moves seen in matchday squads between two clubs of the covered leagues (league games at most 200 days apart, membership taken from the games of that season), and the share eordo knows:

| Season | Players who stopped before 2023 | Players active in 2023 or later |
|---|---|---|
| 2014 | 100.0 % | 99.5 % |
| 2017 | 99.7 % | 99.8 % |
| 2020 | 99.4 % | 99.8 % |
| 2022 | 98.6 % | 99.9 % |

A first version of this check, without the 200-day limit, showed a gap from 2018 on. It came from the check itself: players who dropped to a lower division in between appeared to move years after their real transfer, and those players stop earlier more often.

**Alternatives considered:** d2ski/football-transfers-data (same idea, but ends in 2021; the snapshot would have to fill 2021 to 2023 and brings the leak back); ewenme/transfers (ends in 2022, no player ids).

**Limitations:** only moves involving a club of the eight leagues are known, so earlier careers elsewhere are incomplete; the source states no licence and is used for personal analysis only.

## 2026-12-16 · Individual awards

**Decision:** Seven awards from Wikipedia, matched through Wikidata: Ballon d'Or (from 2007), Kopa Trophy (2018), Yashin Trophy (2019), FIFA FIFPRO World 11 (2005), Golden Boy (2003), player of the month (Premier League 1994, Ligue 1 2003, LaLiga 2013, Serie A 2019) and Premier League player of the season (1995). Each award gives three features: points in the latest edition, mentions over the career, years since the latest mention (encoding agreed in #9).

**Announcement dates:** the ceremony date from each Ballon d'Or and The Best page; for lists without a date a rule that is certainly after the announcement (player of the month: first day of the second month after it; player of the season: 1 July; Golden Boy: 31 December; World 11 before 2010: 31 December). The 2020 Ballon d'Or was cancelled and has no edition.

**Missing values:** NaN only before an award's first edition, for league awards before the first edition in the player's league. All award lists are complete per edition, so a player missing from a list was not on it.

**Not available:** Bundesliga player of the month, season awards outside the Premier League and a Champions League team of the season have no list on English Wikipedia.

**Evidence:** all 1,432 player entries resolve to a Transfermarkt id; the World 11 gives exactly eleven players per year (the other links in those cells are clubs, which have no player id).

## 2026-12-16 · Deloitte Money League instead of league revenue reports

**Decision:** Use the Money League list on Wikipedia: the current club's rank (31 outside the top 30) and revenue, and the summed revenue of the league's clubs in the top 30. Each edition counts from 1 February of the year it was published.

**Reasoning:** League revenues are only published in the Deloitte Annual Review PDFs. The Money League gives club-level revenue per season, matched to Transfermarkt club ids through Wikidata (100 % of rows), and its league sums follow the Premier League's growth.

**Limitation:** clubs outside the top 30 carry no revenue; the league sum measures the top of a league, not its whole revenue.

## 2026-12-16 · Sources that could not be added

- **Understat (#7):** the site answered every request with a maintenance page on 2026-12-15, and no public copy of its per-match data exists. Automated access was not forced. Dropped on 2026-12-29, see below.
- **EA FIFA/FC ratings (#13):** free downloads with update dates end in September 2023 (FIFA 15 to FC 24); FC 25 and FC 26 are only on Kaggle, which needs an account. Without current ratings the variant could not be compared fairly on 2024/25 or used for current predictions.
- **ClubElo API (#12):** timed out; replaced by Elo ratings computed from the snapshot.

## 2026-12-21 · Page views at Wikimedia's rate limit

**Decision:** Fetch page views at 200 requests per minute with at most three parallel requests, with a contact address taken from the `MARKET_VALUE_CONTACT` environment variable, and save progress every 1,000 titles.

**Reasoning:** Since 2026 Wikimedia allows 10 requests per minute to bots without a contact in the user agent and 200 per minute to bots with one; a first run without a contact was throttled and stalled. Redirects stay in, because views under an article's former title would otherwise be lost, which is why the download takes at least four hours (the first full run took about 41 hours with interruptions). The contact stays out of the repo.

**Alternative considered:** the monthly page view dumps; they hold every article of every wiki, several gigabytes per month for more than ten years.

## 2026-12-23 · Page views do not depend on how a career continues

**Check:** a player has page views only if a Wikipedia article is linked to his Transfermarkt id in Wikidata today. If articles of players who later faded were missing more often, zero views would hint at the future.

**Evidence:** players without a linked article, by peak value fifth:

| Peak value fifth | Active in 2023 or later | Stopped before 2023 |
|---|---|---|
| lowest | 22.3 % | 16.8 % |
| second | 1.5 % | 0.3 % |
| third to highest | 0.0 % | 0.0 % |

Raw zero-view shares are higher for players who stopped earlier (4 to 16 % against 2 to 5 % per season), but at equal value the gap disappears, so it reflects lower values, not later careers. Page views have a Spearman ρ of 0.72 with the log value. They are NaN for the 2014/15 and 2015/16 valuations, whose twelve-month window starts before July 2015.

## 2026-12-23 · Preprocessing plan

**Decision** (agreed after the feature analysis in notebook 02, implemented in `preprocessing.py`):

- **Structural gaps** (nothing to measure) get their meaning before any fitting: no paid transfer = fee 0, never moved or never on an award list = 30 years since (longer than the longest gap seen, 18.8 years), plus `has_paid_fee` and `has_moved`.
- **Calendar gaps** (source did not exist yet) stay NaN for gradient boosting; Ridge gets the training median plus a missing indicator.
- **Profile gaps** (under 1 %) are imputed with the median or most frequent value, without an indicator, because profile gaps are slightly more common for players who stopped earlier.
- **Transforms:** `log10(1 + x)` and standard scaling for Ridge only; trees get raw values.
- **Encoding:** one-hot for league, position, sub-position, foot and citizenship; levels below 0.2 % of the training rows and unseen levels are pooled into one level.
- **Dropped:** `club_revenue_m` (73 % missing, ρ = −0.93 with `club_revenue_rank`).
- Every step that learns from data is inside the pipeline, so it is fitted on the training seasons of each fold only.

**Market drift:** the plan was to model `log10(value) − log10(market index)` with the Money League revenue index and keep it only if it beats the plain target in the season folds. It does not:

| Model | Target | MAE 2021/22 | 2022/23 | 2023/24 | 2024/25 | Mean | Mean signed error 2024/25 |
|---|---|---|---|---|---|---|---|
| Gradient boosting | plain | 0.161 | 0.165 | 0.167 | 0.165 | **0.165** | −0.015 |
| Gradient boosting | index-adjusted | 0.161 | 0.166 | 0.170 | 0.169 | 0.167 | +0.057 |
| Ridge | plain | 0.210 | 0.224 | 0.228 | 0.225 | 0.222 | |
| Ridge | index-adjusted | 0.210 | 0.222 | 0.228 | 0.227 | 0.222 | |

(MAE on the log10 scale, default hyperparameters.) The plain boosting model is only slightly too low in the later seasons (about 3 %), the adjusted one is up to 14 % too high: fees, page views and league revenue already rise with the market, so the index counts the drift twice. The plain target is the default; the adjustment stays available as `adjust_drift=True` for later checks.

**Watch:** the plain model's bias grows slightly towards the later folds (−0.013, −0.015); the test season will show whether it keeps growing.

## 2026-12-23 · Lookup baseline and first comparison

**Baseline:** median `log10(value)` of the training rows per league × position × age band (≤20, 21–23, 24–26, 27–29, 30–32, 33+), falling back to league × position, league and the overall median for empty cells. It is the rule a scout would use without a model.

**Metrics** (validation season of each fold, mean over 2021/22 to 2024/25): MAE on the log10 scale (the training objective), bias, median absolute percentage error (MdAPE) overall and per value band, MAE for players known from the training seasons and for new ones.

| Model | MAE | Bias | MdAPE | MAE known | MAE new | MdAPE <€1m | €1–5m | €5–20m | €20m+ |
|---|---|---|---|---|---|---|---|---|---|
| Overall median | 0.585 | −0.047 | 82 % | 0.554 | 0.706 | 775 % | 40 % | 70 % | 90 % |
| Lookup baseline | 0.484 | −0.105 | 72 % | 0.466 | 0.556 | 294 % | 50 % | 64 % | 84 % |
| Ridge (default) | 0.221 | −0.009 | 38 % | 0.209 | 0.269 | 61 % | 35 % | 36 % | 36 % |
| Gradient boosting (default) | **0.164** | −0.006 | **28 %** | 0.153 | 0.211 | 40 % | 30 % | 26 % | 21 % |

**Second check whether ML is needed:** yes. Gradient boosting with default settings cuts the baseline's MAE by two thirds (0.484 to 0.164; a typical error factor of 1.46 instead of 3.0) and its MdAPE from 72 % to 28 %, in every value band and for new players as well. The baseline is worst for cheap players, whose values it overestimates by a factor of 4 at the median, because age, league and position say little about a fringe player.

**Next:** tune gradient boosting and check its feature selection in the season folds (step 7); Ridge stays as the interpretable reference.

## 2026-12-26 · Tuned gradient boosting, all feature groups kept

**Search** (agreed spaces, season folds, `reports/tuning_*.csv`): 40 random candidates for gradient boosting, an 11-step alpha grid for Ridge. Every one of the 40 boosting candidates beats the default settings (validation MAE 0.151 to 0.160 against 0.164); the default's 100 trees are simply too few. Squared error wins over absolute error (best 0.1511 against 0.1521).

**Chosen** (`reports/tuned_params.json`): learning rate 0.040, 720 trees, 102 leaves, at least 148 rows per leaf, L2 penalty 2.76, 54 % of the features per split, squared error. Ridge: alpha 100.

| Model | MAE | Bias | MdAPE | MAE known | MAE new | MdAPE <€1m | €1–5m | €5–20m | €20m+ |
|---|---|---|---|---|---|---|---|---|---|
| Lookup baseline | 0.484 | −0.105 | 72 % | 0.466 | 0.556 | 294 % | 50 % | 64 % | 84 % |
| Ridge (tuned) | 0.220 | −0.007 | 38 % | 0.208 | 0.270 | 61 % | 34 % | 35 % | 35 % |
| Gradient boosting (default) | 0.164 | −0.006 | 28 % | 0.153 | 0.211 | 40 % | 30 % | 26 % | 21 % |
| Gradient boosting (tuned) | **0.151** | −0.003 | **26 %** | 0.137 | 0.205 | 39 % | 28 % | 23 % | 18 % |

The tuned model is better in every validation season (0.150, 0.152, 0.155, 0.148 against 0.161 to 0.167), with a fold standard deviation of 0.003. Tuning barely moves Ridge (0.221 to 0.220).

**Over- or underfitting:** the tuned model fits the training seasons much more closely (train MAE 0.100, validation 0.151, gap 0.052; default: 0.148, 0.164, 0.017). The gap comes with the setup rather than with one lucky candidate: players reappear in many seasons, so a deeper model learns them, and even the most regularised candidates within 0.002 of the best keep a gap of 0.039 or more. As the validation error falls in every fold, the extra capacity is kept. Most of the gain is for known players (0.153 to 0.137); new players improve less (0.211 to 0.205).

**Shrink to the middle:** out-of-fold, the median ratio of predicted to actual value is 1.17 for players under €1m (default 1.20) and 0.91 for players above €20m (default 0.875); 35 % of the €20m+ predictions are too high (default 32 %). The pull towards the middle is slightly weaker but still there.

**Feature groups** (`reports/ablation.csv`, tuned boosting, one group left out at a time): every group earns its place, so none is dropped. Increase in validation MAE without the group: profile +0.053, playing time +0.021, transfers +0.013, popularity +0.010, club and league +0.009, awards +0.006, output +0.003, position +0.002, absences +0.001.

**Next:** tuned gradient boosting is the candidate for the single test on season 2025/26, next to the lookup baseline and tuned Ridge (step 8, after approval).

## 2026-12-26 · Final test on season 2025/26

**Setup:** the models frozen in step 7 were fitted on every development season (2014/15 to 2024/25) and scored once on the 7,346 valuations of the test season (11 August 2025 to 11 June 2026). Nothing was changed afterwards (`reports/test_results.md`).

| Model | Validation MAE | Test MAE | Validation MdAPE | Test MdAPE | Test bias | Test MAE known | Test MAE new |
|---|---|---|---|---|---|---|---|
| Overall median | 0.585 | 0.585 | 82 % | 80 % | −0.237 | 0.589 | 0.564 |
| Lookup baseline | 0.484 | 0.487 | 72 % | 70 % | −0.226 | 0.476 | 0.545 |
| Ridge (tuned) | 0.220 | 0.231 | 38 % | 39 % | −0.058 | 0.217 | 0.297 |
| Gradient boosting (tuned) | 0.151 | **0.155** | 26 % | **25 %** | −0.048 | 0.137 | 0.245 |

Test MdAPE per value band for gradient boosting: 42 % under €1m, 28 % for €1–5m, 25 % for €5–20m, 18 % above €20m.

**Second check whether ML is needed:** yes. On the test season gradient boosting cuts the baseline's MAE by 68 % (0.487 to 0.155) and its typical percentage error from 70 % to 25 %, in every value band. It also beats Ridge clearly (0.155 against 0.231), so the less interpretable model earns its place. The test error is close to the validation error (0.155 against 0.151), so the season folds were a fair guide and there is no sign of leakage or overfitting to the folds.

**Weak spots:**
- **Values drift above the model.** The bias grows from −0.003 in validation to −0.048 on the test season, so the model is about 10 % too low on average. It is largest in March and May 2026 (−0.10 and −0.09); the 33 valuations of August and September 2025 are too few to read. Trees cannot predict beyond the value level of their training seasons, so the rise of the market in 2025/26 is only partly carried by the features (fees, page views, revenue). This is the drift the decision log asked to watch; the Money League adjustment lost in the season folds and was not retried on the test season.
- **New players are harder.** For players without a development row the MAE is 0.245 (validation 0.205) and the bias −0.124, so they are valued about 25 % too low. They are 16 % of the test rows.
- **Shrink to the middle** stays: cheap players are overvalued (bias +0.090 under €1m), expensive ones undervalued (−0.064 above €20m). Star players far above the usual age curve are undervalued the most; for a 32-year-old top striker the model gave about 60 % of the Transfermarkt value.

**Next:** interpret the model (permutation importance, partial dependence for age and minutes) and write the report. Ideas for a later round, to be checked in the season folds and not on this test season: a drift term the trees can extrapolate (for example a linear model on the residual trend), and features for players new to the top-5 leagues (previous league level).

## 2026-12-26 · Second stage: forecast the next market value update

**Question:** can the model forecast the next Transfermarkt update? Not the market value model as it is: it ignores the current value, and "the value stays as it is" already forecasts the next update with a log10 MAE of 0.092 (typical error 17 %), against 0.155 for the market value model. The difference between the model and Transfermarkt barely predicts the next change on its own (Spearman ρ 0.04).

**Decision** (`forecast.py`):

- **Unit and target:** every valuation of a top-5 league player is a forecast origin. The target is `log10(next value / current value)`, the player's next valuation in any league. Origins without a next valuation within 365 days (3 %) are left out. The next update comes after a median of 156 days, mostly in June (27 %) or December (22 %).
- **Features:** all dataset features of the origin row, plus the current value, the change from the previous valuation, the days since it, and the market value model's gap (estimate minus current value). The current value is allowed here because it is published on the origin date; the rule against past values belongs to the market value model. The days until the next update are not a feature, as they are unknown at the origin.
- **Leak-free gap:** the estimate for a row in season *s* comes from the tuned market value model fitted on seasons before *s* only. Seasons 2014/15 and 2015/16 have no history and get no gap. The market value model's hyperparameters were tuned on 2021/22 to 2024/25, a mild form of prior knowledge.
- **Split by the target date:** validation season *s* holds the pairs whose next valuation falls in *s*; training uses only pairs whose next valuation came before *s*. Test: next valuations in 2025/26. Splitting by origin date instead would have covered only 61 % of the test season, because the next update of the last valuations lies after the snapshot. The test season was already used for the market value model, and its result (bias −0.048) is known; nothing in this stage is tuned on it.
- **Baselines:** "unchanged" and the median change per age band × value band (validation MAE 0.092 and 0.088).

**First comparison** (default settings, validation 2021/22 to 2024/25): gradient boosting reached a MAE of 0.087 and called 53 % of the directions right (down, unchanged, up; changes under 5 % count as unchanged), against 33 % for "unchanged" and 40 % for the lookup.

**The gap:** within every age band, downgrades are more frequent when the model is below Transfermarkt and less frequent when it is above (33+: 69 % against 44 %; `reports/forecast_gap_by_age.md`). Overall the pattern is hidden because older players are downgraded often whatever the gap. In the model the gap adds little (direction 52.8 % against 52.4 % without it, the same MAE), as the boosting model sees the same features as the market value model. It stays in because it costs nothing and makes a forecast explainable.

## 2026-12-26 · Two-part forecast: chance and size

**Problem:** a single regressor predicts the expected change. For players who are then downgraded it predicts −11 % at the median, against −20 % that came; for upgrades +7.5 % against +33 %. That is the correct average, but it does not answer how deep a downgrade goes if it comes.

**Decision:** a two-part model (`TwoPartForecaster`):
- a gradient boosting classifier gives the chances of a downgrade, no change or an upgrade;
- two gradient boosting regressors, fitted on downgrades and on upgrades only, give the size if it comes;
- the weighted sum is the expected change, scored like the single regressor.

The baselines are the shares and median sizes per age band × value band.

**Tuning** (`forecast_tuning.py`, `reports/forecast_tuning_*.csv`):
- 30 classifier candidates, scored by log loss;
- 20 candidates each for the two size models and the single regressor.

The spaces are those of the market value model. The classifier gets 100 to 800 rounds, because it grows three trees per round. The size models and the regressor chose the absolute error, which fits their MAE score.

## 2026-12-27 · Pandemic updates left out of the forecast training

**Evidence:** downgrade chances above 60 % were too high (predicted 85 %, actual 72 %). In the season of the spring 2020 updates, 64 % of the next valuations were downgrades, against about 40 % in every other season, because Transfermarkt cut almost every value for the pandemic. The overestimate shrank as that season moved back in time (mean predicted against actual downgrade share: 2021/22 50 % against 42 %, 2024/25 41 % against 42 %).

**Decision:** pairs whose next valuation falls in season 2019/20 stay out of every training set of the forecast (`SHOCK_SEASONS`). Log loss falls from 0.937 to 0.917, better in all four folds; the MAE is unchanged. The chances are now close to the actual shares at the top (predicted 84 %, actual 82 %) and slightly low in the middle (35 % against 43 %).

**Recalibration rejected:**
- Shifting the chances to the class shares of the latest training season gave 0.915, better in three folds and worse in one.
- Isotonic calibration on the latest training season gave 0.950, because the classifier then misses that season.

The remaining offsets of 3 to 7 points are as large as the year-to-year swing of the downgrade share (40 to 42 %).

**Search repeated without 2019/20** (`reports/forecast_tuning_*.csv`, `reports/forecast_params.json`): the size models and the single regressor keep their settings; their best candidates are the same as before. The best classifier is new (732 rounds, 91 leaves, log loss 0.9161), but the three best lie within 0.0005 while the fold standard deviation is 0.015. The third, the earlier choice (443 rounds, 15 leaves, 0.9165), is kept: equally good within the noise, with a train–validation gap of 0.068 instead of 0.175. Validation of the frozen two-part model: log loss 0.917, MAE 0.086, MdAPE 13.9 %, direction 52 %, recall 68 % down and 63 % up.

## 2026-12-28 · Forecast test on the 2025/26 updates

**Setup:** the forecast models frozen above were fitted on every development pair (2019/20 left out) and scored once on the 7,151 pairs whose next valuation falls in season 2025/26 (12 September 2025 to 11 June 2026; `reports/forecast_test_results.md`). Nothing was changed afterwards. 44 % of these updates were downgrades, 28 % no change, 28 % upgrades (development: about 40 / 34 / 27 %).

| Model | Validation MAE | Test MAE | Test MdAPE | Test direction | Recall down | Recall up | Test log loss |
|---|---|---|---|---|---|---|---|
| Unchanged | 0.092 | 0.097 | 16.7 % | 28 % | 0 % | 0 % | |
| Lookup age × value | 0.088 | 0.092 | 14.3 % | 38 % | 26 % | 0 % | 0.978 |
| Gradient boosting (tuned) | 0.084 | **0.085** | **11.5 %** | 56 % | 66 % | 42 % | |
| Two-part boosting (tuned) | 0.086 | **0.085** | 12.5 % | **56 %** | **73 %** | **63 %** | **0.857** |

Overall shares: log loss 1.089. Size error within the actual moves, two-part against lookup: 0.036 against 0.040 for downgrades, 0.093 against 0.100 for upgrades.

**Second check whether ML is needed:** yes, for the chances; the expected change alone gains less. The two-part model cuts the log loss of the direction from 0.978 (lookup) to 0.857 and gets the direction right twice as often as "unchanged" (56 % against 28 %). The MAE of the change falls by 12 % against "unchanged" (0.097 to 0.085) and by 8 % against the lookup, the typical error of the next value from 16.7 % to 12.5 %. The test scores are at or better than validation, in line with the steady improvement over the folds (log loss 0.930 in 2021/22 to 0.891 in 2024/25), so there is no sign of leakage or overfitting to the folds.

**Weak spots:**
- **Downgrades come more often than predicted at the top.** Pairs with a predicted downgrade chance of 80 to 90 % were downgraded in 94 % of the cases (validation: 81 %), those at 60 to 80 % in 71 to 81 %. The test season had more downgrades than any development season except 2019/20.
- **Winter 2026 rose more than expected.** Updates in the first quarter of 2026 (900 pairs) rose by 0.079 on average (about 20 %); every model is 0.07 to 0.08 too low there. The other quarters are within 0.03.
- **Only updates that had happened by the snapshot are in the test.** Origins whose next valuation would come after July 2026 are missing, so the test horizons are shorter (median 140 days against 157).
- **Market value model dependency:** the gap feature uses the market value model, which is about 10 % too low on this season (final test of 2026-12-26).

**Next:** report and interpretation for both stages. Ideas for a later round, to be checked on new seasons and not on this test: a calibration that follows the share of downgrades per update window, and a feature for the time of year of the next update.

## 2026-12-29 · Understat dropped

**Decision:** shot and chance quality (xG, xA) stays out of both models; issue #7 is closed.

**Reasoning:** understat.com still showed only its holding page on 2026-12-28 (offline since early November 2026, no return date). The public copies end too early or hold the wrong level: player season stats and shots up to 2021/22 (GitHub, no licence), team xG for three leagues up to 2024/25 (Hugging Face, no licence), xG per appearance up to 2020 (Kaggle, CC0). A feature that is missing in the validation and test seasons (2021/22 to 2025/26) cannot be judged there, and the trees would only learn that it is empty in recent seasons.

**Effect:** none on the tested models, which never had it. Goals, assists and minutes from the snapshot remain the output features.

## 2026-12-29 · Interpretation on the last validation season

**Decision:** what the models rely on is measured by shuffling one feature group at a time on season 2024/25, with models fitted on the seasons before it (`market_value.interpret`, `reports/interpretation.md`). Errors per segment are read from the test season, as reporting only.

**Reasoning:** groups keep correlated columns together (for example minutes and starts), so their effect is not split between twins. The validation season keeps the test season out of any further reasoning about features. Unlike the ablation of 2026-12-26, which refits without a group, shuffling shows how much the fitted model leans on a group.

**Alternatives considered:** SHAP values would explain single predictions but add a dependency; importance on the test season would be allowed now that the models are frozen, but it would invite feature changes judged on that season.

**Findings:**
- **Market value:** playing time +0.27 log10 MAE, profile +0.15, popularity +0.09, transfers +0.07, club and league +0.06, output +0.03, the rest below +0.01.
- **Forecast:** current value and last update +0.16 log loss, profile +0.11, every other group +0.01 or less; the model gap +0.009.
- **Test-season weak spots:** players aged 20 or younger (bias −0.131), new players (−0.124), Serie A (−0.084) and the Bundesliga (−0.078).

## 2026-12-30 · Stage B: transfer fees

**Decision:**
- **Unit:** a permanent transfer with a paid fee (loans left out) of a player with a top-5 league valuation in the 365 days before the window opens.
- **Source:** eordo/transfermarkt-data for the fees and the population.
- **Cut-off:** the window opening, 1 June for the summer and 1 January for the winter.
- **Target:** log10(fee).
- **Features:** taken from the player's last valuation row before the cut-off:
  - the market value model inputs and the last market value
  - the out-of-time market value estimate minus that value (`model_gap`, as in the forecast)
  - the days since that valuation and the window
  - four flags on the buying club: top-5 league, Premier League, Saudi Pro League, same league as the player
- **Split:** by transfer season. Validation is 2021/22 to 2024/25, test is 2025/26.
- **Code:** `market_value.fees`, `reports/fee_cv_results.md`.

**Reasoning:**
- **Source:** the snapshot's own `transfers` table only covers careers that lasted until 2023 (2026-12-15). eordo lists moves whatever happened later.
- **Cut-off:** the source names the window but not the day, so the window opening is the last date that is surely before the move.
- **Buyer:** the buying club is known, as it is in a negotiation.
- **Size:** 4,398 transfers, 290 to 480 per season from 2015/16. The median fee is €5.0m, and 80 % lie between €0.6m and €27m.
- **Baseline:** fee = last market value is strong in the median (the median fee/value ratio is 0.96) and weak in the single case (MdAPE 45 %). The gap between the two leaves room for a model.

**Data fix:** the source often lists a move under one of the two clubs only; for example, Lukaku's move from Chelsea to Napoli in 2024 appears only as a Chelsea departure. The other club's league is therefore taken from the clubs the source lists per league and season. Without this, 2,232 buyers counted as "outside the eight leagues"; with it, 965 do.

**Alternatives considered:**
- **All paid moves into the top five:** about twice the rows. Players from other leagues have no features apart from their market value.
- **Exact dates from the snapshot:** the same coverage problem as above.
- **Contract length:** probably the strongest driver of a fee, but no historical source was found.

**Model choice in the season folds** (`reports/fee_cv_results.md`):
- **Search:** Ridge with alpha 10, 100 and 1,000, and 8 strongly regularised boosting settings (150 or 400 trees, 7 or 15 leaves, minimum leaf 20 or 50, learning rate 0.05).
- **Two ways to learn:** each model learns either the fee directly or log10(fee / last value), the "relative" variant.

| Model | MAE | Bias | MdAPE | Within 25 % |
|---|---|---|---|---|
| Fee = last value | 0.279 | +0.089 | 45.4 % | 31 % |
| Value × median ratio | 0.279 | +0.081 | 44.8 % | 30 % |
| Ridge alpha 1,000 (relative) | 0.242 | +0.005 | 37.8 % | 33 % |
| **Boosting 150 trees, 7 leaves, min leaf 50** | **0.241** | +0.031 | **37.5 %** | 34 % |

- **Choice:** the boosting setting is both the smallest and the best on MAE and MdAPE. The relative Ridge stays as the linear reference.
- **Train–validation gap:** 0.022 (train 0.219, validation 0.241).
- **Buyer and window flags:** without them, MAE rises to 0.252. A Premier League buyer pays a median 34 % above the last value, a buyer outside the top five 28 % below. Winter fees are 10 % below the value, summer fees 2 % below.
- **Model gap:** adds little (0.243 without it).

## 2026-12-30 · Fee test on summer 2025

**Setup:** the frozen fee models were fitted on every development season and scored once on the 424 transfers of 2025/26. The source ends after the summer window 2025, so this is the summer window only (`reports/fee_test_results.md`). Nothing was changed afterwards.

| Model | Validation MAE | Test MAE | Test MdAPE | Test within 25 % | Test bias |
|---|---|---|---|---|---|
| Fee = last value | 0.279 | 0.270 | 37.4 % | 36 % | +0.034 |
| Value × median ratio | 0.279 | 0.270 | 37.6 % | 33 % | +0.016 |
| Ridge alpha 1,000 (relative) | 0.242 | **0.233** | 36.8 % | **39 %** | −0.025 |
| **Boosting (chosen)** | 0.241 | **0.233** | **35.2 %** | 36 % | −0.021 |

**Second check whether ML is needed:**
- **Gain:** yes, but modest. The model cuts the log10 MAE by 14 % against "fee = last value", the same as in validation, so there is no sign of overfitting to the folds.
- **Where the gain comes from:** fewer large misses. The typical error falls only from 37 % to 35 % (the baseline was unusually good in this window), and the share within 25 % stays at 36 %.
- **Which model:** Ridge is as good on MAE and hits 25 % more often. Either model is fine. The rule "fee = market value, plus 34 % for a Premier League buyer" would capture much of the gain without a model.

**Weak spots:**
- **Shrink to the middle:** fees under €1m are predicted about three times too high, and fees of €20m+ about 27 % too low. Part of this follows from grouping by the actual fee.
- **Premier League buyers:** Ridge does better here (0.155) than the boosting model (0.170).
- **Missing driver:** contract length is not in the data, so a player with one year left and a player with five look the same.

**Next:** contract length and add-ons, if a source turns up; the winter window once the source covers 2026.

## 2026-12-30 · EA ratings dropped

**Decision:** EA FIFA/FC ratings stay out of every model; issue #13 is closed.

**Reasoning:** the free downloads with update dates end in September 2023 (FC 24). FC 25 and FC 26 exist only on Kaggle behind an account, which the project does not use. With no ratings for 2024/25 and 2025/26, a variant with ratings could not be compared in the last validation fold or on the test season, and it could not be used for current predictions. The same rule dropped Understat (2026-12-29).

**Effect:** none on the tested models, which never had the ratings. The idea stays open for a later version if ratings with update dates become available without an account.
