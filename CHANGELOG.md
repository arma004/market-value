# Changelog

All notable changes to this project are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [1.0.0] - 2026-12-30

### Added
- Show me the money: `python -m market_value.fees` predicts what clubs actually pay. It starts from the last market value, adds the player's record and who is buying (Premier League clubs pay about a third over the value), and was scored once on the summer 2025 window: 14 % less error than "fee = market value" (typical miss 35 % against 37 %). Honest small print: it mostly trims the wild misses, and contract length, the big unknown in every negotiation, is not in the data (#38)
- Post-match analysis: `python -m market_value.interpret` shows what the models lean on (playing time, age and popularity for the value; the current value, last update and age for the next one) and where the market value model slips (youngsters, newcomers, Serie A and the Bundesliga). The project report in `reports/report.md` and a results table in the README tell the whole story in one place (#36)
- Crystal ball, tested: `python -m market_value.forecast_final_test` scored the frozen forecast once on the 2025/26 updates. It calls the direction right 56 % of the time (the "nothing changes" guess: 28 %), its chances beat the age-and-value lookup clearly (log loss 0.857 against 0.978), and the next value is typically 12.5 % off. Honest footnote: it was still a little too hopeful when a downgrade was very likely, and the winter 2026 rally caught everyone off guard (#33)
- Crystal ball, calibrated: `python -m market_value.forecast` predicts the next Transfermarkt update, with the chance of a downgrade, no change or an upgrade and the size if it comes. It beats "the value stays put" and an age-and-value lookup, uses our own model's gap to Transfermarkt without letting it peek, and sits out the spring 2020 pandemic cuts so one strange season does not make it gloomy (#31)
- Final whistle: `python -m market_value.final_test` scored the frozen models once on season 2025/26. Gradient boosting keeps its validation form (MAE 0.155, typical error 25 % against the baseline's 70 %), with an honest note that it trails the market by about 10 % and is still shy with newcomers and stars (#29)
- Tuning results are in: 720 slower, smaller steps beat the default 100 trees in every validation season (MAE 0.164 to 0.151), Ridge stays the steady reference, and every feature group survived the bench test (#26)
- Tuning bench: `python -m market_value.tuning` searches the agreed hyperparameter spaces in the season folds and benches one feature group at a time to see who really earns their place (#26)
- The benchmark to beat: a lookup baseline (median value per league, position and age band) and `python -m market_value.evaluate`, which scores every model in the season folds. Gradient boosting already cuts the baseline's error by two thirds, before any tuning (#24)
- Preprocessing that knows why a value is missing: "never" gets its meaning, "not yet invented" stays a gap for the trees, and every imputer only learns from the training seasons. Two pipelines, gradient boosting and Ridge, are ready for kick-off (#22)
- A market index from Money League revenue, kept on the bench: dividing values by it counted inflation twice, so the plain target won the trial (#22)
- A second notebook takes every feature to the scouting desk: why values are missing, which ones are lopsided or twins, how much each one says on its own, and how the market's inflation can be tracked without peeking at market values (#20)
- Trophy cabinet unlocked: Ballon d'Or, Kopa and Yashin Trophy, FIFPRO World 11, Golden Boy and player of the month and season, each counted only once the envelope was opened (#9)
- Transfer fees are back, this time from a source that lists every move per club and season, so a fee no longer gives away how a career ends (#10)
- Wikipedia page views as a popularity meter: English and German, redirects included, from July 2015 (#11)
- Follow the money: club revenue rank and league revenue from the Deloitte Money League, available from the day each edition came out (#14)
- One command, `python -m market_value.sources`, fetches all of it politely (#11)
- Home-made club Elo: every game since 2012 rates the clubs, so players now carry their club's strength, the level of the opponents they faced and how strong their league is, no outside API needed (#12)
- The physio's notebook: longest and ongoing runs of missed games, games missed in the last 90 days, and EU status that switches off for UK players when the Brexit transition ends (#6)
- Europe joins the party: Champions League, Europa League and Conference League minutes, cup minutes, substitutions, the club's league position and a second year of form, all strictly before the valuation date (#6)
- Transfer fees got a trial and were sent off: they only exist for players still active in 2023, so they would have told 2014 rows how their careers end. The decision log keeps the evidence, and the tests keep them out (#6)
- `python -m market_value.data` turns the raw snapshot into one tidy row per valuation, with every feature looking strictly backwards. No peeking at next week's team sheet (#4)
- A time-based split that respects the calendar: season 2025/26 stays locked away for the final whistle, and four expanding-window folds handle validation (#4)
- Tests that blow the whistle if a feature ever uses information from on or after the valuation date (#4)
- First look under the hood: an exploration notebook that finds out who really counts as a top-5 league player, why valuations seemed to vanish in 2024 (spoiler: the youth teams went quiet), and what that means for the split and the features (#2)
- Availability from matchday squads stands in for injury data, so a player's time on the sidelines counts without a single scraped medical record (#2)
- The pitch is marked out: folders for data, notebooks, models and reports, plus issue and pull request templates so every change arrives with its boots laced (#1)
- A decision log that already settles the big ones: market value first, transfer fee second, and no peeking at past valuations (#1)
- Data card for the Transfermarkt snapshot, including the columns that stay on the bench because they would leak the answer (#1)

### Changed
- EA ratings did not make the squad either: the free files stop at FC 24 and the newer ones sit behind a login, so they could never be judged on the seasons that count. The decision log keeps the door open for a later version (#13)
- Version 1.0.0: all three stages built, validated and tested once on 2025/26, from market value to next update to transfer fee (#40)
- Understat is off the team sheet: the site has been on a "come back soon" break since November and no open copy reaches the seasons we are judged on, so expected goals sit this one out (#7)
- Moved to Python 3.12 and an installable package; positions now come from the lineups of the time instead of today's player profile (#4)

### Fixed
- Honest clocks: the docs now say the page view download takes at least four hours, since the first full run needed about 41 with interruptions (#18)
- The exploration notebook passes the linter now, same results, tidier code (#18)
