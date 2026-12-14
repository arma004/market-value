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
