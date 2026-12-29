# Project report

## Question

1. **Market value:** how well can the Transfermarkt market value of a top-5 league player be estimated from what is known about him on the valuation date, without his past valuations?
2. **Next update:** given the current value, will the next Transfermarkt update go down, stay or go up, and by how much?

The first model explains value from profile and performance, so a large gap to the listed value points to a player worth a closer look. The second one uses the current value, because it is published on the origin date, and the first model's gap to it.

## Data

- **Main source:** the transfermarkt-datasets snapshot, frozen at July 2026. It has 90,362 valuations of 11,464 players in the Premier League, LaLiga, Serie A, Bundesliga and Ligue 1, from August 2014 to June 2026.
- **External sources:** Elo ratings computed from the snapshot's games, transfer fees from a club-season source, Deloitte Money League revenues, awards from Wikipedia, and Wikipedia page views.
- **No leakage:** every feature is taken from before the valuation date.
- **Left out:** Understat xG and EA ratings, because no usable source covers the validation and test seasons (decision log).
- **Forecast pairs:** each valuation is paired with the player's next valuation within 365 days, in any league.

## Approach

**Split:**
- Test set: season 2025/26.
- Validation: four expanding-window season folds, 2021/22 to 2024/25.
- The forecast is split by the season of the next valuation. Pairs whose next valuation falls in 2019/20 (pandemic cuts) stay out of training.

**Models:**
- Market value: gradient boosting on log10(value), with preprocessing that fills gaps by their cause. The references are a lookup baseline (median per league × position × age band) and Ridge.
- Forecast: a two-part gradient boosting model. A classifier gives the chance of a downgrade, no change or an upgrade; two regressors give the size of a downgrade and of an upgrade. The references are "unchanged" and the median change per age band × value band.

**Tuning:** random search in the folds. Each model was scored once on the test set after it was frozen.

## Results

### Market value: test season 2025/26 (7,346 valuations)

| Model | Validation MAE | Test MAE | Test MdAPE |
|---|---|---|---|
| Overall median | 0.585 | 0.585 | 80 % |
| Lookup baseline | 0.484 | 0.487 | 70 % |
| Ridge (tuned) | 0.220 | 0.231 | 39 % |
| **Gradient boosting (tuned)** | 0.151 | **0.155** | **25 %** |

MAE is on the log10 scale. An MAE of 0.155 is a typical factor of about 1.4, and half of the estimates are within 25 % of the listed value. The model cuts the baseline's error by two thirds in every value band.

### Next update: pairs with a next valuation in 2025/26 (7,151 pairs)

| Model | Test MAE | Test MdAPE | Direction right | Downgrades found | Upgrades found | Log loss |
|---|---|---|---|---|---|---|
| Unchanged | 0.097 | 16.7 % | 28 % | 0 % | 0 % | |
| Lookup age × value | 0.092 | 14.3 % | 38 % | 26 % | 0 % | 0.978 |
| Gradient boosting (tuned) | 0.085 | 11.5 % | 56 % | 66 % | 42 % | |
| **Two-part boosting (tuned)** | 0.085 | 12.5 % | **56 %** | **73 %** | **63 %** | **0.857** |

The two-part model is chosen for its chances and its balance between downgrades and upgrades. Its expected change is only a little better than "unchanged": most updates are small, and the current value already carries most of the information.

## What drives the models

Details in [`interpretation.md`](interpretation.md). Measured on the last validation season, with models fitted on earlier seasons.

**Market value**, rise of the log10 MAE when a feature group is shuffled:
- playing time +0.27
- profile, mainly age, +0.15
- popularity +0.09
- transfers +0.07
- club and league +0.06
- output +0.03

Absences, position and awards add little on top. With everything else held fixed:
- the estimate falls with age, from €7.5m at 19 to €1.4m at 33;
- it rises with minutes, from €3.0m without minutes to €6.7m at 3,400;
- it rises with club strength and popularity.

**Next update**, rise of the log loss when a group is shuffled:
- current value and last update +0.16
- profile +0.11
- every other group +0.01 or less

The chance of a downgrade rises with age, from 28 % at 19 to 58 % at 33. After a downgrade a further downgrade is likely (50 %); after a large rise it is not (15 %). When our market value model is below Transfermarkt, a downgrade is more likely: 44 % against 32 % when the model is above. This is the effect the gap feature was added for, but it is small next to age and the last change.

## Limitations

- **The market moved above the model in 2025/26.** The market value model is about 10 % too low on the test season (bias −0.048). The largest gaps are in Serie A and the Bundesliga, 16 to 18 % too low. Trees cannot extrapolate beyond the value level of their training seasons.
- **Young and new players are hard.** Players aged 20 or younger are valued about 26 % too low (MdAPE 40 %). Players new to the dataset are valued 25 % too low (MdAPE 38 %).
- **Shrink to the middle.** Players under €1m are overvalued by about 23 %, those at €5–20m undervalued by about 19 %.
- **Downgrade chances at the top are too low.** In the test season, pairs with a predicted 80–90 % chance were downgraded 94 % of the time. That season had more downgrades than any other except 2019/20.
- **Updates after the snapshot are missing.** Forecast test pairs exist only if the next update happened before July 2026, so the test horizons are a little shorter than in validation.
- **Frozen data.** The snapshot is frozen at July 2026, so current predictions need a fresh source of values and features.

## Next steps

- **Stage B:** transfer fees, scored against "fee = market value at the time of transfer".
- **Market drift:** a term the model can extrapolate, for example a linear trend on the residuals.
- **New players:** a feature for the level of the league they came from.
- **Forecast calibration:** a calibration that follows the share of downgrades per update window, checked on new seasons.
