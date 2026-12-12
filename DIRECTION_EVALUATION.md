# Frozen 2026 directional evaluation

Frozen 2026-12-12, before reading or scoring the 2026 holdout. This protocol covers direction. Movement size and large-move probability are separate outcomes and require their own frozen protocols before holdout evaluation.

## Models and dates

- Primary model is the reconstructed futures-only baseline from `src/compare_spot_direction.py`. Use the seven ordered features in `BASELINE` and their existing formulas. These use current futures return and its absolute value, volume and trade count relative to their prior 48-bar means, taker-buy volume share, and 4-bar and 48-bar return standard deviations.
- Secondary model adds the three ordered features in `SPOT`: current spot return, spot close premium relative to the futures close, and spot taker-buy volume share. Use the same model settings.
- Fit both models on the same 34,926 complete, non-flat 2023–2024 training observations used by the 2025 comparison. Fit the scaler and logistic regression on these rows only. Use scikit-learn 1.10.0 with `StandardScaler()` and `LogisticRegression(max_iter=1000)` as in the comparison script. Keep 2025 as validation and the 2025 stability check as the basis for assigning model roles.
- Score January 1 through November 30, 2026 inclusive by the UTC date of the target candle's inclusive close. On the normalized end-boundary grid the target boundary is after 2026-01-01 00:00 UTC and at or before 2026-12-01 00:00 UTC. Use the preceding history for causal features at the boundary. Freeze both fits before scoring and keep the holdout period fixed.

## Grid, labels, and eligibility

- Use Binance USD-M SOLUSDT monthly 1-minute futures and Binance SOLUSDT monthly 30-minute spot archives. Normalize inclusive close times to UTC end boundaries by adding one millisecond for futures and pre-2025 spot or one microsecond for spot from 2025. Reject duplicate or off-grid open timestamps. Mask incomplete bars, including futures bars lacking any of their 30 valid constituent minutes. Keep all 30-minute grid slots, with nulls for unusable candles. Compute returns and rolling features before filtering rows. Require adjacent closes for a return and full valid windows for rolling features.
- At each forecast boundary, use only candles ending at or before that boundary. The target is the sign of the futures close-to-close return over the next 30 minutes. Up is positive return, down is negative return. Exclude exactly flat returns and rows with unavailable targets or required features.
- Score the primary model on all eligible futures rows, regardless of spot coverage. For the secondary comparison, score both fitted models on the identical subset of eligible rows with complete spot features. Report coverage and excluded row counts, including any missing spot coverage. If the spot archives are unavailable, the primary score can still be reported and the secondary comparison remains pending.

## Reporting

- Report ROC AUC as the primary directional metric. Report Brier score and natural-log loss for up probabilities, plus sample and up counts. Report the primary futures-only score on its full eligible cohort and both models' scores and paired differences on the shared cohort. Define differences as spot-augmented minus futures-only for all metrics.
- For paired metric differences, use 10,000 circular moving-block bootstrap replicates with seed 42. Group by inclusive UTC target date, retain empty dates in the calendar, and sample contiguous 7-calendar-day blocks with replacement. Use the same sampled days for both models and truncate to the holdout's day count. Skip replicates lacking either class and report the count of valid replicates. Report the 2.5th and 97.5th percentiles of valid paired differences.
- Report the realized absolute futures return ≥1% subset separately as a retrospective diagnostic using the same fitted probabilities. Use the all-non-flat cohort for the directional evaluation. Keep the frozen model roles after seeing holdout scores.
