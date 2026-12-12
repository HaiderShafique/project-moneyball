# Frozen movement-size and large-move evaluation

Frozen 2026-12-12 after the directional holdout run and before scoring either outcome below on 2026. The underlying market data has already been used for the directional evaluation. The earlier size MAE 0.2862 and RMSE 0.4422 percentage points and large-move ROC AUC 0.7738 are reported results. The workspace does not contain their exact fitted models or full specifications. This protocol freezes two reconstructed futures-only models.

## Shared data and eligibility

- Use Binance USD-M SOLUSDT monthly 1-minute futures in `data/raw/SOLUSDT/`. Use the UTC 30-minute end-boundary grid, complete-bar rule, and causal feature calculations from `src/compare_spot_direction.py`. Keep gaps on the grid and compute features and targets before filtering. Use the ordered seven-column `BASELINE` feature list from that script. Spot availability has no bearing on eligibility.
- At each current candle's end boundary, predict the next 30-minute close-to-close futures return. Compute the signed return as 100 times (next close divided by current close minus 1). Require adjacent valid closes and finite values for all seven features and the target. Include flat returns.
- Assign observations by the UTC year of the target candle's inclusive close. Fit on 2023–2024, use 2025 for an implementation check and reference scores, then evaluate January 1 through November 30, 2026 inclusive. The normalized target end boundary is strictly after 2026-01-01 00:00 UTC and at or before 2026-12-01 00:00 UTC. Use preceding history only for causal features. Use identical eligible rows for both tasks and their references.
- Fit once using scikit-learn 1.10.0 and the existing virtual environment. Fit preprocessing and reference quantities on the training rows alone. Keep the rules fixed after viewing the 2025 and 2026 scores.

## Movement size

- Target is the absolute next-30-minute futures return in percentage points.
- Fit `StandardScaler()` followed by `LinearRegression()` on the seven features. Floor predictions at zero. The constant reference predicts the training median of the target.
- Primary metric is MAE. Report RMSE as a secondary metric, both in percentage points. Report both models' scores and model-minus-reference differences on identical rows. Lower errors favor the model.

## Large-move probability

- Target is whether the absolute next-30-minute futures return is at least one percentage point, using the computed return before display rounding.
- Fit `StandardScaler()` followed by `LogisticRegression(max_iter=1000)` on the seven features. Use the predicted positive-class probability. The constant reference predicts the training event prevalence.
- Primary metric is ROC AUC. Also report Brier score and natural-log loss. Report both models' scores and model-minus-reference differences on identical rows. Higher AUC and lower probability losses favor the model. Score probabilities without applying a classification threshold.

## Reporting and uncertainty

- For each split, report grid slots, missing targets, remaining rows with missing features, eligible rows, and observed large-move count and rate. Report the training fit count. Keep the 2025 results distinct from the 2026 results.
- Report 95% percentile intervals for the 2026 model-minus-reference metric differences. Use 10,000 paired circular moving-block bootstrap replicates with seed 42 and 7-calendar-day blocks grouped by inclusive UTC target date. Keep empty dates in the calendar, sample whole blocks with replacement, and truncate the sequence to the holdout's calendar-day count. Use the same draw for the model and reference and reuse the draws across the two tasks. Skip single-class replicates for ROC AUC only and report valid replicate counts. Resample the evaluation observations with the fitted models held fixed.
