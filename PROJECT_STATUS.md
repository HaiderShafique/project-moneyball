# Project Moneyball status

Research question. Can SOL/USDT perpetual futures movement size, large-move probability, and direction be forecast 30 minutes ahead?

## Data and prior results

- Binance USD-M SOLUSDT 1-minute futures are in `data/raw/SOLUSDT/`, January 2023 through November 2026. Use the monthly files in that directory.
- Use 2023–2024 for research and training and 2025 for validation. The January-November 2026 holdout was released for direction after the evaluation rules were frozen. The other two outcomes have a separate frozen evaluation protocol.
- Prior 2025 movement-size result was linear regression with MAE 0.2862 and RMSE 0.4422 percentage points. Prior detection of moves of at least 1% achieved ROC AUC 0.7738. The prior extended directional model achieved ROC AUC 0.5496 on realized moves of at least 1%, a retrospective diagnostic. These are handoff results.
- The checkout had no commits, and the prior directional fit and exact specification were unavailable. Notebook 04 contains the SOL futures feature definitions used for this reconstruction. Notebooks 02, 03, and 05 were empty.

## Spot experiment

All 36 monthly SOLUSDT spot Parquets for January 2023 through December 2025 are in `data/raw/spot/SOLUSDT/`. The downloader reused January and February 2023 and downloaded the other months. It validates both cached and new files, parses milliseconds through 2024 and microseconds from 2025, and records gaps and early closes in `reports/SOLUSDT_spot_data_quality.csv`. [Binance archive format](https://github.com/binance/binance-public-data#data)

The March archive lacks the 13:00 and 13:30 UTC opens on March 24, 2023. The 12:30 bar closed early at 12:39:46.948 UTC. These fall within Binance's reported 11:27–14:00 UTC interruption. The partial bar is retained in raw data. [Binance outage report](https://www.binance.com/en/blog/from-our-ceo/6789340645608890113)

Both markets are indexed by UTC candle end boundaries after adjusting for their inclusive final tick. Futures 30-minute candles require all 30 valid 1-minute candles. Missing and partial bars remain null on the 30-minute grid, and returns require adjacent closes. The grid contained 52,608 slots with 0 unusable futures bars and 3 unusable spot bars. Split by the year of the target candle's inclusive close. Exclude flat targets and require all features for both fits.

Both fits use standardized logistic regression and the same 34,926 training rows. The augmented model adds current spot return, spot premium relative to futures close, and spot taker-buy share. The 2025 validation results are in `reports/spot_direction_comparison.csv`.

| 2025 cohort | Model | Rows (up) | ROC AUC | Brier | Log loss |
| --- | --- | ---: | ---: | ---: | ---: |
| All non-flat moves | Futures only | 17,427 (8,796) | 0.516972 | 0.250060 | 0.693276 |
| All non-flat moves | Futures plus spot | 17,427 (8,796) | 0.520935 | 0.249985 | 0.693127 |
| Realized move ≥1% | Futures only | 1,503 (734) | 0.470582 | 0.253050 | 0.699237 |
| Realized move ≥1% | Futures plus spot | 1,503 (734) | 0.467712 | 0.253856 | 0.700856 |

On all non-flat moves, spot ROC AUC improved by +0.00396. The 2025 stability check used a 7-day paired block bootstrap and found a 95% interval of −0.00117 to +0.00958. Brier score and log loss intervals also spanned zero. All three point estimates worsened on the retrospective large-move cohort. Futures-only is the primary directional baseline and futures plus spot is a secondary comparison.

## Resume

Run from the project root with the existing virtual environment.

```powershell
.\.venv\Scripts\python.exe src/download_spot_data.py
.\.venv\Scripts\python.exe src/compare_spot_direction.py
```

Directional evaluation rules were frozen on 2026-12-12 in [DIRECTION_EVALUATION.md](DIRECTION_EVALUATION.md). The holdout runner reproduced the 2025 results with `--verify-2025`. The directional holdout was subsequently opened under that protocol.

## 2026 directional holdout

All 11 January-November 2026 spot archives passed validation. Of 16,032 target slots, 255 were flat and excluded. The primary and paired cohorts both scored the same 15,777 targets, including 7,854 up moves. Both models fit the frozen 34,926 training rows.

| Cohort | Model | Rows | ROC AUC | Brier | Log loss |
| --- | --- | ---: | ---: | ---: | ---: |
| All non-flat | Futures only | 15,777 | 0.514338 | 0.249943 | 0.693031 |
| Realized move >=1% (retrospective) | Futures only | 719 | 0.429020 | 0.254761 | 0.702674 |
| All non-flat | Futures plus spot | 15,777 | 0.515444 | 0.250029 | 0.693205 |
| Realized move >=1% (retrospective) | Futures plus spot | 719 | 0.424997 | 0.255530 | 0.704213 |

Paired differences are spot minus futures. The 95% intervals use all 10,000 valid 7-day circular block bootstrap replicates.

| Metric | Difference | 95% interval |
| --- | ---: | ---: |
| ROC AUC | +0.001106 | [-0.005042, +0.006919] |
| Brier score | +0.000086 | [-0.000189, +0.000382] |
| Log loss | +0.000174 | [-0.000378, +0.000766] |

Spot had a small positive AUC difference and slightly higher Brier score and log loss. All intervals spanned zero. The frozen futures-only model remains primary. The movement-size and large-move probability rules are frozen in [MOVEMENT_EVALUATION.md](MOVEMENT_EVALUATION.md). Both outcomes were verified on 2025 and then evaluated under the frozen rules on January through November 2026.

The saved results are `reports/direction_2026_scores.csv`, `reports/direction_2026_paired_intervals.csv`, and `reports/direction_2026_coverage.csv`.

## 2026 movement size and large-move probability

The two reconstructed futures-only models fit the same 35,037 eligible 2023-2024 targets. The 2025 check scored 17,520 targets (1,503 large moves). The 2026 run scored all 16,032 target slots, including 719 large moves (4.48%). These models include flat targets.

| Metric | 2025 model | 2026 model | 2026 constant reference | 2026 difference (95% interval) |
| --- | ---: | ---: | ---: | ---: |
| MAE (percentage points) | 0.287396 | 0.230637 | 0.240201 | -0.009565 [-0.015438, -0.003708] |
| RMSE (percentage points) | 0.443083 | 0.348855 | 0.371012 | -0.022158 [-0.033860, -0.012655] |
| ROC AUC | 0.770904 | 0.783187 | 0.500000 | +0.283187 [+0.245962, +0.312325] |
| Brier score | 0.071506 | 0.040781 | 0.046821 | -0.006040 [-0.006957, -0.005172] |
| Log loss | 0.258599 | 0.167954 | 0.208959 | -0.041005 [-0.045862, -0.036016] |

Differences are model minus reference. All intervals used 10,000 paired 7-day block replicates. Reports are in `reports/movement_2025_scores.csv`, `reports/movement_2026_scores.csv`, and the matching coverage CSVs. The runner is `src/evaluate_movement_holdout.py`, with `--verify-2025` and `--open-2026-holdout` modes. The three frozen evaluations are complete. Use a new evaluation window for any future model selection followed by a holdout test.
