# Project Moneyball

Project Moneyball tests whether historical Binance candle data can forecast SOL/USDT perpetual futures 30 minutes ahead. It asks three questions: how far will the price move, how likely is a move of at least 1%, and which way will it go?

The final historical test found the strongest signal in the probability of a large move. Movement-size estimates improved modestly over a constant forecast. Direction forecasts stayed close to chance.

## What I built

- Assembled monthly Binance SOL/USDT perpetual futures candles at 1-minute resolution from January 2023 through November 2026 and a matching 30-minute spot dataset.
- Aligned spot and futures by UTC candle close. Kept missing and incomplete candles visible so a return cannot silently span a gap.
- Used 2023–2024 for training, 2025 for validation, and January–November 2026 for final testing after locking the models and scoring rules.
- Compared futures-only direction forecasts with the same approach plus spot return, spot premium, and spot taker-buy share on identical rows.

## Final test results

| Forecast | January–November 2026 result | What it means |
| --- | --- | --- |
| Movement size | Mean absolute error of 0.2306 percentage points versus 0.2402 for a constant forecast | The model improved the average estimate modestly. |
| Probability of a move of at least 1% | ROC AUC of 0.7832. Brier score of 0.0408 versus 0.0468 for a constant probability | The model ranked big-move periods above quiet periods substantially better than chance and improved probability error. |
| Up or down | Futures-only ROC AUC of 0.5143. With spot features, 0.5154 | Direction rankings stayed close to chance. The measured benefit from spot was uncertain. |

The movement tests covered 16,032 observations, including 719 moves of at least 1%. Direction was scored on 15,777 non-flat observations. Forecast scores measure how well the models answered these questions. Trading profitability remains untested.

## What I would test next

1. **Turn the large-move forecast into a testable alert.** Choose a probability threshold using development data. Report how many alerts fired, what fraction were followed by a large move, and what fraction of actual large moves the alerts caught. Compare against a rolling volatility benchmark.
2. **Check whether predicted probabilities match observed frequencies.** If the model issues a 10% forecast many times, check how often a large move actually follows. Repeat this across different market conditions and report the uncertainty.
3. **Test direction as a separate question.** Compare a simple futures baseline against a small set of additional inputs, such as order-book imbalance or open interest, if timestamped data are available. Use only information available at forecast time.
4. **Use a fresh evaluation window for the next design.** The 2026 holdout has been scored. Freeze the new rules before testing on fresh data. If testing a trading strategy, specify entry and exit rules, include fees, spreads, slippage, and funding, and start with paper trading.

## Reproduce the research

The scripts use local monthly Parquet files from the [Binance public data archive](https://github.com/binance/binance-public-data). Supply 1-minute futures files under `data/raw/SOLUSDT/` named `SOLUSDT_1m_YYYY-MM.parquet`. The spot downloader writes to `data/raw/spot/SOLUSDT/` and reuses validated monthly files. The virtual environment and raw candle files are local.

- [Project status and experiment history](PROJECT_STATUS.md)
- [Directional evaluation protocol](DIRECTION_EVALUATION.md)
- [Movement evaluation protocol](MOVEMENT_EVALUATION.md)
- [Download the source code, notebooks, and score reports](project-moneyball-source.zip)
