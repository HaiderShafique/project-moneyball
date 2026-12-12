import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from download_spot_data import BAR, MONTHS, ROOT, spot_path, validate_spot

MINUTE = pd.Timedelta(minutes=1)
TICK = pd.Timedelta(milliseconds=1)
FUTURES_DIR = ROOT / "data/raw/SOLUSDT"
FUTURES_COLUMNS = ["close", "volume", "trades", "taker_buy_volume"]
BASELINE = [
    "return_pct", "absolute_return", "relative_volume", "relative_trades",
    "taker_buy_ratio", "volatility_2h", "volatility_24h",
]
SPOT = ["spot_return_pct", "spot_basis_pct", "spot_taker_buy_ratio"]


def futures_month(month):
    path = FUTURES_DIR / f"SOLUSDT_1m_{month}.parquet"
    raw = pd.read_parquet(path, columns=["open_time", "close_time", *FUTURES_COLUMNS])
    opens = pd.to_datetime(raw["open_time"], utc=True)
    closes = pd.to_datetime(raw["close_time"], unit="ms", utc=True) + TICK
    start = month.start_time.tz_localize("UTC")
    end = (month + 1).start_time.tz_localize("UTC")
    if (opens.duplicated().any() or not (opens.ge(start) & opens.lt(end)).all()
            or not opens.eq(opens.dt.floor("min")).all()):
        raise ValueError(f"{month}: duplicate or off-grid futures opens")

    valid = closes.eq(opens + MINUTE) & np.isfinite(raw[FUTURES_COLUMNS]).all(axis=1)
    valid &= raw["close"].gt(0)
    candles = raw.loc[valid, FUTURES_COLUMNS].set_index(closes[valid])
    candles = candles.sort_index()
    grouped = candles.resample(BAR, closed="right", label="right")
    bars = grouped.agg({
        "close": "last", "volume": "sum", "trades": "sum", "taker_buy_volume": "sum",
    })
    return bars.where(grouped.size().eq(30), axis=0)


def spot_month(month):
    raw, _ = validate_spot(pd.read_parquet(spot_path(month)), month)
    tick = pd.Timedelta(1, unit="us" if month.year >= 2025 else "ms")
    closes = raw["close_time"] + tick
    complete = closes.eq(raw["open_time"] + BAR)
    columns = ["close", "volume", "taker_buy_volume"]
    return raw.loc[complete, columns].set_index(closes[complete])


def make_features(futures, spot):
    result = pd.DataFrame(index=futures.index)
    returns = futures["close"].pct_change(fill_method=None) * 100
    result["return_pct"] = returns
    result["absolute_return"] = returns.abs()
    result["relative_volume"] = futures["volume"] / futures["volume"].shift(1).rolling(48).mean()
    result["relative_trades"] = futures["trades"] / futures["trades"].shift(1).rolling(48).mean()
    result["taker_buy_ratio"] = futures["taker_buy_volume"] / futures["volume"]
    result["volatility_2h"] = returns.rolling(4).std()
    result["volatility_24h"] = returns.rolling(48).std()
    result["spot_return_pct"] = spot["close"].pct_change(fill_method=None) * 100
    result["spot_basis_pct"] = (spot["close"] / futures["close"] - 1) * 100
    result["spot_taker_buy_ratio"] = spot["taker_buy_volume"] / spot["volume"]
    result["future_return"] = returns.shift(-1)
    return result.replace([np.inf, -np.inf], np.nan)


def evaluate(train, validation):
    y_train = train["future_return"].gt(0)
    y_validation = validation["future_return"].gt(0)
    large = validation["future_return"].abs().ge(1)
    rows = []
    for name, columns in (("futures_only", BASELINE), ("futures_plus_spot", BASELINE + SPOT)):
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        model.fit(train[columns], y_train)
        probability = model.predict_proba(validation[columns])[:, 1]
        for cohort, mask in (("all_nonflat", np.ones(len(validation), dtype=bool)),
                             ("realized_move_ge_1pct", large.to_numpy())):
            y, p = y_validation[mask], probability[mask]
            rows.append({
                "model": name,
                "cohort": cohort,
                "train_rows": len(train),
                "validation_rows": len(y),
                "validation_up_rows": int(y.sum()),
                "roc_auc": roc_auc_score(y, p),
                "brier_score": brier_score_loss(y, p),
                "log_loss": log_loss(y, p),
            })
    return pd.DataFrame(rows)


def main():
    # Index by the UTC end boundary of [open, close), normalizing the exchange's
    # inclusive final millisecond or microsecond. Split on target close time.
    start = MONTHS[0].start_time.tz_localize("UTC")
    end = (MONTHS[-1] + 1).start_time.tz_localize("UTC")
    cutoff = pd.Timestamp("2025-01-01", tz="UTC")
    grid = pd.date_range(start + BAR, end, freq=BAR)
    futures = pd.concat([futures_month(month) for month in MONTHS]).reindex(grid)
    spot = pd.concat([spot_month(month) for month in MONTHS]).reindex(grid)
    print(f"Grid rows: {len(grid)}")
    print(f"Missing or incomplete bars: futures={futures['close'].isna().sum()}, "
          f"spot={spot['close'].isna().sum()}")
    features = make_features(futures, spot)
    common = features.dropna()
    common = common.loc[common["future_return"].ne(0)]
    target_closes = common.index + BAR
    train = common.loc[target_closes <= cutoff]
    validation = common.loc[target_closes > cutoff]
    report = evaluate(train, validation)
    report.to_csv(ROOT / "reports/spot_direction_comparison.csv", index=False)
    print(report.to_string(index=False))


if __name__ == "__main__":
    main()
