import sys
import io
from pathlib import Path

import pandas as pd
import requests

symbol = sys.argv[1] if len(sys.argv) > 1 else "SOLUSDT"
interval = "1m"

root = Path(__file__).resolve().parent.parent
output_dir = root / "data" / "raw" / symbol
output_dir.mkdir(parents=True, exist_ok=True)

months = pd.period_range("2024-02", "2024-12", freq="M")

columns = [
    "open_time", "open", "high", "low", "close", "volume",
    "close_time", "quote_volume", "trades",
    "taker_buy_volume", "taker_buy_quote_volume", "ignore"
]

session = requests.Session()
summary = []

for month in months:
    output = output_dir / f"{symbol}_{interval}_{month}.parquet"

    if output.exists():
        df = pd.read_parquet(output)
        print(f"Already downloaded: {month}")
    else:
        url = (
            "https://data.binance.vision/data/futures/um/monthly/klines/"
            f"{symbol}/{interval}/{symbol}-{interval}-{month}.zip"
        )

        print(f"Downloading {symbol} - {month}...")

        response = session.get(url, timeout=120)
        response.raise_for_status()

        df = pd.read_csv(
            io.BytesIO(response.content),
            compression="zip",
            header=None,
            names=columns
        )

        if str(df.iloc[0]["open_time"]) == "open_time":
            df = df.iloc[1:].copy()

        for column in columns:
            df[column] = pd.to_numeric(df[column], errors="raise")

        df["open_time"] = pd.to_datetime(
            df["open_time"], unit="ms", utc=True
        )

    df = df.sort_values("open_time").reset_index(drop=True)

    expected = pd.date_range(
        start=month.start_time,
        end=(month + 1).start_time,
        freq="1min",
        inclusive="left",
        tz="UTC"
    )

    missing = len(expected.difference(df["open_time"]))
    duplicates = df["open_time"].duplicated().sum()
    unexpected = len(pd.DatetimeIndex(df["open_time"]).difference(expected))

    if missing or duplicates or unexpected or df.isna().any().any():
        raise ValueError(f"Data validation failed for {month}")

    if (df[["open", "high", "low", "close"]] <= 0).any().any():
        raise ValueError(f"Invalid prices for {month}")

    df.to_parquet(output, index=False)

    summary.append({
        "Month": str(month),
        "Candles": len(df),
        "Expected": len(expected),
        "Missing": missing,
        "Duplicates": duplicates,
        "Unexpected": unexpected
    })

    print(f"Validated: {len(df):,} candles")

report = pd.DataFrame(summary)

reports_dir = root / "reports"
reports_dir.mkdir(exist_ok=True)

report.to_csv(
    reports_dir / f"{symbol}_data_quality.csv",
    index=False
)

print("\n--- FINAL DATA QUALITY REPORT ---")
print(f"Months collected: {len(report)}")
print(f"Total candles: {report['Candles'].sum():,}")
print(f"Missing candles: {report['Missing'].sum()}")
print(f"Duplicate candles: {report['Duplicates'].sum()}")
print(f"Unexpected timestamps: {report['Unexpected'].sum()}")