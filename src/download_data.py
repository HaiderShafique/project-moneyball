import io
from pathlib import Path

import pandas as pd
import requests

symbol = "WIFUSDT"
interval = "1m"
month = "2026-10"

url = (
    "https://data.binance.vision/data/futures/um/monthly/klines/"
    f"{symbol}/{interval}/{symbol}-{interval}-{month}.zip"
)

print(f"Downloading {symbol} data for {month}...")

response = requests.get(url, timeout=60)
response.raise_for_status()

columns = [
    "open_time", "open", "high", "low", "close", "volume",
    "close_time", "quote_volume", "trades",
    "taker_buy_volume", "taker_buy_quote_volume", "ignore"
]

df = pd.read_csv(
    io.BytesIO(response.content),
    compression="zip",
    header=None,
    names=columns
)

df["open_time"] = pd.to_numeric(df["open_time"], errors="coerce")
df = df.dropna(subset=["open_time"]).copy()
df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)

for column in columns[1:]:
    df[column] = pd.to_numeric(df[column], errors="raise")

duplicates = df["open_time"].duplicated().sum()

df = df.drop_duplicates(subset=["open_time"])
df = df.sort_values("open_time").reset_index(drop=True)

expected = pd.date_range(
    start="2026-10-01",
    end="2026-11-01",
    freq="1min",
    inclusive="left",
    tz="UTC"
)

missing = expected.difference(df["open_time"])

output = Path(f"data/raw/{symbol}_1m_2024_Q3.parquet")
output.parent.mkdir(parents=True, exist_ok=True)

df.to_parquet(output, index=False)

print(df.head())
print("\n--- DATA QUALITY REPORT ---")
print(f"Total candles: {len(df):,}")
print(f"Expected candles: {len(expected):,}")
print(f"Duplicate candles: {duplicates}")
print(f"Missing candles: {len(missing)}")
print(f"Start date: {df['open_time'].min()}")
print(f"End date: {df['open_time'].max()}")
print(f"Dataset saved: {output}")