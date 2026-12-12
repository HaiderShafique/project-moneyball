import argparse
import io
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util import Retry

SYMBOL = "SOLUSDT"
ROOT = Path(__file__).resolve().parent.parent
MONTHS = pd.period_range("2023-01", "2025-12", freq="M")
OUTPUT_DIR = ROOT / "data/raw/spot" / SYMBOL
COLUMNS = [
    "open_time", "open", "high", "low", "close", "volume", "close_time",
    "quote_volume", "trades", "taker_buy_volume", "taker_buy_quote_volume",
    "ignore",
]
BAR = pd.Timedelta(minutes=30)


def spot_path(month):
    return OUTPUT_DIR / f"{SYMBOL}_30m_{month}.parquet"


def validate_spot(frame, month):
    frame = frame.copy()
    unit = "us" if month.year >= 2025 else "ms"
    for column in ("open_time", "close_time"):
        frame[column] = pd.to_datetime(frame[column], unit=unit, utc=True)
    expected = pd.date_range(
        month.start_time, (month + 1).start_time, freq=BAR,
        inclusive="left", tz="UTC",
    )
    actual = pd.DatetimeIndex(frame["open_time"])
    if actual.has_duplicates or len(actual.difference(expected)):
        raise ValueError(f"{month}: duplicate or off-grid spot opens")
    close_boundary = frame["close_time"] + pd.Timedelta(1, unit=unit)
    if not (close_boundary.gt(frame["open_time"]) &
            close_boundary.le(frame["open_time"] + BAR)).all():
        raise ValueError(f"{month}: spot close outside its candle interval")
    values = frame[COLUMNS].drop(columns=["open_time", "close_time"])
    if frame.empty or not np.isfinite(values).all().all():
        raise ValueError(f"{month}: empty archive or nonfinite candle values")
    if (values[["open", "high", "low", "close"]] <= 0).any().any():
        raise ValueError(f"{month}: nonpositive spot prices")
    return frame.sort_values("open_time").reset_index(drop=True), expected.difference(actual)


def download(session, month):
    url = (
        "https://data.binance.vision/data/spot/monthly/klines/"
        f"{SYMBOL}/30m/{SYMBOL}-30m-{month}.zip"
    )
    response = session.get(url, timeout=(15, 60))
    response.raise_for_status()
    frame = pd.read_csv(io.BytesIO(response.content), compression="zip", header=None)
    frame.columns = COLUMNS
    if not frame.empty and frame.iloc[0]["open_time"] == "open_time":
        frame = frame.iloc[1:]
    return frame.apply(pd.to_numeric, errors="raise")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--include-2026", action="store_true",
                        help="Include January through November 2026")
    args = parser.parse_args()
    months = pd.period_range(MONTHS[0], "2026-11", freq="M") if args.include_2026 else MONTHS
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    issues = []
    with requests.Session() as session:
        retries = Retry(total=3, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504))
        session.mount("https://", HTTPAdapter(max_retries=retries))
        for month in months:
            path = spot_path(month)
            cached = path.exists()
            raw = pd.read_parquet(path) if cached else download(session, month)
            frame, missing = validate_spot(raw, month)
            if not cached:
                temporary = path.with_suffix(".parquet.tmp")
                frame.to_parquet(temporary, index=False)
                temporary.replace(path)
            print(f"{month}: {'reused' if cached else 'saved'} {len(frame)}; missing {len(missing)}",
                  flush=True)
            for timestamp in missing:
                print(f"  Missing open: {timestamp}", flush=True)
                issues.append((str(month), "missing", timestamp.isoformat(), ""))
            unit = "us" if month.year >= 2025 else "ms"
            partial = frame["close_time"] + pd.Timedelta(1, unit=unit) != frame["open_time"] + BAR
            for candle in frame.loc[partial, ["open_time", "close_time"]].itertuples(index=False):
                print(f"  Partial candle: {candle.open_time} to {candle.close_time}", flush=True)
                issues.append((str(month), "partial", candle.open_time.isoformat(),
                               candle.close_time.isoformat()))

    name = ("SOLUSDT_spot_data_quality_through_2026.csv" if args.include_2026
            else "SOLUSDT_spot_data_quality.csv")
    report = ROOT / "reports" / name
    report.parent.mkdir(exist_ok=True)
    pd.DataFrame(issues, columns=["month", "issue", "open_time_utc", "close_time_utc"]).to_csv(
        report, index=False,
    )


if __name__ == "__main__":
    main()
