"""
Public price data from Coinbase, Kraken, Binance and Binance.US (no API keys needed).

All candle functions return the same shape as forecast.fetch_coinbase:
DataFrame indexed by UTC time with columns open, high, low, close, volume, closed candles only.
"""
from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests

import forecast as fc

EXCHANGES = ["Coinbase", "Kraken", "Binance", "Binance.US"]

# Lowest-tier taker fee (market orders), checked Dec 2026. Users can change it.
FEES = {"Coinbase": 0.90, "Kraken": 0.80, "Binance": 0.10, "Binance.US": 0.02}
FEE_NOTES = {
    "Coinbase": "Coinbase Advanced, US, lowest tier: 0.50% maker / 0.90% taker",
    "Kraken": "Kraken Pro, tier 1: 0.40% maker / 0.80% taker",
    "Binance": "Binance regular user: 0.10% maker / 0.10% taker (not available to US residents)",
    "Binance.US": "Binance.US: 0% maker / 0.02% taker",
}
QUOTE = {"Coinbase": "USD", "Kraken": "USD", "Binance": "USDT", "Binance.US": "USD"}
# How far back each source can go (days) for each candle size
MAX_DAYS = {"Kraken": {"1h": 29, "6h": 29, "1d": 715}}
FEE_AS_OF = "Dec 2026"

UA = {"User-Agent": "strategy-checker"}
KRAKEN_BASE = {"BTC": "XBT", "DOGE": "XDG"}
BINANCE_URL = "https://data-api.binance.vision/api/v3"   # Binance's public market-data mirror (works from US servers)
BINANCE_US_URL = "https://api.binance.us/api/v3"


def coin_of(product: str) -> str:
    return product.upper().split("-")[0]


def _get(url, params=None):
    for attempt in range(4):
        r = requests.get(url, params=params, headers=UA, timeout=20)
        if r.status_code == 429 and attempt < 3:
            time.sleep(1.5 * (attempt + 1))
            continue
        if r.status_code == 451:
            raise ValueError("this exchange blocks requests from this server's location")
        r.raise_for_status()
        return r.json()


def _finish(df: pd.DataFrame, granularity: int) -> pd.DataFrame:
    df = df.drop_duplicates("time").sort_values("time")
    df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
    df = df.set_index("time")[["open", "high", "low", "close", "volume"]].astype(float)
    if len(df) and df.index[-1] + pd.Timedelta(seconds=granularity) > pd.Timestamp.now(tz="UTC"):
        df = df.iloc[:-1]                               # drop the still-forming candle
    if df.empty:
        raise ValueError("no prices returned")
    return df


# ------------------------------------------------------------------ Kraken
def parse_kraken(js: dict) -> pd.DataFrame:
    if js.get("error"):
        raise ValueError("; ".join(js["error"]))
    key = next(k for k in js["result"] if k != "last")
    rows = js["result"][key]   # [time, open, high, low, close, vwap, volume, count]
    return pd.DataFrame([[r[0], r[1], r[2], r[3], r[4], r[6]] for r in rows],
                        columns=["time", "open", "high", "low", "close", "volume"])


def fetch_kraken(product: str, granularity: int, days: int) -> pd.DataFrame:
    coin = coin_of(product)
    pair = KRAKEN_BASE.get(coin, coin) + "USD"
    interval = {3600: 60, 21600: 60, 86400: 1440}[granularity]   # Kraken has no 6h candles: build them from 1h
    since = int((datetime.now(timezone.utc) - timedelta(days=days)).timestamp())
    js = _get("https://api.kraken.com/0/public/OHLC", {"pair": pair, "interval": interval, "since": since})
    df = _finish(parse_kraken(js), interval * 60)
    if granularity == 21600:
        df = df.resample("6h", label="left", closed="left").agg(
            {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
        if len(df) and df.index[-1] + pd.Timedelta(hours=6) > pd.Timestamp.now(tz="UTC"):
            df = df.iloc[:-1]
    return df


# ------------------------------------------------------------------ Binance / Binance.US
def parse_binance(rows: list) -> pd.DataFrame:
    # [openTime(ms), open, high, low, close, volume, closeTime, ...]
    return pd.DataFrame([[r[0] // 1000, r[1], r[2], r[3], r[4], r[5]] for r in rows],
                        columns=["time", "open", "high", "low", "close", "volume"])


def fetch_binance(product: str, granularity: int, days: int, us: bool = False) -> pd.DataFrame:
    coin = coin_of(product)
    symbol = coin + ("USD" if us else "USDT")
    base = BINANCE_US_URL if us else BINANCE_URL
    interval = {3600: "1h", 21600: "6h", 86400: "1d"}[granularity]
    start = int((datetime.now(timezone.utc) - timedelta(days=days)).timestamp() * 1000)
    rows = []
    while True:
        batch = _get(f"{base}/klines", {"symbol": symbol, "interval": interval, "startTime": start, "limit": 1000})
        if isinstance(batch, dict):                     # error object, e.g. unknown symbol
            raise ValueError(batch.get("msg", "unknown error"))
        rows.extend(batch)
        if len(batch) < 1000:
            break
        start = batch[-1][0] + granularity * 1000
        time.sleep(0.1)
    if not rows:
        raise ValueError(f"{symbol} isn't traded there")
    return _finish(parse_binance(rows), granularity)


# ------------------------------------------------------------------ one entry point
def fetch_candles(exchange: str, product: str, granularity: int, days: int) -> pd.DataFrame:
    try:
        if exchange == "Coinbase":
            return fc.fetch_coinbase(product, granularity, days)
        if exchange == "Kraken":
            return fetch_kraken(product, granularity, days)
        if exchange == "Binance":
            return fetch_binance(product, granularity, days)
        if exchange == "Binance.US":
            return fetch_binance(product, granularity, days, us=True)
    except requests.HTTPError as e:
        code = e.response.status_code if e.response is not None else "?"
        raise ValueError(f"{exchange}: {coin_of(product)} not found or the exchange is unavailable (error {code})") from None
    except ValueError as e:
        raise ValueError(f"{exchange}: {e}") from None
    raise ValueError(f"Unknown exchange: {exchange}")


def spot_price(exchange: str, coin: str) -> float:
    """Latest traded price."""
    coin = coin.upper()
    if exchange == "Coinbase":
        return float(_get(f"https://api.exchange.coinbase.com/products/{coin}-USD/ticker")["price"])
    if exchange == "Kraken":
        js = _get("https://api.kraken.com/0/public/Ticker", {"pair": KRAKEN_BASE.get(coin, coin) + "USD"})
        if js.get("error"):
            raise ValueError("; ".join(js["error"]))
        return float(next(iter(js["result"].values()))["c"][0])
    if exchange in ("Binance", "Binance.US"):
        us = exchange == "Binance.US"
        js = _get(f"{BINANCE_US_URL if us else BINANCE_URL}/ticker/price", {"symbol": coin + ("USD" if us else "USDT")})
        if "price" not in js:
            raise ValueError(js.get("msg", "not traded there"))
        return float(js["price"])
    raise ValueError(f"Unknown exchange: {exchange}")
