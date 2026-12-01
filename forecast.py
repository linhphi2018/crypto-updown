"""
Crypto directional-signal engine for traders.

Predicts P(next candle closes up) and turns it into long / flat / short positions.
Everything is evaluated with a walk-forward backtest (train on the past, test on the
next block, roll forward) with trading fees, against simple baselines and buy & hold.

Run from the command line:
    python forecast.py --product BTC-USD --timeframe 1h --days 365
    python forecast.py --demo            # synthetic data, no internet needed
"""
from __future__ import annotations

import argparse
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TIMEFRAMES = {"1h": 3600, "6h": 21600, "1d": 86400}
PERIODS_PER_YEAR = {3600: 24 * 365, 21600: 4 * 365, 86400: 365}
COINBASE_URL = "https://api.exchange.coinbase.com/products/{product}/candles"


# --------------------------------------------------------------------------- data
def fetch_coinbase(product: str = "BTC-USD", granularity: int = 3600, days: int = 365) -> pd.DataFrame:
    """Public Coinbase Exchange candles (no API key). Max 300 candles per request, so we page."""
    end = datetime.now(timezone.utc)
    cur = end - timedelta(days=days)
    step = timedelta(seconds=granularity * 300)
    rows, retries = [], 0
    while cur < end:
        nxt = min(cur + step, end)
        r = requests.get(
            COINBASE_URL.format(product=product),
            params={"granularity": granularity, "start": cur.isoformat(), "end": nxt.isoformat()},
            headers={"User-Agent": "crypto-signal-mvp"},
            timeout=20,
        )
        if r.status_code == 429 and retries < 5:  # rate limited: back off and retry
            retries += 1
            time.sleep(1.5 * retries)
            continue
        r.raise_for_status()
        rows.extend(r.json())
        cur, retries = nxt, 0
        time.sleep(0.15)
    if not rows:
        raise ValueError(f"No candles returned for {product}")
    df = pd.DataFrame(rows, columns=["time", "low", "high", "open", "close", "volume"])
    df = df.drop_duplicates("time").sort_values("time")
    df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
    df = df.set_index("time")[["open", "high", "low", "close", "volume"]].astype(float)
    # Drop the still-forming candle so we only ever use closed bars.
    if df.index[-1] + pd.Timedelta(seconds=granularity) > pd.Timestamp.now(tz="UTC"):
        df = df.iloc[:-1]
    return df


def load_csv(path_or_buffer) -> pd.DataFrame:
    """CSV with columns: time, open, high, low, close, volume."""
    df = pd.read_csv(path_or_buffer)
    df.columns = [c.strip().lower() for c in df.columns]
    df["time"] = pd.to_datetime(df["time"], utc=True)
    return df.set_index("time").sort_index()[["open", "high", "low", "close", "volume"]].astype(float)


def synthetic_data(n: int = 6000, granularity: int = 3600, seed: int = 7) -> pd.DataFrame:
    """Random-walk prices with volatility clustering, for offline testing only."""
    rng = np.random.default_rng(seed)
    vol = np.empty(n)
    vol[0] = 0.006
    for i in range(1, n):  # GARCH-like volatility
        vol[i] = np.sqrt(1e-6 + 0.08 * (rng.standard_normal() * vol[i - 1]) ** 2 + 0.9 * vol[i - 1] ** 2)
    rets = rng.standard_normal(n) * vol
    close = 40000 * np.exp(np.cumsum(rets))
    open_ = np.r_[close[0], close[:-1]]
    spread = np.abs(rng.standard_normal(n)) * vol * close
    idx = pd.date_range(end=pd.Timestamp.now(tz="UTC").floor("h"), periods=n, freq=pd.Timedelta(seconds=granularity))
    return pd.DataFrame(
        {"open": open_, "high": np.maximum(open_, close) + spread, "low": np.minimum(open_, close) - spread,
         "close": close, "volume": rng.lognormal(10, 0.5, n) * (1 + 50 * vol)},
        index=idx,
    )


# ----------------------------------------------------------------------- features
FNG_URL = "https://api.alternative.me/fng/"


def fetch_fear_greed() -> pd.Series | None:
    """Crypto Fear & Greed Index (0 = extreme fear, 100 = extreme greed), daily, free. None if unavailable."""
    try:
        r = requests.get(FNG_URL, params={"limit": 0, "format": "json"}, timeout=20)
        r.raise_for_status()
        d = pd.DataFrame(r.json()["data"])
        s = pd.Series(d["value"].astype(float).values,
                      index=pd.to_datetime(d["timestamp"].astype(int), unit="s", utc=True)).sort_index()
        return s[~s.index.duplicated()]
    except Exception:
        return None


def synthetic_fear_greed(index: pd.DatetimeIndex, seed: int = 3) -> pd.Series:
    days = pd.date_range(index[0].floor("D") - pd.Timedelta(days=2), index[-1].ceil("D"), freq="D")
    rng = np.random.default_rng(seed)
    return pd.Series(np.clip(50 + np.cumsum(rng.normal(0, 4, len(days))), 5, 95), index=days)


def make_features(df: pd.DataFrame, btc: pd.DataFrame | None = None,
                  fng: pd.Series | None = None) -> tuple[pd.DataFrame, pd.Series]:
    """Features use only information available at each bar's close. Target = next bar's log return.

    btc: Bitcoin candles on the same timeframe (adds 'what Bitcoin just did' clues for other coins)
    fng: daily Fear & Greed Index (shifted one day so we never use a value before it was published)
    """
    c = df["close"]
    logc = np.log(c)
    r = logc.diff()
    f = pd.DataFrame(index=df.index)
    for k in (1, 2, 3, 6, 12, 24):
        f[f"ret_{k}"] = logc.diff(k)
    for w in (12, 24, 72):
        f[f"vol_{w}"] = r.rolling(w).std()
    f["vol_ratio"] = f["vol_12"] / f["vol_72"]
    for w in (24, 72, 168):
        f[f"ma_dist_{w}"] = c / c.rolling(w).mean() - 1
    delta = c.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    f["rsi_14"] = 100 - 100 / (1 + gain / loss.replace(0, np.nan))
    lv = np.log1p(df["volume"])
    f["volume_z"] = (lv - lv.rolling(72).mean()) / lv.rolling(72).std()
    f["range"] = (df["high"] - df["low"]) / c
    f["close_pos"] = (c - df["low"]) / (df["high"] - df["low"]).replace(0, np.nan)
    f["hour"] = df.index.hour
    f["dow"] = df.index.dayofweek

    # Longer-term trend (momentum) in calendar days, whatever the timeframe.
    step = (df.index[1] - df.index[0]).total_seconds() if len(df) > 1 else 86400
    per_day = max(1, int(round(86400 / step)))
    for days in (7, 30, 60):
        f[f"trend_{days}d"] = logc.diff(days * per_day)
    ma60 = c.rolling(60 * per_day).mean()
    f["above_60d_avg"] = (c > ma60).astype(float).where(ma60.notna())

    # Bitcoin leads the market: give Ethereum / XRP the latest Bitcoin moves as clues.
    if btc is not None and not btc.empty:
        bl = np.log(btc["close"].reindex(df.index).ffill())
        for k in (1, 3, 7 * per_day):
            f[f"btc_ret_{k}"] = bl.diff(k)
        f["vs_btc_7d"] = f["trend_7d"] - bl.diff(7 * per_day)

    # Market mood: Fear & Greed Index, lagged one day (published once a day).
    if fng is not None and len(fng):
        g = fng.copy()
        g.index = g.index + pd.Timedelta(days=1)
        g = g.reindex(g.index.union(df.index)).ffill().reindex(df.index)
        f["fear_greed"] = g
        f["fear_greed_chg_7d"] = g - g.shift(7 * per_day)

    fwd = logc.shift(-1) - logc  # next-bar log return (NaN on the latest bar)
    return f, fwd


# ------------------------------------------------------------------------- models
def model_factories() -> dict:
    return {
        "Gradient boosting": lambda: HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.03, max_depth=3, min_samples_leaf=50, l2_regularization=1.0),
        "Logistic regression": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=500)),
    }


def momentum_baseline(feats: pd.DataFrame) -> pd.Series:
    """No-ML baseline: if the last 24 bars went up, assume up (p=0.6), else down (p=0.4)."""
    return pd.Series(np.where(feats["ret_24"] > 0, 0.6, 0.4), index=feats.index)


def _usable(feats: pd.DataFrame) -> pd.DataFrame:
    """Drop warm-up rows. Columns that are mostly empty (e.g. a data source that failed) are dropped first."""
    keep = feats.columns[feats.notna().mean() > 0.5]
    return feats[keep].dropna()


def walk_forward(feats: pd.DataFrame, fwd: pd.Series, train_bars: int, test_bars: int) -> pd.DataFrame:
    """Rolling-window walk-forward. Returns out-of-sample probabilities per model."""
    data = _usable(feats)
    labeled = data[fwd.reindex(data.index).notna()]
    y = (fwd[labeled.index] > 0).astype(int)
    if len(labeled) <= train_bars + test_bars:
        raise ValueError(f"Need more than {train_bars + test_bars} usable bars, have {len(labeled)}. "
                         "Fetch more history or shrink the training window.")
    out = pd.DataFrame(index=labeled.index)
    for name, make in model_factories().items():
        p = np.full(len(labeled), np.nan)
        for start in range(train_bars, len(labeled), test_bars):
            m = make()
            m.fit(labeled.iloc[start - train_bars:start], y.iloc[start - train_bars:start])
            stop = min(start + test_bars, len(labeled))
            p[start:stop] = m.predict_proba(labeled.iloc[start:stop])[:, 1]
        out[name] = p
    out["Momentum baseline"] = momentum_baseline(labeled)
    out = out.iloc[train_bars:]  # keep only the out-of-sample period
    out["y"] = y[out.index]
    out["fwd"] = fwd[out.index]
    return out


# ----------------------------------------------------------------------- backtest
def positions(prob: pd.Series, threshold: float, allow_short: bool) -> pd.Series:
    pos = pd.Series(0.0, index=prob.index)
    pos[prob > threshold] = 1.0
    if allow_short:
        pos[prob < 1 - threshold] = -1.0
    return pos


def backtest(pos: pd.Series, fwd: pd.Series, fee_bps: float) -> pd.Series:
    """Per-bar net simple returns. Fees charged on every change in position."""
    simple = np.expm1(fwd[pos.index])
    turnover = pos.diff().abs().fillna(pos.abs())
    return pos * simple - turnover * fee_bps / 1e4


def performance(net: pd.Series, pos: pd.Series, periods_per_year: int) -> dict:
    equity = (1 + net).cumprod()
    std = net.std()
    active = net[pos != 0]
    return {
        "Total return": equity.iloc[-1] - 1,
        "Sharpe (ann.)": (net.mean() / std * np.sqrt(periods_per_year)) if std > 0 else 0.0,
        "Max drawdown": (equity / equity.cummax() - 1).min(),
        "Trades": int((pos.diff().abs().fillna(pos.abs()) > 0).sum()),
        "Time in market": float((pos != 0).mean()),
        "Win rate (active bars)": float((active > 0).mean()) if len(active) else np.nan,
    }


def evaluate(oos: pd.DataFrame, granularity: int, threshold: float = 0.55,
             fee_bps: float = 10, allow_short: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (metrics table, equity curves)."""
    ppy = PERIODS_PER_YEAR.get(granularity, 365)
    rows, curves = {}, {}
    for name in [c for c in oos.columns if c not in ("y", "fwd")]:
        p = oos[name]
        pos = positions(p, threshold, allow_short)
        net = backtest(pos, oos["fwd"], fee_bps)
        perf = performance(net, pos, ppy)
        perf["Accuracy"] = accuracy_score(oos["y"], (p > 0.5).astype(int))
        perf["AUC"] = roc_auc_score(oos["y"], p) if p.nunique() > 1 else 0.5
        perf["Brier"] = brier_score_loss(oos["y"], p)
        rows[name] = perf
        curves[name] = (1 + net).cumprod()
    hold = pd.Series(1.0, index=oos.index)
    net = backtest(hold, oos["fwd"], fee_bps)
    perf = performance(net, hold, ppy)
    perf.update({"Accuracy": float(oos["y"].mean()), "AUC": np.nan, "Brier": np.nan})
    rows["Buy & hold"] = perf
    curves["Buy & hold"] = (1 + net).cumprod()
    return pd.DataFrame(rows).T, pd.DataFrame(curves)


def calibration(prob: pd.Series, y: pd.Series, bins: int = 5) -> pd.DataFrame:
    """When the model says X%, how often did price actually go up?"""
    q = pd.qcut(prob, bins, duplicates="drop")
    t = pd.DataFrame({"prob": prob, "y": y}).groupby(q, observed=True).agg(
        predicted=("prob", "mean"), actual_up_rate=("y", "mean"), bars=("y", "size"))
    t.index = t.index.astype(str)
    return t


def latest_signal(feats: pd.DataFrame, fwd: pd.Series, train_bars: int, threshold: float,
                  allow_short: bool, model_name: str = "Gradient boosting") -> dict:
    """Train on the most recent window and score the latest closed bar."""
    data = _usable(feats)
    labeled = data[fwd.reindex(data.index).notna()].iloc[-train_bars:]
    y = (fwd[labeled.index] > 0).astype(int)
    m = model_factories()[model_name]()
    m.fit(labeled, y)
    p = float(m.predict_proba(data.iloc[[-1]])[:, 1][0])
    action = "LONG" if p > threshold else ("SHORT" if allow_short and p < 1 - threshold else "FLAT")
    return {"bar_time": data.index[-1], "prob_up": p, "action": action, "model": model_name}


# ---------------------------------------------------------------------------- cli
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--product", default="BTC-USD")
    ap.add_argument("--timeframe", default="1h", choices=TIMEFRAMES)
    ap.add_argument("--days", type=int, default=365)
    ap.add_argument("--csv", help="Use your own OHLCV CSV instead of Coinbase")
    ap.add_argument("--demo", action="store_true", help="Synthetic data (offline test)")
    ap.add_argument("--train-bars", type=int, default=None)
    ap.add_argument("--test-bars", type=int, default=None)
    ap.add_argument("--threshold", type=float, default=0.55)
    ap.add_argument("--fee-bps", type=float, default=10)
    ap.add_argument("--short", action="store_true")
    a = ap.parse_args()

    g = TIMEFRAMES[a.timeframe]
    if a.demo:
        df = synthetic_data(granularity=g)
    elif a.csv:
        df = load_csv(a.csv)
    else:
        df = fetch_coinbase(a.product, g, a.days)
    train = a.train_bars or {3600: 24 * 90, 21600: 4 * 180, 86400: 365}[g]
    test = a.test_bars or {3600: 24 * 7, 21600: 4 * 14, 86400: 30}[g]

    feats, fwd = make_features(df)
    oos = walk_forward(feats, fwd, train, test)
    metrics, _ = evaluate(oos, g, a.threshold, a.fee_bps, a.short)
    pd.set_option("display.width", 160)
    print(f"\n{len(df)} bars loaded; out-of-sample test: {oos.index[0]} -> {oos.index[-1]} ({len(oos)} bars)\n")
    print(metrics.round(4).to_string())
    print("\nCalibration (gradient boosting):")
    print(calibration(oos["Gradient boosting"], oos["y"]).round(3).to_string())
    print("\nLatest signal:", latest_signal(feats, fwd, train, a.threshold, a.short))


if __name__ == "__main__":
    main()
