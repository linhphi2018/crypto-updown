"""
Crypto tax report: profit/loss on every sale, for your accountant or tax software.

Upload transaction-history CSVs from Coinbase, Kraken, Binance / Binance.US (or our simple template).
We rebuild your tax lots, match each sale to the coins it came from (FIFO, HIFO or LIFO),
and give you a Form 8949-style CSV with short-term and long-term gains, plus staking/reward income
and the cost basis of what you still hold.

Educational tool, not tax advice. Files are processed in memory and not saved.
"""
from __future__ import annotations

import io
import re
from pathlib import Path
from dataclasses import dataclass, field

import numpy as np
from datetime import datetime
import pandas as pd
import streamlit as st

import exchanges as ex
import attribution

CASH = {"USD", "USDC", "USDT", "BUSD", "DAI", "PYUSD", "FDUSD", "USDP", "GUSD", "TUSD", "ZUSD"}
FIAT_OTHER = {"EUR", "GBP", "CAD", "AUD", "JPY", "CHF", "SGD", "ZEUR", "ZGBP", "ZCAD", "ZAUD", "ZJPY", "ZCHF"}
METHODS = {"FIFO (first in, first out)": "FIFO", "HIFO (highest cost first)": "HIFO",
           "LIFO (last in, first out)": "LIFO"}
EPS = 1e-10
COVERED_FROM = pd.Timestamp("2026-01-01", tz="UTC")
DISCLAIMER = ("Educational tool, not tax advice. Check the numbers with a tax professional before you file. "
              "Your files are processed in memory and are not saved.")


# ================================================================ normalized events
@dataclass
class Event:
    time: pd.Timestamp
    kind: str            # buy | sell | income | in | out
    asset: str
    qty: float
    usd: float = np.nan  # buy: total cost incl. fees; sell: proceeds after fees; income: value received
    account: str = ""
    note: str = ""
    order: int = 0       # tie-break inside the same timestamp (acquire before dispose)
    form: str = "8949"   # kind "pnl" only: "8949" margin/perp gain or loss, "6781" Section 1256 (regulated futures)


@dataclass
class Parsed:
    events: list[Event] = field(default_factory=list)
    skipped: dict[str, int] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    source: str = ""
    legs: list | None = None          # wallet exports: raw coin movements, joined across files by wallet_events()
    addr_count: dict = field(default_factory=dict)
    flags: dict = field(default_factory=dict)

    def skip(self, what: str):
        self.skipped[what] = self.skipped.get(what, 0) + 1


def norm_asset(a) -> str:
    a = str(a).strip().upper()
    a = re.sub(r"\.(S|F|M|B|P|HOLD|E)$", "", a)          # Kraken staking/earn variants (ETH2.S, DOT.F) and bridged (USDC.e)
    kraken = {"XXBT": "BTC", "XBT": "BTC", "XBT.M": "BTC", "XXDG": "DOGE", "XDG": "DOGE", "XETH": "ETH",
              "XXRP": "XRP", "XLTC": "LTC", "XXLM": "XLM", "XETC": "ETC", "XZEC": "ZEC", "XXMR": "XMR",
              "XREP": "REP", "XMLN": "MLN", "ZUSD": "USD", "ZEUR": "EUR", "ZGBP": "GBP", "ZCAD": "CAD",
              "ZJPY": "JPY", "ZAUD": "AUD", "ETH2": "ETH"}
    return kraken.get(a) or BRIDGED.get(a) or a


# the same coin under a bridge's name (moving it between chains is a transfer, not a sale)
BRIDGED = {"USDBC": "USDC", "AXLUSDC": "USDC", "BTCB": "BTC", "WETH": "ETH", "BTC.B": "BTC"}


def money(x) -> float:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return np.nan
    s = re.sub(r"[$€£¥,\u00a0]|USD|EUR|GBP|CAD|AUD|SGD", "", str(x)).strip()
    if s in ("", "-", "nan", "None"):
        return np.nan
    neg = s.startswith("(") and s.endswith(")")
    s = s.strip("()")
    try:
        v = float(s)
    except ValueError:
        return np.nan
    return -v if neg else v


def to_time(x) -> pd.Timestamp:
    s = str(x).replace(" UTC", "").replace("UTC", "").strip()
    try:                                     # fast path for ISO-style dates (most exports); 50x faster than to_datetime
        d = datetime.fromisoformat(s[:-1] + "+00:00" if s.endswith("Z") else s)
        t = pd.Timestamp(d)
        return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
    except (ValueError, TypeError):
        pass
    return pd.to_datetime(s, utc=True, errors="coerce")


# ================================================================ USD prices for crypto-to-crypto
@st.cache_data(ttl=6 * 3600, show_spinner=False)
def daily_usd(coin: str, days: int) -> pd.Series:
    """Daily close in USD for a coin (Coinbase, then Binance USDT, then Kraken)."""
    for exch in ("Coinbase", "Binance", "Kraken"):
        try:
            df = ex.fetch_candles(exch, f"{coin}-USD", 86400, min(days, 3000))
            if len(df):
                return df["close"]
        except Exception:
            continue
    return pd.Series(dtype=float)


def usd_value(coin: str, qty: float, when: pd.Timestamp, earliest: pd.Timestamp) -> float:
    coin = norm_asset(coin)
    if coin in CASH:
        return qty
    days = int((pd.Timestamp.now(tz="UTC") - earliest).days) + 5
    s = daily_usd(coin, max(days, 30))
    if s.empty:
        return np.nan
    s = s[s.index <= when.floor("D") + pd.Timedelta(days=1)]
    return float(s.iloc[-1]) * qty if len(s) else np.nan


# ================================================================ parsers
def read_any(file_bytes: bytes) -> list[list[str]]:
    text = file_bytes.decode("utf-8-sig", errors="replace")
    import csv
    return [r for r in csv.reader(io.StringIO(text))]


def frame_from(rows: list[list[str]], must: set[str]) -> pd.DataFrame | None:
    """Find the header row (exports often have a few lines of preamble) and build a DataFrame."""
    for i, r in enumerate(rows[:40]):
        cols = {c.strip().lower() for c in r}
        if must <= cols:
            hdr = [c.strip() for c in r]
            body = [x + [""] * (len(hdr) - len(x)) for x in rows[i + 1:] if any(c.strip() for c in x)]
            return pd.DataFrame([x[:len(hdr)] for x in body], columns=hdr)
    return None


def col(df: pd.DataFrame, *names) -> str | None:
    low = {c.lower(): c for c in df.columns}
    for n in names:
        if n.lower() in low:
            return low[n.lower()]
    for n in names:                                   # loose match
        for lc, c in low.items():
            if n.lower() in lc:
                return c
    return None


def parse_template(df: pd.DataFrame, account: str) -> Parsed:
    p = Parsed(source="Template")
    c_t, c_ty, c_a, c_q = col(df, "date", "time"), col(df, "type"), col(df, "asset", "coin"), col(df, "quantity", "amount")
    c_u, c_f, c_acc = col(df, "total_usd", "usd"), col(df, "fee_usd", "fee"), col(df, "account", "exchange")
    low = {c.strip().lower(): c for c in df.columns}
    c_ta, c_tq = low.get("to_asset"), low.get("to_quantity")
    earliest = None
    for r in df.to_dict("records"):
        t, ty = to_time(r[c_t]), str(r[c_ty]).strip().lower()
        a, q = norm_asset(r[c_a]), abs(money(r[c_q]))
        usd, fee = money(r[c_u]) if c_u else np.nan, money(r[c_f]) if c_f else 0.0
        fee = 0.0 if np.isnan(fee) else fee
        acc = str(r[c_acc]).strip() if c_acc and str(r[c_acc]).strip() else account
        if ty in ("margin", "margin_pnl", "perp", "perpetual", "futures", "future", "futures_pnl"):
            # realized profit (+) or loss (-) in total_usd, fees already taken off
            if pd.isna(t) or np.isnan(usd):
                p.skip("margin/futures row without date or total_usd")
                continue
            f1256 = ty.startswith("future")
            label = "Regulated futures" if f1256 else "Perpetual futures" if ty.startswith("perp") else "Margin trading"
            p.events.append(Event(t, "pnl", "", 0.0, usd - fee, acc, f"{label} P&L" + (f" ({a})" if a else ""),
                                  form="6781" if f1256 else "8949"))
            continue
        if ty in ("swap", "trade", "convert", "exchange"):      # DeFi or any coin-for-coin trade
            ta = norm_asset(r[c_ta]) if c_ta else ""
            tq = abs(money(r[c_tq])) if c_tq else np.nan
            if pd.isna(t) or np.isnan(q) or not ta or np.isnan(tq):
                p.skip("swap without date, quantity, to_asset or to_quantity")
                continue
            if earliest is None:
                earliest = df[c_t].map(to_time).min()
            gave = usd if not np.isnan(usd) else q if a in CASH else tq if ta in CASH else usd_value(a, q, t, earliest)
            if a not in CASH:
                p.events.append(Event(t, "sell", a, q, gave - fee, acc, f"swap to {ta}"))
            if ta not in CASH:
                p.events.append(Event(t, "buy", ta, tq, gave + fee if a in CASH else gave, acc, f"swap from {a}", order=-1))
            continue
        if pd.isna(t) or np.isnan(q) or a in CASH:
            p.skip("row without date/quantity, or a cash row")
            continue
        if ty in ("buy", "purchase"):
            p.events.append(Event(t, "buy", a, q, (usd if not np.isnan(usd) else np.nan) + fee, acc))
        elif ty in ("sell", "sale", "spend"):
            p.events.append(Event(t, "sell", a, q, (usd if not np.isnan(usd) else np.nan) - fee, acc))
        elif ty in ("income", "reward", "staking", "interest", "airdrop", "mining"):
            p.events.append(Event(t, "income", a, q, usd, acc, ty))
        elif ty in ("send", "withdrawal", "transfer out", "out"):
            p.events.append(Event(t, "out", a, q, account=acc))
        elif ty in ("receive", "deposit", "transfer in", "in"):
            p.events.append(Event(t, "in", a, q, account=acc))
        else:
            p.skip(f"type '{ty}'")
    return p


CB_BUY = {"buy", "advanced trade buy", "advance trade buy", "recurring buy"}
CB_SELL = {"sell", "advanced trade sell", "advance trade sell"}
CB_INCOME = {"rewards income", "staking income", "learning reward", "coinbase earn", "inflation reward",
             "interest", "reward", "income", "airdrop", "incentives rewards payout", "subscription rebates (24 hours)"}
CB_OUT = {"send", "withdrawal", "withdraw"}
CB_IN = {"receive", "deposit"}
CB_IGNORE = {"retail staking transfer", "retail unstaking transfer", "retail eth2 deprecation", "pro withdrawal",
             "pro deposit", "exchange deposit", "exchange withdrawal", "staking transfer", "unstaking transfer"}


def parse_coinbase(df: pd.DataFrame, account: str) -> Parsed:
    p = Parsed(source="Coinbase")
    c_t, c_ty, c_a = col(df, "Timestamp"), col(df, "Transaction Type"), col(df, "Asset")
    c_q = col(df, "Quantity Transacted")
    c_cur = col(df, "Price Currency", "Spot Price Currency")
    c_px = col(df, "Price at Transaction", "Spot Price at Transaction")
    c_sub, c_tot = col(df, "Subtotal"), col(df, "Total (inclusive of fees and/or spread)", "Total")
    c_fee, c_notes = col(df, "Fees and/or Spread", "Fees"), col(df, "Notes")
    for r in df.to_dict("records"):
        t, ty, a = to_time(r[c_t]), str(r[c_ty]).strip().lower(), norm_asset(r[c_a])
        q = abs(money(r[c_q]))
        cur = str(r[c_cur]).strip().upper() if c_cur else "USD"
        px, sub, tot = money(r[c_px]) if c_px else np.nan, money(r[c_sub]) if c_sub else np.nan, money(r[c_tot]) if c_tot else np.nan
        fee = money(r[c_fee]) if c_fee else np.nan
        sub, tot, fee = abs(sub) if not np.isnan(sub) else sub, abs(tot) if not np.isnan(tot) else tot, \
            (abs(fee) if not np.isnan(fee) else 0.0)
        if pd.isna(t) or np.isnan(q):
            p.skip("row without date or quantity")
            continue
        if (a in CASH or a in FIAT_OTHER) and ty not in ("convert",):
            p.skip("cash deposit/withdrawal (not taxable)")
            continue
        value = sub if not np.isnan(sub) else (px * q if not np.isnan(px) else np.nan)
        # Rows priced in EUR, GBP, CAD...: the IRS wants US dollars, so value at the coin's USD price that day;
        # amounts in that currency are turned into coins at the row's own price.
        fiat = cur not in ("USD", "", "NAN")
        per_coin = px if not np.isnan(px) and px > 0 else (value / q if not np.isnan(value) and value > 0 and q > 0 else np.nan)

        def amt(x, coin=a):
            if not fiat:
                return x
            coins = q if np.isnan(per_coin) or np.isnan(x) else x / per_coin
            return usd_value(coin, coins, t, t)
        if ty in CB_BUY:
            cost = tot if not np.isnan(tot) else value + fee
            p.events.append(Event(t, "buy", a, q, amt(cost), account, f"bought with {cur}" if fiat else ""))
        elif ty in CB_SELL:
            proceeds = tot if not np.isnan(tot) else value - fee
            if not np.isnan(tot) and not np.isnan(sub) and tot > sub:   # some exports show gross total for sells
                proceeds = sub - fee
            p.events.append(Event(t, "sell", a, q, amt(proceeds), account, f"sold for {cur}" if fiat else ""))
        elif ty == "convert":
            m = re.search(r"converted\s+([\d.,]+)\s+(\w+)\s+to\s+([\d.,]+)\s+(\w+)", str(r[c_notes] if c_notes else ""), re.I)
            if not m:
                p.skip("convert without readable notes")
                continue
            q1, a1, q2, a2 = money(m.group(1)), norm_asset(m.group(2)), money(m.group(3)), norm_asset(m.group(4))
            gross = value if not np.isnan(value) else tot
            if fiat:
                share = (gross - fee) / gross if not np.isnan(gross) and gross > 0 else 1.0
                cv = usd_value(a1, q1 * share, t, t)
            else:
                cv = gross - fee
            if a1 not in CASH:
                p.events.append(Event(t, "sell", a1, q1, cv, account, f"convert to {a2}"))
            if a2 not in CASH:
                p.events.append(Event(t, "buy", a2, q2, cv, account, f"convert from {a1}", order=-1))
        elif ty in CB_INCOME or "reward" in ty or "income" in ty:
            p.events.append(Event(t, "income", a, q, usd_value(a, q, t, t) if fiat else value, account, str(r[c_ty]).strip()))
        elif ty in CB_OUT:
            p.events.append(Event(t, "out", a, q, account=account))
            if fee > 0 and not np.isnan(per_coin) and per_coin > 0:   # network fee on a send: a small taxable sale
                p.events.append(Event(t, "sell", a, fee / per_coin, amt(fee), account, "network fee", order=1))
        elif ty in CB_IN:
            p.events.append(Event(t, "in", a, q, account=account))
        elif ty in CB_IGNORE:
            p.skip("internal Coinbase move (not taxable)")
        else:
            p.skip(f"type '{r[c_ty]}'")
    return p


def parse_kraken(df: pd.DataFrame, account: str) -> Parsed:
    p = Parsed(source="Kraken")
    df = df.copy()
    df["_t"] = df[col(df, "time")].map(to_time)
    df["_a"] = df[col(df, "asset")].map(norm_asset)
    df["_amt"] = df[col(df, "amount")].map(money)
    df["_fee"] = df[col(df, "fee")].map(money).fillna(0.0)
    c_ty, c_sub, c_ref = col(df, "type"), col(df, "subtype"), col(df, "refid")
    df["_ty"] = df[c_ty].str.strip().str.lower()
    df["_sub"] = df[c_sub].fillna("").str.strip().str.lower() if c_sub else ""
    earliest = df["_t"].min()
    for ref, g in df.groupby(df[c_ref]):
        tys = set(g["_ty"])
        t = g["_t"].min()
        if tys & {"margin", "rollover"}:
            # "margin" = realized profit/loss of a margin position, "rollover" = the charge for keeping it open
            for _, r in g.iterrows():
                if r["_ty"] not in ("margin", "rollover"):
                    continue
                a, net = r["_a"], r["_amt"] - r["_fee"]
                if not net:
                    continue
                if a in CASH:
                    p.events.append(Event(r["_t"], "pnl", "", 0.0, net, account, "Kraken margin P&L"))
                elif a in FIAT_OTHER:
                    p.skip("margin result paid in a non-USD currency (add it with the template)")
                else:          # paid in a coin: gain/loss at its value, and the coins arrive or leave
                    v = usd_value(a, net, r["_t"], earliest)
                    p.events.append(Event(r["_t"], "pnl", "", 0.0, v, account, f"Kraken margin P&L ({a})"))
                    if net > 0:
                        p.events.append(Event(r["_t"], "buy", a, net, v, account, "margin profit received", order=-1))
                    else:
                        p.events.append(Event(r["_t"], "sell", a, -net, -v, account, "margin loss paid", order=1))
            continue
        if tys & {"trade", "spend", "receive", "settled"}:
            given = g[g["_amt"] < 0]
            got = g[g["_amt"] > 0]
            if given.empty or got.empty:
                p.skip("trade with only one side")
                continue
            ga, gq, gfee = given["_a"].iloc[0], -given["_amt"].sum(), given["_fee"].sum()
            ra, rq, rfee = got["_a"].iloc[0], got["_amt"].sum(), got["_fee"].sum()
            fg, fr = ga in FIAT_OTHER, ra in FIAT_OTHER
            if (fg or ga in CASH) and (fr or ra in CASH):
                p.skip("currency exchange (not crypto)")
                continue
            if fg:     # bought a coin with EUR/GBP...: value at the coin's USD price, plus the fee share
                v = usd_value(ra, rq * ((gq + gfee) / gq if gq > 0 else 1.0), t, earliest)
                p.events.append(Event(t, "buy", ra, rq - rfee, v, account, f"bought with {ga}"))
                continue
            if fr:     # sold a coin for EUR/GBP...: value at the coin's USD price, minus the fee share
                v = usd_value(ga, gq * ((rq - rfee) / rq if rq > 0 else 1.0), t, earliest)
                p.events.append(Event(t, "sell", ga, gq + gfee, v, account, f"sold for {ra}"))
                continue
            if ga in CASH and ra not in CASH:          # buy crypto with USD
                p.events.append(Event(t, "buy", ra, rq - rfee, gq + gfee, account))
            elif ra in CASH and ga not in CASH:        # sell crypto for USD
                p.events.append(Event(t, "sell", ga, gq + gfee, rq - rfee, account))
            elif ga not in CASH and ra not in CASH:    # crypto to crypto: value at market price
                val = usd_value(ga, gq, t, earliest)
                p.events.append(Event(t, "sell", ga, gq + gfee, val, account, f"trade to {ra}"))
                p.events.append(Event(t, "buy", ra, rq - rfee, val, account, f"trade from {ga}", order=-1))
                if np.isnan(val):
                    p.warnings.append(f"No USD price found for {ga} on {t:%Y-%m-%d}; that trade has no value.")
            continue
        for _, r in g.iterrows():
            a, amt, fee, ty, sub = r["_a"], r["_amt"], r["_fee"], r["_ty"], r["_sub"]
            if a in CASH or a in FIAT_OTHER:
                p.skip("cash deposit/withdrawal (not taxable)")
            elif (ty == "staking" and amt > 0) or (ty == "earn" and sub == "reward") or ty in ("reward", "airdrop", "dividend"):
                q = amt - fee
                p.events.append(Event(r["_t"], "income", a, q, usd_value(a, q, r["_t"], earliest), account, "Kraken reward"))
            elif ty == "withdrawal":
                p.events.append(Event(r["_t"], "out", a, abs(amt), account=account))
                if fee > 0:      # network fee: those coins are spent, a small taxable sale
                    p.events.append(Event(r["_t"], "sell", a, fee, usd_value(a, fee, r["_t"], earliest), account, "network fee", order=1))
            elif ty == "deposit":
                p.events.append(Event(r["_t"], "in", a, amt - fee, account=account))
            elif ty in ("transfer", "earn", "staking"):
                p.skip("move between Kraken wallets (not taxable)")
            else:
                p.skip(f"type '{ty}'")
    return p


def split_amount(s) -> tuple[float, str]:
    m = re.match(r"\s*([-+]?[\d.,]+(?:[eE][-+]?\d+)?)\s*([A-Za-z][A-Za-z0-9]*)\s*$", str(s))
    if not m:
        return np.nan, ""
    return money(m.group(1)), norm_asset(m.group(2))


QUOTES = ["USDT", "USDC", "BUSD", "FDUSD", "TUSD", "USD", "BTC", "ETH", "BNB", "EUR"]


def parse_binance(df: pd.DataFrame, account: str) -> Parsed:
    p = Parsed(source=account)
    c_t = col(df, "Date(UTC)", "Date", "Time")
    c_pair, c_side = col(df, "Pair", "Market"), col(df, "Side", "Type")
    c_exec, c_amt, c_fee, c_fee_coin = col(df, "Executed"), col(df, "Amount"), col(df, "Fee"), col(df, "Fee Coin")
    c_total = col(df, "Total")
    times = df[c_t].map(to_time)
    earliest = times.min()
    for (_, r), t in zip(df.iterrows(), times):
        side = str(r[c_side]).strip().upper()
        pair = str(r[c_pair]).strip().upper().replace("-", "").replace("/", "")
        if c_exec:                                   # newer format: "0.01BTC", "300.5USDT", "0.00001BNB"
            bq, base = split_amount(r[c_exec])
            qq, quote = split_amount(r[c_amt])
            fq, fa = split_amount(r[c_fee])
        else:                                        # older format: Market BTCUSDT, Amount, Total, Fee, Fee Coin
            quote = next((q for q in QUOTES if pair.endswith(q) and len(pair) > len(q)), "")
            base = pair[: -len(quote)] if quote else ""
            bq, qq = money(r[c_amt]), money(r[c_total])
            fq, fa = money(r[c_fee]), norm_asset(r[c_fee_coin]) if c_fee_coin else ""
        if pd.isna(t) or not base or np.isnan(bq) or np.isnan(qq) or side not in ("BUY", "SELL"):
            p.skip("row that isn't a filled buy or sell")
            continue
        fq = 0.0 if np.isnan(fq) else fq
        if quote in FIAT_OTHER:      # EUR/GBP... pair: value at the coin's USD price; fee in that currency -> coins
            fc = bq * fq / qq if fa == quote and qq > 0 else 0.0
            third = 0.0
            if fq and fa and fa not in (base, quote) and fa not in FIAT_OTHER:
                third = usd_value(fa, fq, t, earliest)
                third = 0.0 if np.isnan(third) else third
                if fa not in CASH:
                    p.events.append(Event(t, "sell", fa, fq, third, account, "trading fee"))
            if side == "BUY":
                p.events.append(Event(t, "buy", base, bq - (fq if fa == base else 0.0),
                                      usd_value(base, bq + fc, t, earliest) + third, account, f"bought with {quote}"))
            else:
                p.events.append(Event(t, "sell", base, bq + (fq if fa == base else 0.0),
                                      usd_value(base, bq - fc, t, earliest) - third, account, f"sold for {quote}"))
            continue
        quote_usd = qq if quote in CASH else usd_value(quote, qq, t, earliest)
        fee_usd = 0.0
        if fq and fa and fa not in (base, quote):    # fee paid in a third coin (BNB): that coin is spent too
            fee_usd = usd_value(fa, fq, t, earliest)
            fee_usd = 0.0 if np.isnan(fee_usd) else fee_usd
            if fa not in CASH:
                p.events.append(Event(t, "sell", fa, fq, fee_usd, account, "trading fee"))
        if side == "BUY":
            q_got = bq - (fq if fa == base else 0.0)
            cost = quote_usd + (quote_usd / qq * fq if fa == quote and qq else 0.0) + fee_usd
            p.events.append(Event(t, "buy", base, q_got, cost, account, order=-1))
            if quote not in CASH:
                p.events.append(Event(t, "sell", quote, qq, quote_usd, account, f"traded for {base}"))
        else:
            proceeds = quote_usd - (quote_usd / qq * fq if fa == quote and qq else 0.0) - fee_usd
            q_given = bq + (fq if fa == base else 0.0)
            p.events.append(Event(t, "sell", base, q_given, proceeds, account))
            if quote not in CASH:
                p.events.append(Event(t, "buy", quote, qq - (fq if fa == quote else 0.0), proceeds, account,
                                      f"from {base}", order=-1))
        if quote not in CASH and np.isnan(quote_usd):
            p.warnings.append(f"No USD price found for {quote} on {t:%Y-%m-%d}.")
    return p


# ---------------------------------------------------------------- Crypto.com App
CDC_BUY = {"crypto_purchase", "viban_purchase", "recurring_buy_order", "van_purchase"}
CDC_SELL = {"crypto_viban_exchange", "crypto_to_van_sell_order", "card_top_up", "crypto_payment", "crypto_viban"}
CDC_OUT = {"crypto_withdrawal", "crypto_to_exchange_transfer"}
CDC_IN = {"crypto_deposit", "exchange_to_crypto_transfer"}
CDC_IGNORE = {"crypto_earn_program_created", "crypto_earn_program_withdrawn", "lockup_lock", "lockup_unlock", "lockup_upgrade",
              "supercharger_deposit", "supercharger_withdrawal", "dynamic_coin_swap_bonus_exchange_deposit",
              "crypto_wallet_swap_debited", "crypto_wallet_swap_credited"}
CDC_INCOME = re.compile(r"reward|cashback|interest|bonus|reimbursement|airdrop|credited|stak|rebate|gift|referral")


def parse_cryptocom(df: pd.DataFrame, account: str) -> Parsed:
    p = Parsed(source="Crypto.com")
    c_t, c_k, c_d = col(df, "Timestamp (UTC)"), col(df, "Transaction Kind"), col(df, "Transaction Description")
    c_c, c_a, c_tc, c_ta = col(df, "Currency"), col(df, "Amount"), col(df, "To Currency"), col(df, "To Amount")
    c_nu, c_nc, c_n = col(df, "Native Amount (in USD)"), col(df, "Native Currency"), col(df, "Native Amount")
    for r in df.to_dict("records"):
        t, kind = to_time(r[c_t]), str(r[c_k]).strip().lower()
        cur, amt = norm_asset(r[c_c]), money(r[c_a])
        to = norm_asset(r[c_tc]) if c_tc and str(r[c_tc]).strip() else ""
        to_amt = money(r[c_ta]) if c_ta else np.nan
        usd = abs(money(r[c_nu])) if c_nu else np.nan
        if np.isnan(usd) and c_n and str(r[c_nc]).strip().upper() == "USD":
            usd = abs(money(r[c_n]))
        if pd.isna(t) or (np.isnan(amt) and np.isnan(to_amt)):
            p.skip("row without date or amount")
            continue
        if kind in CDC_IGNORE:
            p.skip("internal Crypto.com move (not taxable)")
            continue
        if kind in CDC_BUY:
            coin, q = (to, abs(to_amt)) if to and to not in CASH else (cur, abs(amt))
            if coin in CASH:
                p.skip("cash row")
                continue
            p.events.append(Event(t, "buy", coin, q, usd if not np.isnan(usd) else usd_value(coin, q, t, t), account))
        elif kind in CDC_SELL:
            if cur in CASH:
                p.skip("cash row")
                continue
            p.events.append(Event(t, "sell", cur, abs(amt), usd if not np.isnan(usd) else usd_value(cur, abs(amt), t, t), account,
                                  "spent" if kind in ("crypto_payment", "card_top_up") else ""))
        elif kind in ("crypto_exchange", "dust_conversion_debited", "dust_conversion_credited"):
            if np.isnan(usd):
                if kind == "dust_conversion_credited" or cur in CASH:
                    usd = usd_value(to or cur, abs(to_amt if to else amt), t, t)
                else:
                    usd = usd_value(cur, abs(amt), t, t)
            if kind != "dust_conversion_credited" and cur not in CASH and not np.isnan(amt):
                p.events.append(Event(t, "sell", cur, abs(amt), usd, account, f"swap to {to}" if to else "dust conversion"))
            if kind == "dust_conversion_credited" and cur not in CASH:
                p.events.append(Event(t, "buy", cur, abs(amt), usd, account, "dust conversion", order=-1))
            if to and to not in CASH and not np.isnan(to_amt):
                p.events.append(Event(t, "buy", to, abs(to_amt), usd, account, f"swap from {cur}", order=-1))
        elif kind in CDC_OUT:
            p.events.append(Event(t, "out", cur, abs(amt), account=account)) if cur not in CASH else p.skip("cash row")
        elif kind in CDC_IN:
            p.events.append(Event(t, "in", cur, abs(amt), account=account)) if cur not in CASH else p.skip("cash row")
        elif amt > 0 and cur not in CASH and CDC_INCOME.search(kind):
            v = usd if not np.isnan(usd) else usd_value(cur, amt, t, t)
            p.events.append(Event(t, "income", cur, amt, v, account, str(r[c_d]) if c_d else kind))
        else:
            p.skip(f"type '{kind}'")
    return p


# ---------------------------------------------------------------- Gemini (CSV saved from the .xlsx export)
GEMINI_QUOTES = ["GUSD", "USDT", "USDC", "USD", "BTC", "ETH", "EUR", "GBP", "SGD", "DAI"]


def parse_gemini(df: pd.DataFrame, account: str) -> Parsed:
    p = Parsed(source="Gemini")
    c_d, c_tm, c_ty = col(df, "Date"), col(df, "Time (UTC)"), col(df, "Type")
    c_s, c_sp = col(df, "Symbol"), col(df, "Specification")
    up = {c.strip().upper(): c for c in df.columns}
    amt_c = lambda c: up.get(f"{c} AMOUNT {c}")
    fee_c = lambda c: up.get(f"FEE ({c}) {c}")
    val = lambda r, k: money(r[k]) if k else np.nan
    times = [to_time(f"{str(r[c_d]).strip()[:10]} {str(r[c_tm]).strip() or '00:00:00'}") for _, r in df.iterrows()]
    earliest = min([t for t in times if not pd.isna(t)], default=pd.Timestamp.now(tz="UTC"))
    for (_, r), t in zip(df.iterrows(), times):
        ty, sym, spec = str(r[c_ty]).strip().lower(), str(r[c_s]).strip().upper(), str(r[c_sp]).strip() if c_sp else ""
        if pd.isna(t) or not ty:
            p.skip("summary or empty row")
            continue
        if ty in ("buy", "sell"):
            quote = next((q for q in GEMINI_QUOTES if sym.endswith(q) and len(sym) > len(q)), "")
            base = sym[: -len(quote)] if quote else ""
            bq, qq = abs(val(r, amt_c(base))), abs(val(r, amt_c(quote)))
            fee = abs(val(r, fee_c(quote)))
            fee = 0.0 if np.isnan(fee) else fee
            if not base or np.isnan(bq) or np.isnan(qq):
                p.skip("trade row without amounts")
                continue
            if quote in FIAT_OTHER:
                fc = bq * fee / qq if qq > 0 else 0.0
                if ty == "buy":
                    p.events.append(Event(t, "buy", base, bq, usd_value(base, bq + fc, t, earliest), account, f"bought with {quote}"))
                else:
                    p.events.append(Event(t, "sell", base, bq, usd_value(base, bq - fc, t, earliest), account, f"sold for {quote}"))
                continue
            q_usd = qq + (fee if ty == "buy" else -fee) if quote in CASH else usd_value(quote, qq, t, earliest)
            if ty == "buy":
                p.events.append(Event(t, "buy", base, bq, q_usd, account, order=-1))
                if quote not in CASH:
                    p.events.append(Event(t, "sell", quote, qq + fee, q_usd, account, f"traded for {base}"))
            else:
                p.events.append(Event(t, "sell", base, bq, q_usd, account))
                if quote not in CASH:
                    p.events.append(Event(t, "buy", quote, qq - fee, q_usd, account, f"from {base}", order=-1))
        elif ty in ("credit", "debit"):
            coin = norm_asset(sym)
            q = abs(val(r, amt_c(coin)))
            if not coin or coin in CASH or coin in FIAT_OTHER or np.isnan(q) or not q:
                p.skip("cash deposit/withdrawal (not taxable)")
                continue
            if ty == "debit":
                if "withdraw" in spec.lower():
                    p.events.append(Event(t, "out", coin, q, account=account))
                    nf = abs(val(r, fee_c(coin)))
                    if not np.isnan(nf) and nf > 0:    # network fee: a small taxable sale
                        p.events.append(Event(t, "sell", coin, nf, usd_value(coin, nf, t, earliest), account, "network fee", order=1))
                else:
                    p.skip(f"debit '{spec}'")
            elif "deposit" in spec.lower():
                p.events.append(Event(t, "in", coin, q, account=account))
            else:
                p.events.append(Event(t, "income", coin, q, usd_value(coin, q, t, earliest), account, spec or "credit"))
        else:
            p.skip(f"type '{ty}'")
    return p


# ---------------------------------------------------------------- Cash App
def parse_cashapp(df: pd.DataFrame, account: str) -> Parsed:
    p = Parsed(source="Cash App")
    c_t, c_ty, c_at, c_aa = col(df, "Date"), col(df, "Transaction Type"), col(df, "Asset Type"), col(df, "Asset Amount")
    c_amt, c_fee, c_net, c_st, c_px = col(df, "Amount"), col(df, "Fee"), col(df, "Net Amount"), col(df, "Status"), col(df, "Asset Price")
    for r in df.to_dict("records"):
        t = to_time(re.sub(r"\s+[A-Z]{2,4}$", "", str(r[c_t]).strip()))
        ty, a, q = str(r[c_ty]).strip().lower(), norm_asset(r[c_at]), abs(money(r[c_aa]))
        if c_st and re.search(r"fail|cancel|declin|refund", str(r[c_st]), re.I):
            p.skip("failed or canceled")
            continue
        if not a or a in ("NAN",) or a in CASH or np.isnan(q) or not q:
            p.skip("cash payment (not crypto)")
            continue
        if pd.isna(t):
            p.skip("row without a date")
            continue
        net = abs(money(r[c_net])) if c_net else np.nan
        amt = abs(money(r[c_amt]))
        fee = abs(money(r[c_fee])) if c_fee else 0.0
        fee = 0.0 if np.isnan(fee) else fee
        px = money(r[c_px]) if c_px else np.nan
        if re.search(r"boost|reward|cash ?back", ty):
            v = amt if not np.isnan(amt) and amt else (px * q if not np.isnan(px) else usd_value(a, q, t, t))
            p.events.append(Event(t, "income", a, q, v, account, "Bitcoin Boost / reward"))
        elif re.search(r"buy|purchase|paid in bitcoin|round up", ty):
            p.events.append(Event(t, "buy", a, q, net if not np.isnan(net) and net else amt + fee, account))
        elif re.search(r"sale|sell|sold", ty):
            p.events.append(Event(t, "sell", a, q, net if not np.isnan(net) and net else amt - fee, account))
        elif re.search(r"withdraw|sent|send|transfer out|payment sent", ty):
            p.events.append(Event(t, "out", a, q, account=account))
        elif re.search(r"deposit|receiv|transfer in", ty):
            p.events.append(Event(t, "in", a, q, account=account))
        else:
            p.skip(f"type '{ty}'")
    return p


# ---------------------------------------------------------------- any other export (Robinhood, PayPal...): match columns by name
_G_DATE = re.compile(r"^(date|time|timestamp|datetime|activity date|transaction date|trade date|date \(utc\)|date\(utc\)|created at|date & time|completed date)$")
_G_TYPE = re.compile(r"^(type|side|trans code|transaction type|action|activity|order type|transaction)$")
_G_ASSET = re.compile(r"^(asset|symbol|instrument|crypto|coin|currency|crypto currency|cryptocurrency|ticker|asset symbol)$")
_G_QTY = re.compile(r"^(quantity|qty|units|asset amount|crypto amount|amount \(crypto\)|quantity transacted|crypto quantity|shares)$")
_G_USD = re.compile(r"^(net amount|total|total \(usd\)|total usd|usd amount|amount \(usd\)|market value|value|subtotal|usd value|proceeds|amount)$")
_G_PX = re.compile(r"^(price|price \(usd\)|price per coin|asset price|unit price|spot price)$")
_G_FEE = re.compile(r"^(fee|fees|fee \(usd\)|fee usd|fee amount)$")


def find_generic(rows: list[list[str]]):
    for i, r in enumerate(rows[:40]):
        hdr = [str(c).strip().lower() for c in r]
        idx = lambda rx: next((j for j, h in enumerate(hdr) if rx.match(h)), -1)
        d, ty, a, q = idx(_G_DATE), idx(_G_TYPE), idx(_G_ASSET), idx(_G_QTY)
        if min(d, ty, a, q) < 0:
            continue
        u = idx(_G_USD)
        return {"start": i + 1, "d": d, "ty": ty, "a": a, "q": q, "u": u, "p": idx(_G_PX), "f": idx(_G_FEE),
                "net": u >= 0 and "net" in hdr[u]}
    return None


def guess_account(name: str) -> str:
    n = name.lower()
    for rx, acc in [(r"robinhood", "Robinhood"), (r"paypal", "PayPal"), (r"venmo", "Venmo"), (r"gemini", "Gemini"),
                    (r"crypto\.?com|cdc", "Crypto.com"), (r"cash ?app|cashapp", "Cash App"), (r"webull", "Webull"),
                    (r"uphold", "Uphold"), (r"kucoin", "KuCoin"), (r"bitstamp", "Bitstamp"), (r"okx", "OKX")]:
        if re.search(rx, n):
            return acc
    return "My account"


def parse_generic(rows: list[list[str]], g: dict, account: str) -> Parsed:
    p = Parsed(source=f"{account} (columns matched automatically)")
    p.warnings.append(f"We matched this file's columns automatically. Check a few sales against your {account} records "
                      "before you rely on the numbers.")
    cell = lambda r, j: r[j] if 0 <= j < len(r) else ""
    for r in rows[g["start"]:]:
        if not any(str(c).strip() for c in r):
            continue
        t = to_time(re.sub(r"\s+(PST|PDT|EST|EDT|CST|CDT|MST|MDT)$", "", str(cell(r, g["d"])).strip(), flags=re.I))
        ty = str(cell(r, g["ty"])).strip().lower()
        a = norm_asset(re.split(r"[\s\-/]", str(cell(r, g["a"])).strip())[0])
        q = abs(money(cell(r, g["q"])))
        if pd.isna(t) or np.isnan(q) or not q or not a:
            p.skip("row without date, coin or quantity")
            continue
        if a in CASH:
            p.skip("cash row")
            continue
        tot = abs(money(cell(r, g["u"]))) if g["u"] >= 0 else np.nan
        px = money(cell(r, g["p"])) if g["p"] >= 0 else np.nan
        fee = abs(money(cell(r, g["f"]))) if g["f"] >= 0 else 0.0
        fee = 0.0 if np.isnan(fee) else fee
        base = tot if not np.isnan(tot) and tot else (px * q if not np.isnan(px) else np.nan)
        val = lambda sgn: usd_value(a, q, t, t) if np.isnan(base) else (base if g["net"] else base + sgn * fee)
        if re.search(r"\bbuy\b|^(bought|purchase)$", ty):
            p.events.append(Event(t, "buy", a, q, val(1), account))
        elif re.search(r"\bsell\b|\bsale\b|^sold$", ty):
            p.events.append(Event(t, "sell", a, q, val(-1), account))
        elif re.search(r"reward|staking|stake|interest|airdrop|cash ?back|bonus|income|earn", ty):
            p.events.append(Event(t, "income", a, q, val(0), account, ty))
        elif re.search(r"send|sent|withdraw|transfer out|payment sent", ty):
            p.events.append(Event(t, "out", a, q, account=account))
        elif re.search(r"receiv|deposit|transfer in|payment received", ty):
            p.events.append(Event(t, "in", a, q, account=account))
        else:
            p.skip(f"type '{ty}'")
    return p


# ---------------------------------------------------------------- wallet exports (Etherscan, Basescan, Arbiscan, Polygonscan...)
# Files: "Transactions", "Internal Transactions", "Token Transfers (ERC-20)", "NFT Transfers (ERC-721/1155)".
# Each row becomes a leg (coin in or out). wallet_events() joins legs from all files by transaction hash:
# something out + something in = a swap (or an NFT buy/sale); only in or only out = a transfer.
WRAPPED = {"WETH": "ETH", "WBNB": "BNB", "WPOL": "POL", "WMATIC": "POL", "WAVAX": "AVAX"}
# Lending receipts that stay 1:1 with the coin lent (Aave aTokens, Spark spTokens, Compound III cTokens):
# lending them is not a sale, and the extra received back is interest income.
LEND_U = {"USDC", "USDT", "DAI", "WETH", "ETH", "WBTC", "CBBTC", "LINK", "USDE", "GHO", "PYUSD", "USDS", "WSTETH",
          "CBETH", "RETH", "WEETH", "FRAX", "LUSD", "EURC", "AAVE", "UNI", "POL", "WPOL", "MATIC", "WMATIC", "AVAX", "WAVAX", "BNB", "WBNB",
          "ARB", "OP", "USDBC", "USDC.E", "SOL"}


def lend_receipt(sym: str):
    if re.match(r"^(variable|stable)Debt", sym, re.I):
        return "debt"
    m = re.match(r"^(?:a(?:Eth|Pol|Arb|Opt|Bas|Ava|Bnb|Sca|Lin|Gno|Zks|Met|Son|Cel)|a|sp)([A-Za-z0-9.]+)$", sym) or \
        re.match(r"^c([A-Za-z0-9.]+)v3$", sym)
    if not m:
        return None
    u = m.group(1).upper()
    if u not in LEND_U and u.endswith("N") and u[:-1] in LEND_U:     # aArbUSDCn
        u = u[:-1]
    return norm_asset(WRAPPED.get(u, u)) if u in LEND_U else None


def is_lp(sym: str) -> bool:
    """Liquidity pool tokens (Uniswap V2, SushiSwap, PancakeSwap, Balancer, Aerodrome/Velodrome)."""
    return bool(re.search(r"^(UNI-V2|SLP|CAKE-LP|BPT)$|-LP$|^[vs]AMM(V2)?-|^BPT-", sym, re.I))


def find_wallet(rows: list[list[str]]) -> dict | None:
    for i, r in enumerate(rows[:10]):
        hdr = [str(c).strip().lower().strip('"') for c in r]
        idx = lambda pred: next((k for k, h in enumerate(hdr) if pred(h)), -1)
        iH = idx(lambda h: h in ("txhash", "transaction hash", "tx hash", "hash"))
        iF, iTo = idx(lambda h: h == "from"), idx(lambda h: h in ("to", "txto"))
        iT, iD = idx(lambda h: h == "unixtimestamp"), idx(lambda h: re.match(r"^datetime|^date ?time|^date \(utc\)", h))
        if iH < 0 or iF < 0 or iTo < 0 or (iT < 0 and iD < 0):
            continue
        return {"start": i + 1, "iH": iH, "iF": iF, "iTo": iTo, "iT": iT, "iD": iD, "raw": [str(c).strip() for c in r],
                "iIn": idx(lambda h: h.startswith("value_in")), "iOut": idx(lambda h: h.startswith("value_out")),
                "iFee": idx(lambda h: re.match(r"^txnfee\((?!usd)", h)), "iFeeUsd": idx(lambda h: h == "txnfee(usd)"),
                "iTokId": idx(lambda h: h in ("tokenid", "token id")),
                "iQty": idx(lambda h: h in ("tokenvalue", "quantity", "value", "amount")),
                "iUsd": idx(lambda h: re.match(r"^usdvalue|^value \(usd\)|^usd value", h)),
                "iSym": idx(lambda h: h in ("tokensymbol", "token symbol", "symbol")),
                "iName": idx(lambda h: h in ("tokenname", "token name")),
                "iCon": idx(lambda h: h in ("contractaddress", "contract address", "token address")),
                "iStatus": idx(lambda h: h == "status"), "iErr": idx(lambda h: h in ("errcode", "iserror"))}
    return None


def parse_wallet(rows: list[list[str]], w: dict, name: str) -> Parsed:
    p = Parsed(source="Wallet export", legs=[])
    cell = lambda r, k: str(r[k]).strip() if 0 <= k < len(r) else ""
    head = w["raw"][w["iIn"] if w["iIn"] >= 0 else w["iFee"]] if (w["iIn"] >= 0 or w["iFee"] >= 0) else ""
    m = re.search(r"\(([A-Za-z]+)\)", head)
    nat = norm_asset(m.group(1) if m else "POL" if re.search("polygon", name, re.I) else
                     "BNB" if re.search("bsc|bnb", name, re.I) else "ETH")
    p.source = "Wallet " + ("NFT transfers" if w["iTokId"] >= 0 else "token transfers" if w["iSym"] >= 0 else "transactions")
    for r in rows[w["start"]:]:
        if not any(str(c).strip() for c in r):
            continue
        h = cell(r, w["iH"]).lower()
        t = pd.Timestamp(float(cell(r, w["iT"])), unit="s", tz="UTC") if w["iT"] >= 0 and cell(r, w["iT"]) \
            else to_time(cell(r, w["iD"]))
        if not h or pd.isna(t):
            p.skip("row without hash or date")
            continue
        frm, to = cell(r, w["iF"]).lower(), cell(r, w["iTo"]).lower()
        for a in (frm, to):
            if a:
                p.addr_count[a] = p.addr_count.get(a, 0) + 1
        failed = (w["iErr"] >= 0 and cell(r, w["iErr"]) not in ("", "0")) or \
                 (w["iStatus"] >= 0 and re.search("fail|error", cell(r, w["iStatus"]), re.I))

        def leg(asset, qty, usd=np.nan, nft=False):
            p.legs.append({"h": h, "t": t, "from": frm, "to": to, "asset": asset, "qty": qty, "usd": usd, "nft": nft})
        if w["iIn"] >= 0 or w["iOut"] >= 0:                  # native coin (normal or internal transactions)
            vin = money(cell(r, w["iIn"])) if w["iIn"] >= 0 else 0.0
            vout = money(cell(r, w["iOut"])) if w["iOut"] >= 0 else 0.0
            if not failed and vin > 0:
                leg(nat, vin)
            if not failed and vout > 0:
                leg(nat, vout)
            fee = money(cell(r, w["iFee"])) if w["iFee"] >= 0 else 0.0
            if fee > 0:
                p.legs.append({"h": h, "t": t, "from": frm, "to": to, "asset": nat, "qty": 0.0, "fee": fee,
                               "fee_usd": money(cell(r, w["iFeeUsd"])) if w["iFeeUsd"] >= 0 else np.nan})
            continue
        if failed:
            p.skip("failed transaction")
            continue
        sym = cell(r, w["iSym"])
        if w["iTokId"] >= 0:                                  # NFT: each token is its own asset
            label = sym or cell(r, w["iName"]) or cell(r, w["iCon"]).lower()[:10]
            q = abs(money(cell(r, w["iQty"]))) if w["iQty"] >= 0 and cell(r, w["iQty"]) else 1.0
            leg(f"NFT:{label.upper()}#{cell(r, w['iTokId'])}", q or 1.0, nft=True)
            continue
        rec = lend_receipt(sym)
        if rec == "debt":
            p.skip("loan (debt token) row")
            p.flags["debt"] = True
            continue
        lp = not rec and is_lp(sym)
        con = cell(r, w["iCon"]).lower() if w["iCon"] >= 0 else ""
        a = rec or (f"LP:{sym.upper()}" + (f"-{con[2:6]}" if con else "") if lp else norm_asset(WRAPPED.get(sym.upper(), sym)))
        q = abs(money(cell(r, w["iQty"])))
        usd = abs(money(cell(r, w["iUsd"]))) if w["iUsd"] >= 0 else np.nan
        if not a or np.isnan(q) or not q:
            p.skip("token row without symbol or amount")
            continue
        if rec:
            p.flags["lend"] = True
            p.legs.append({"h": h, "t": t, "from": frm, "to": to, "asset": a, "qty": q, "usd": usd, "nft": False, "lend": True})
            continue
        if lp:
            p.flags["lp"] = True
        leg(a, q, usd)
    if p.flags.get("lp"):
        p.warnings.append("Liquidity pool deposits and withdrawals are counted as trades: adding coins to a pool sells them for the pool token at that day's value, and removing them sells the pool token. The IRS hasn't given rules for pools; ask your tax pro if you'd rather treat them differently.")
    if p.flags.get("lend"):
        p.warnings.append("Lending (Aave, Spark, Compound III): lending a coin isn't a sale, and the extra coins you get back are counted as interest income when you withdraw. Interest still lent at year end isn't counted until you take it out.")
    if p.flags.get("debt"):
        p.warnings.append("Borrowing isn't supported yet: loan rows were skipped. Coins you borrowed show as coming in without a cost; add them with the template if you sold them.")
    return p


# ---------------------------------------------------------------- Solana wallets (Solscan account → Transfers → Export CSV)
SOL_MINTS = {"So11111111111111111111111111111111111111111": "SOL", "So11111111111111111111111111111111111111112": "SOL",
             "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v": "USDC", "Es9vMFrzaCERmJfrF4H2FYD4KCoNkY11McCe8BenwNYB": "USDT",
             "JUPyiwrYJFskUPiHa7hkeR8VUtAeFoSYbKedZNsDvCN": "JUP", "DezXAZ8z7PnrnRJjz3wXBoRgixCa6xjnB7YaB1pPB263": "BONK",
             "EKpQGSJtjMFqKZ9KQanSqYXRcF8fBopzLHYxdM65zcjm": "WIF", "7vfCXTUXx5WJV5JADk17DUJ4ksgau7utNKj4b963voxs": "ETH",
             "3NZ9JMVBmGAqocybic2c7LQCJScmgsAZ6vQqTDzcqmJh": "BTC", "27G8MtK7VtTcCHkpASjSDdkWWYfoqT6ggEuKidVJidD4": "JLP",
             "HZ1JovNiVvGrGNiiYvEozEVgZ58xaU3RKwX8eACQBCt3": "PYTH", "rndrizKT3MK1iimdxRdWabcF7Zg7AR5T4nud4EkHBof": "RENDER"}


def find_solana(rows: list[list[str]]) -> dict | None:
    for i, r in enumerate(rows[:10]):
        hdr = [str(c).strip().lower() for c in r]
        f = lambda rx: next((k for k, h in enumerate(hdr) if re.fullmatch(rx, h)), -1)
        iS, iF, iTo = f(r"signature|trans(action)? ?id|tx ?hash|transaction hash"), f(r"from( address)?"), f(r"to( address)?")
        iTok, iA, iT = f(r"token address|token|mint|token mint"), f(r"amount"), f(r"block ?time|time|human ?time|date")
        if min(iS, iF, iTo, iTok, iA, iT) < 0:
            continue
        if not any(re.fullmatch(r"[1-9A-HJ-NP-Za-km-z]{32,44}", str(x[iF] if iF < len(x) else "").strip()) for x in rows[i + 1:i + 30]):
            continue
        return {"start": i + 1, "iS": iS, "iF": iF, "iTo": iTo, "iTok": iTok, "iA": iA, "iT": iT,
                "iDec": f(r"decimals|token decimals"), "iSym": f(r"token symbol|symbol"), "iHT": f(r"human ?time"),
                "iVal": f(r"value|value \(usd\)|usd value")}
    return None


def parse_solana(rows: list[list[str]], w: dict) -> Parsed:
    p = Parsed(source="Solana wallet (Solscan)", legs=[])
    cell = lambda r, k: str(r[k]).strip() if 0 <= k < len(r) else ""
    for r in rows[w["start"]:]:
        if not any(str(c).strip() for c in r):
            continue
        h, raw = cell(r, w["iS"]), cell(r, w["iT"])
        t = pd.Timestamp(int(raw), unit="s", tz="UTC") if re.fullmatch(r"\d{9,11}", raw) else to_time(raw)
        if pd.isna(t) and w["iHT"] >= 0:
            t = to_time(cell(r, w["iHT"]))
        frm, to = cell(r, w["iF"]), cell(r, w["iTo"])
        if not h or pd.isna(t):
            p.skip("row without signature or date")
            continue
        for a in (frm, to):
            if a:
                p.addr_count[a] = p.addr_count.get(a, 0) + 1
        mint = cell(r, w["iTok"])
        sym = norm_asset(cell(r, w["iSym"])) if w["iSym"] >= 0 and cell(r, w["iSym"]) else \
            SOL_MINTS.get(mint) or (f"SPL:{mint[:4]}…{mint[-4:]}" if mint else "SOL")
        q = abs(money(cell(r, w["iA"])))
        try:
            dec = int(cell(r, w["iDec"])) if w["iDec"] >= 0 else 0
        except ValueError:
            dec = 0
        if dec > 0 and re.fullmatch(r"\d+", cell(r, w["iA"])):
            q = q / 10 ** dec
        if np.isnan(q) or not q:
            p.skip("row without amount")
            continue
        usd = abs(money(cell(r, w["iVal"]))) if w["iVal"] >= 0 else np.nan
        p.legs.append({"h": h, "t": t, "from": frm, "to": to, "asset": sym, "qty": q, "usd": usd, "nft": False})
    if any(l["asset"].startswith("SPL:") for l in p.legs):
        p.warnings.append("Some Solana tokens couldn't be named from their address; they're listed as SPL:… and can't be "
                          "priced. Swaps paid with SOL or USDC still get a value.")
    p.warnings.append("Solana support is new: check a few transactions against your wallet before relying on the numbers.")
    return p


def own_address(p: Parsed, wallets: list[Parsed]) -> str:
    """The wallet's own address: in the most rows of its file, ties broken by the other wallet files."""
    if not p.addr_count:
        return ""
    glob = lambda a: sum(q.addr_count.get(a, 0) for q in wallets)
    return sorted(p.addr_count.items(), key=lambda x: (-x[1], -glob(x[0])))[0][0]


def wallet_events(parsed: list[Parsed]) -> list[Event]:
    wallets = [p for p in parsed if p.legs is not None]
    groups: dict[str, list[dict]] = {}
    for p in wallets:
        own = own_address(p, wallets)
        if not own:
            continue
        acct = f"Wallet {own[:6]}…{own[-4:]}"
        for l in p.legs:
            if l.get("fee"):
                if l["from"] != own:
                    continue
                qty = 0.0
            elif l["to"] == own and l["from"] != own:
                qty = l["qty"]
            elif l["from"] == own and l["to"] != own:
                qty = -l["qty"]
            else:
                continue
            groups.setdefault(own + "|" + l["h"], []).append({**l, "qty": qty, "account": acct})
    if not groups:
        return []
    earliest = min(l["t"] for g in groups.values() for l in g)
    out, lent = [], {}
    for g in sorted(groups.values(), key=lambda g: g[0]["t"]):
        t, acct = g[0]["t"], g[0]["account"]
        # lending: track how much is lent per coin; taking out more than was lent is interest
        for l in g:
            if l.get("lend") and l["qty"]:
                k = acct + "|" + l["asset"]
                bal = lent.get(k, 0.0)
                if l["qty"] > 0:
                    lent[k] = bal + l["qty"]
                else:
                    extra = -l["qty"] - bal
                    lent[k] = max(0.0, bal + l["qty"])
                    if extra > EPS:
                        v = extra if l["asset"] in CASH else usd_value(l["asset"], extra, t, earliest)
                        out.append(Event(t, "income", l["asset"], extra, v, acct, "lending interest"))
        for l in g:
            if l.get("fee", 0) > 0:          # gas paid in the native coin: a small sale
                v = l["fee_usd"] if not np.isnan(l["fee_usd"]) else usd_value(l["asset"], l["fee"], t, earliest)
                out.append(Event(t, "sell", l["asset"], l["fee"], v, acct, "network fee", order=1))
        net: dict[str, dict] = {}
        for l in g:
            if l["qty"]:
                n = net.setdefault(l["asset"], {"qty": 0.0, "usd": 0.0, "has_usd": True, "nft": l.get("nft", False)})
                n["qty"] += l["qty"]
                if np.isnan(l.get("usd", np.nan)):
                    n["has_usd"] = False
                else:
                    n["usd"] += np.sign(l["qty"]) * l["usd"]
        ins = [(a, n) for a, n in net.items() if n["qty"] > EPS]
        outs = [(a, n) for a, n in net.items() if n["qty"] < -EPS]
        is_nft_g = any(n["nft"] for n in net.values())
        if ins and outs and not is_nft_g and (len(ins) > 1 or len(outs) > 1):
            # several coins on one side (pools, multi-coin swaps): each coin at its own value; a coin that can't be
            # priced (pool token) takes the value of everything on the other side
            def own(a, n):
                if a in CASH:
                    return abs(n["qty"])
                if n["has_usd"]:
                    return abs(n["usd"])
                if re.match(r"^(LP|SPL|NFT):", a):
                    return np.nan
                return usd_value(a, abs(n["qty"]), t, earliest)

            def all_of(side):
                vals = [own(a, n) for a, n in side]
                return np.nan if any(np.isnan(v) for v in vals) else sum(vals)
            note = lp_note(ins, outs)
            for a, n in outs:
                if a not in CASH:
                    v = own(a, n)
                    out.append(Event(t, "sell", a, -n["qty"], v if not np.isnan(v) else all_of(ins), acct,
                                     note or "swap to " + ", ".join(x for x, _ in ins)))
            for a, n in ins:
                if a not in CASH:
                    v = own(a, n)
                    out.append(Event(t, "buy", a, n["qty"], v if not np.isnan(v) else all_of(outs), acct,
                                     note or "swap from " + ", ".join(x for x, _ in outs), order=-1))
            continue
        if ins and outs:
            def usd_of(side):
                if all(n["has_usd"] or a in CASH for a, n in side):
                    return sum(abs(n["qty"]) if a in CASH else abs(n["usd"]) for a, n in side)
                return np.nan
            total = usd_of(outs)
            if np.isnan(total) or not total:
                total = usd_of(ins)
            if np.isnan(total) or not total:
                coins = [(a, n) for a, n in outs if not n["nft"] and a not in CASH] or \
                        [(a, n) for a, n in ins if not n["nft"] and a not in CASH]
                total = usd_value(coins[0][0], abs(coins[0][1]["qty"]), t, earliest) if coins else np.nan
            is_nft = any(n["nft"] for n in net.values())
            for a, n in outs:
                if a not in CASH:
                    note = ("NFT sale" if n["nft"] else "paid for NFT") if is_nft else lp_note(ins, outs) or "swap to " + ", ".join(x for x, _ in ins)
                    out.append(Event(t, "sell", a, -n["qty"], total / len(outs), acct, note))
            for a, n in ins:
                if a not in CASH:
                    note = ("NFT bought" if n["nft"] else "NFT sale proceeds") if is_nft else lp_note(ins, outs) or "swap from " + ", ".join(x for x, _ in outs)
                    out.append(Event(t, "buy", a, n["qty"], total / len(ins), acct, note, order=-1))
        else:
            out += [Event(t, "in", a, n["qty"], account=acct) for a, n in ins if a not in CASH]
            out += [Event(t, "out", a, -n["qty"], account=acct) for a, n in outs if a not in CASH]
    return out


def lp_note(ins, outs) -> str:
    if any(a.startswith("LP:") for a, _ in ins):
        return "added to liquidity pool"
    if any(a.startswith("LP:") for a, _ in outs):
        return "removed from liquidity pool"
    return ""


def all_events(parsed: list[Parsed]) -> list[Event]:
    """Every event from a set of parsed files, with wallet files joined across files."""
    return [e for p in parsed for e in p.events] + wallet_events(parsed)


def form_6781(futures: list[dict], year: int) -> dict:
    """Form 6781 Part I: net gain/loss on Section 1256 contracts (regulated futures), 40% short / 60% long."""
    rows = [f for f in futures if f["Date"].year == year]
    net = round(sum(f["Gain or loss"] for f in rows), 2)
    short = round(net * 0.4, 2)
    return {"rows": rows, "net": net, "short40": short, "long60": round(net - short, 2)}


@st.cache_data(show_spinner=False, max_entries=24, ttl=3600)
def _parse_cached(name: str, data: bytes) -> Parsed:
    """Same as parse_file, remembered per file so every click doesn't re-read big exports.
    Memory only (never disk), and forgotten after an hour."""
    return parse_file(name, data)


# ================================================================ more exchanges: Uphold, Bitstamp, KuCoin, OKX, Bybit
MONTHS = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}


def parse_loose(x, offset_min: int = 0) -> pd.Timestamp:
    """Dates like 'Jan. 02, 2017, 09:06 PM' (Bitstamp) or 'Thu Jun 11 2020 16:01:58 GMT+0000' (Uphold)."""
    s = str(x if x is not None else "").strip()
    m = re.match(r"^(?:[A-Za-z]{3},?\s+)?([A-Za-z]{3})[a-z]*\.?\s+(\d{1,2}),?\s+(\d{4}),?\s+(\d{1,2}):(\d{2})(?::(\d{2}))?\s*(AM|PM)?"
                 r"\s*(?:(?:GMT|UTC)\s*([+-])(\d{2}):?(\d{2}))?", s, re.I)
    if m and m.group(1).lower() in MONTHS:
        h = int(m.group(4))
        if m.group(7):
            h = h % 12 + (12 if m.group(7).lower() == "pm" else 0)
        t = pd.Timestamp(year=int(m.group(3)), month=MONTHS[m.group(1).lower()], day=int(m.group(2)), hour=h,
                         minute=int(m.group(5)), second=int(m.group(6) or 0), tz="UTC")
        off = ((-1 if m.group(8) == "-" else 1) * (int(m.group(9)) * 60 + int(m.group(10)))) if m.group(8) else offset_min
        return t - pd.Timedelta(minutes=off)
    t = to_time(s)
    if pd.isna(t) or not offset_min or re.search(r"(Z|[+-]\d{2}:?\d{2}|UTC|GMT)$", s, re.I):
        return t
    return t - pd.Timedelta(minutes=offset_min)


def header_offset(h) -> int:
    m = re.search(r"UTC\s*([+-])(\d{1,2})(?::?(\d{2}))?", str(h or ""), re.I)
    return ((-1 if m.group(1) == "-" else 1) * (int(m.group(2)) * 60 + int(m.group(3) or 0))) if m else 0


PAIR_QUOTES = ["USDT", "USDC", "FDUSD", "BUSD", "TUSD", "DAI", "USD", "EUR", "GBP", "BTC", "ETH", "BNB", "EURC", "PYUSD"]


def split_pair(sym) -> tuple[str, str]:
    s = str(sym or "").strip().upper()
    m = re.fullmatch(r"([A-Z0-9]+)[-/_ ]([A-Z0-9]+)", s)
    if m:
        return norm_asset(m.group(1)), norm_asset(m.group(2))
    for q in PAIR_QUOTES:
        if s.endswith(q) and len(s) > len(q):
            return norm_asset(s[:-len(q)]), norm_asset(q)
    return norm_asset(s), ""


def trade_events(p: Parsed, t, side, base, bq, quote, qq, fee, fee_cur, account, earliest):
    """One exchange trade. side 'buy' = got base, paid quote; 'sell' = gave base, got quote."""
    if not base or np.isnan(bq) or not bq or np.isnan(qq):
        p.skip("trade row without amounts")
        return
    if base in CASH:
        p.skip("cash-to-cash trade")
        return
    fee = 0.0 if fee is None or np.isnan(fee) else abs(fee)
    fee_cur = norm_asset(fee_cur or quote)
    value = qq if quote in CASH else usd_value(base, bq, t, earliest) if (quote in FIAT_OTHER or not quote) \
        else usd_value(quote, qq, t, earliest)
    cash_fee = fee if fee and fee_cur in CASH else 0.0
    crypto_quote = bool(quote) and quote not in CASH and quote not in FIAT_OTHER
    if side == "buy":
        got = bq - fee if fee and fee_cur == base else bq
        p.events.append(Event(t, "buy", base, got, value + cash_fee, account, f"swap from {quote}" if crypto_quote else "", order=-1))
        if crypto_quote:
            p.events.append(Event(t, "sell", quote, qq + (fee if fee_cur == quote else 0), value, account, f"swap to {base}"))
    else:
        p.events.append(Event(t, "sell", base, bq, value - cash_fee, account, f"swap to {quote}" if crypto_quote else ""))
        if crypto_quote:
            p.events.append(Event(t, "buy", quote, qq - (fee if fee_cur == quote else 0), value, account, f"swap from {base}", order=-1))
    if fee and fee_cur not in CASH and fee_cur not in (base, quote) and fee_cur not in FIAT_OTHER:
        p.events.append(Event(t, "sell", fee_cur, fee, usd_value(fee_cur, fee, t, earliest), account, "trading fee", order=1))


def _key(r: dict, pattern: str):
    return next((k for k in r if re.fullmatch(pattern, k.strip(), re.I)), None)


def _earliest(times) -> pd.Timestamp:
    ok = [x for x in times if not pd.isna(x)]
    return min(ok) if ok else pd.Timestamp.now(tz="UTC")


def parse_uphold(df: pd.DataFrame, account: str) -> Parsed:
    p = Parsed(source="Uphold")
    recs = df.to_dict("records")
    g = lambda r, n: r.get(col(df, n), "")
    times = [parse_loose(g(r, "Date")) for r in recs]
    earliest = _earliest(times)
    for r, t in zip(recs, times):
        if re.search("fail|cancel|pending", str(g(r, "Status")), re.I):
            p.skip("failed or pending transaction")
            continue
        oc, dc = norm_asset(g(r, "Origin Currency")), norm_asset(g(r, "Destination Currency"))
        oa, da = abs(money(g(r, "Origin Amount"))), abs(money(g(r, "Destination Amount")))
        orig, dest = str(g(r, "Origin")).strip().lower(), str(g(r, "Destination")).strip().lower()
        fee, fc = abs(money(g(r, "Fee Amount"))), norm_asset(g(r, "Fee Currency") or oc)
        if pd.isna(t) or (np.isnan(oa) and np.isnan(da)):
            p.skip("row without date or amount")
            continue
        fiat = lambda c: c in CASH or c in FIAT_OTHER
        if oc == dc:
            if fiat(oc):
                p.skip("cash deposit/withdrawal (not taxable)")
            elif dest == "uphold" and orig != "uphold":
                p.events.append(Event(t, "in", oc, da, account=account))
            elif orig == "uphold" and dest != "uphold":
                p.events.append(Event(t, "out", oc, da, account=account))
                if fee and not np.isnan(fee) and fc == oc:
                    p.events.append(Event(t, "sell", oc, fee, usd_value(oc, fee, t, earliest), account, "network fee", order=1))
            else:
                p.skip("internal Uphold move")
            continue
        if orig != "uphold" and not fiat(oc):
            p.events.append(Event(t, "in", oc, oa, account=account, order=-2))
        if fiat(oc):
            trade_events(p, t, "buy", dc, da, oc, oa, fee, fc, account, earliest)
        else:
            trade_events(p, t, "sell", oc, oa, dc, da, fee, fc, account, earliest)
        if dest != "uphold" and not fiat(dc):
            p.events.append(Event(t, "out", dc, da, account=account, order=2))
    return p


def parse_bitstamp(df: pd.DataFrame, account: str) -> Parsed:
    p = Parsed(source="Bitstamp")
    recs = df.to_dict("records")

    def split(v, cur):
        s = str(v if v is not None else "").strip()
        m = re.fullmatch(r"(-?[\d.,]+)\s+([A-Za-z0-9]+)", s)
        return (abs(money(m.group(1))), norm_asset(m.group(2))) if m else (abs(money(s)), norm_asset(cur or ""))
    times = [parse_loose(r.get(col(df, "Datetime"), "")) for r in recs]
    earliest = _earliest(times)
    for r, t in zip(recs, times):
        ty = str(r.get(_key(r, "type") or "", "")).strip().lower()
        sub = str(r.get(_key(r, "sub ?type") or "", "")).strip().lower()
        amt, ac = split(r.get(_key(r, "amount")), r.get(_key(r, "amount currency")))
        val, vc = split(r.get(_key(r, "value")), r.get(_key(r, "value currency")))
        fee, fc = split(r.get(_key(r, "fee")), r.get(_key(r, "fee currency")) or vc)
        if pd.isna(t) or np.isnan(amt):
            p.skip("row without date or amount")
            continue
        fiat = ac in CASH or ac in FIAT_OTHER
        if ty in ("market", "trade"):
            if sub not in ("buy", "sell"):
                p.skip("trade without buy/sell")
                continue
            trade_events(p, t, sub, ac, amt, vc, val, fee, fc, account, earliest)
        elif "deposit" in ty:
            p.skip("cash deposit (not taxable)") if fiat else p.events.append(Event(t, "in", ac, amt, account=account))
        elif "withdraw" in ty:
            p.skip("cash withdrawal (not taxable)") if fiat else p.events.append(Event(t, "out", ac, amt, account=account))
        elif re.search("stak|reward|earn|interest", ty + " " + sub) and ac not in CASH:
            p.events.append(Event(t, "income", ac, amt, usd_value(ac, amt, t, earliest), account, ty))
        elif re.search("sub account|transfer", ty):
            p.skip("transfer between your Bitstamp accounts")
        else:
            p.skip(f"type '{ty}'")
    return p


def parse_kucoin(df: pd.DataFrame, account: str) -> Parsed:
    p = Parsed(source="KuCoin")
    recs = df.to_dict("records")
    if not recs:
        return p
    kt = next((k for k in recs[0] if re.match(r"filled time", k, re.I)), None) or \
        next((k for k in recs[0] if re.match(r"order time", k, re.I)), None)
    off = header_offset(kt)
    times = [parse_loose(r.get(kt, ""), off) for r in recs]
    earliest = _earliest(times)
    for r, t in zip(recs, times):
        g = lambda n: r.get(col(df, n), "")
        if re.search("cancel", str(g("Status")), re.I) and not money(g("Filled Amount")) > 0:
            p.skip("canceled order")
            continue
        base, quote = split_pair(g("Symbol"))
        side = str(g("Side")).strip().lower()
        if pd.isna(t):
            p.skip("row without date")
            continue
        if side not in ("buy", "sell"):
            p.skip(f"side '{side}'")
            continue
        trade_events(p, t, side, base, abs(money(g("Filled Amount"))), quote, abs(money(r.get(_key(r, "filled volume"), ""))),
                     money(g("Fee")), r.get(_key(r, "fee currency"), ""), account, earliest)
    if off == 0:
        p.warnings.append("KuCoin: times read as UTC. If you picked another time zone when exporting, sales near "
                          "midnight could land on the wrong day.")
    return p


def parse_okx(df: pd.DataFrame, account: str) -> Parsed:
    p = Parsed(source="OKX")
    recs = df.to_dict("records")
    times = [parse_loose(r.get(col(df, "Time"), "")) for r in recs]
    earliest, seen = _earliest(times), set()
    for r, t in zip(recs, times):
        g = lambda k: r.get(k, "") if k else ""
        tt = str(g(_key(r, "trade type"))).strip().lower()
        if tt and tt != "spot":
            p.skip(f"{tt} trade (add futures and margin results with the template)")
            continue
        base, quote = split_pair(re.sub(r"-SPOT$", "", str(g(_key(r, "symbol|instrument"))), flags=re.I))
        side = str(g(_key(r, "action|side|type"))).strip().lower()
        amt = abs(money(g(_key(r, "amount"))))
        unit = norm_asset(g(_key(r, "trading unit|unit")) or base)
        px = money(g(_key(r, "filled price|fill price")))
        if pd.isna(t) or np.isnan(amt) or side not in ("buy", "sell"):
            p.skip("row without date, side or amount")
            continue
        def num(v):
            return f"{v:g}" if not np.isnan(v) else "nan"
        key = "|".join([str(g(_key(r, "order id"))), str(g(_key(r, "time"))), num(amt), num(px), side])
        if key in seen:
            continue
        seen.add(key)
        bq = amt / px if unit == quote and px else amt
        qq = amt if unit == quote else amt * px
        trade_events(p, t, side, base, bq, quote, qq, money(g(_key(r, "fee"))), g(_key(r, "fee unit")) or quote, account, earliest)
    p.warnings.append("OKX: times are read as UTC. Export with the UTC time zone for exact dates.")
    return p


def parse_bybit(df: pd.DataFrame, account: str) -> Parsed:
    p = Parsed(source="Bybit")
    recs = df.to_dict("records")
    tk = next((k for k in df.columns if re.match(r"(timestamp|filled time|time)", k, re.I)), None)
    times = [parse_loose(r.get(tk, ""), header_offset(tk)) for r in recs]
    earliest = _earliest(times)
    for r, t in zip(recs, times):
        g = lambda n: r.get(col(df, n), "") if col(df, n) else ""
        base, quote = split_pair(g("Spot Pairs") or g("Symbol"))
        side = str(g("Direction") or g("Side")).strip().lower()
        q, v = abs(money(g("Filled Quantity") or g("Filled Qty"))), abs(money(g("Filled Value")))
        fk, fck = _key(r, "fees|trading fee|exec fee|fee"), _key(r, "feecoin|fee coin|fee token|fee currency")
        if pd.isna(t) or side not in ("buy", "sell"):
            p.skip("row without date or side")
            continue
        trade_events(p, t, side, base, q, quote, q * money(g("Filled Price")) if np.isnan(v) else v,
                     money(r.get(fk, "")) if fk else 0.0, r.get(fck, "") if fck else quote, account, earliest)
    return p


def frame_like(rows: list[list[str]], must: list[str]) -> pd.DataFrame | None:
    """Like frame_from, with regex patterns for headers (some carry a time zone)."""
    for i, r in enumerate(rows[:40]):
        cols = [c.strip().lower() for c in r]
        if all(any(re.fullmatch(m, c) for c in cols) for m in must):
            hdr = [c.strip() for c in r]
            body = [x + [""] * (len(hdr) - len(x)) for x in rows[i + 1:] if any(c.strip() for c in x)]
            return pd.DataFrame([x[:len(hdr)] for x in body], columns=hdr)
    return None


def parse_file(name: str, data: bytes) -> Parsed:
    rows = read_any(data)
    if (w := find_wallet(rows)) is not None:
        return parse_wallet(rows, w, name)
    if (sw := find_solana(rows)) is not None:
        return parse_solana(rows, sw)
    if (df := frame_from(rows, {"timestamp", "transaction type", "asset"})) is not None:
        return parse_coinbase(df, "Coinbase")
    if (df := frame_from(rows, {"refid", "time", "type", "asset", "amount"})) is not None:
        return parse_kraken(df, "Kraken")
    if (df := frame_from(rows, {"pair", "side", "executed"})) is not None or \
       (df := frame_from(rows, {"market", "type", "amount", "total"})) is not None:
        acc = "Binance.US" if "us" in name.lower() else "Binance"
        return parse_binance(df, acc)
    if (df := frame_from(rows, {"timestamp (utc)", "transaction kind", "currency", "amount"})) is not None:
        return parse_cryptocom(df, "Crypto.com")
    if (df := frame_from(rows, {"date", "time (utc)", "type", "symbol"})) is not None:
        return parse_gemini(df, "Gemini")
    if (df := frame_from(rows, {"transaction type", "asset type", "asset amount"})) is not None:
        return parse_cashapp(df, "Cash App")
    if (df := frame_from(rows, {"origin currency", "destination currency", "destination amount"})) is not None:
        return parse_uphold(df, "Uphold")
    if (df := frame_from(rows, {"type", "datetime", "account", "amount", "value"})) is not None:
        return parse_bitstamp(df, "Bitstamp")
    if (df := frame_like(rows, ["symbol", "side", "filled amount", "filled volume"])) is not None:
        return parse_kucoin(df, "KuCoin")
    if (df := frame_like(rows, ["order id", "trade type", "symbol|instrument", "action|type", "trading unit|unit"])) is not None:
        return parse_okx(df, "OKX")
    if (df := frame_like(rows, ["spot pairs|symbol", "direction|side", "filled value", "filled quantity|filled qty"])) is not None:
        return parse_bybit(df, "Bybit")
    if (df := frame_from(rows, {"date", "type", "asset", "quantity"})) is not None and len(df) and re.fullmatch(
            r"buy|sell|income|reward|staking|interest|airdrop|mining|send|receive|deposit|withdrawal|purchase|sale|spend|"
            r"transfer in|transfer out|in|out|swap|trade|convert|exchange|margin|margin_pnl|perp|perpetual|futures|future|futures_pnl", str(df[col(df, "type")].iloc[0]).strip(), re.I):
        return parse_template(df, "My account")
    if (g := find_generic(rows)) is not None:
        return parse_generic(rows, g, guess_account(name))
    p = Parsed(source="Unknown")
    p.warnings.append(f"{name}: couldn't recognize this file. Use the transaction-history export from Coinbase, "
                      "Kraken (Ledgers), Binance, Gemini, Crypto.com, Cash App, Uphold, Bitstamp, KuCoin, OKX or Bybit, "
                      "a wallet export from Etherscan, or our template.")
    return p


# ================================================================ cost-basis engine
@dataclass
class Lot:
    qty: float
    cost: float          # total USD basis for qty
    acquired: pd.Timestamp
    missing: bool = False
    moved: bool = False  # transferred between accounts (never "covered" for Form 1099-DA)


def _pick_order(lots: list[Lot], method: str) -> list[int]:
    idx = list(range(len(lots)))
    if method == "LIFO":
        return sorted(idx, key=lambda i: lots[i].acquired, reverse=True)
    if method == "HIFO":
        return sorted(idx, key=lambda i: (lots[i].cost / lots[i].qty if lots[i].qty > EPS else 0), reverse=True)
    return sorted(idx, key=lambda i: lots[i].acquired)


def _take(lots: list[Lot], qty: float, method: str) -> tuple[list[tuple[Lot, float]], float]:
    """Remove qty from lots. Returns [(lot, qty_taken)] using copies of the taken parts, and the shortfall."""
    taken, left = [], qty
    for i in _pick_order(lots, method):
        if left <= EPS:
            break
        lot = lots[i]
        q = min(lot.qty, left)
        if q <= EPS:
            continue
        part_cost = lot.cost * q / lot.qty
        taken.append((Lot(q, part_cost, lot.acquired, lot.missing, lot.moved), q))
        lot.qty -= q
        lot.cost -= part_cost
        left -= q
    lots[:] = [l for l in lots if l.qty > EPS]
    return taken, max(left, 0.0)


TIME_ZONES = [("America/New_York", "Eastern (New York)"), ("America/Chicago", "Central (Chicago)"),
              ("America/Denver", "Mountain (Denver)"), ("America/Phoenix", "Arizona (Phoenix)"),
              ("America/Los_Angeles", "Pacific (Los Angeles)"), ("America/Anchorage", "Alaska"),
              ("Pacific/Honolulu", "Hawaii"), ("America/Puerto_Rico", "Puerto Rico"), ("UTC", "UTC (as in the files)")]


def to_time_zone(events: list[Event], tz: str) -> list[Event]:
    """Dates on the forms follow the taxpayer's own time zone: exchange files are mostly UTC, so a sale at 8 PM on
    Dec 31 in California is Jan 1 in UTC and would land in the wrong tax year. Rows with a date but no time
    (exactly midnight UTC, e.g. the template) keep the date as written."""
    if not tz or tz == "UTC":
        return events
    for e in events:
        t = e.time
        if pd.isna(t):
            continue
        t = t.tz_localize("UTC") if t.tzinfo is None else t
        u = t.tz_convert("UTC")
        e.time = (u.tz_localize(None).tz_localize(tz) if (u.hour, u.minute, u.second, u.microsecond) == (0, 0, 0, 0)
                  else t.tz_convert(tz))
    return events


def long_term(acquired: pd.Timestamp, sold: pd.Timestamp) -> bool:
    """Held more than one year: sold after the one-year anniversary date of the purchase (IRS Pub. 544)."""
    return sold.normalize() > (acquired.tz_convert(sold.tz) if acquired.tzinfo and sold.tzinfo else acquired).normalize() + pd.DateOffset(years=1)


def compute(events: list[Event], method: str = "FIFO", per_account: bool = True):
    """Returns (disposals, income, holdings, notes)."""
    evs = sorted(events, key=lambda e: (e.time, e.order, 0 if e.kind in ("buy", "income", "in") else 1))
    lots: dict[tuple[str, str], list[Lot]] = {}
    transit: dict[str, list[Lot]] = {}
    rows, income, notes = [], [], {"missing": 0, "unvalued": 0, "unmatched_in": 0, "futures": []}
    for e in evs:
        if e.kind == "pnl":
            v = e.usd
            if np.isnan(v):
                notes["unvalued"] += 1
                v = 0.0
            v = round(v, 2)
            if e.form == "6781":
                notes["futures"].append({"Date": e.time, "Description": e.note, "Gain or loss": v, "Account": e.account})
            else:
                rows.append({"Description": e.note or "Margin trading P&L", "Date acquired": "VARIOUS",
                             "Date sold": e.time.strftime("%m/%d/%Y"), "Proceeds": max(v, 0.0), "Cost basis": max(-v, 0.0),
                             "Gain or loss": v, "Term": "Short-term", "Account": e.account, "Asset": "", "Quantity": 0.0,
                             "Missing cost basis": "", "Note": "margin/futures P&L", "_sold": e.time, "_covered": False})
            continue
        key = (e.account if per_account else "All accounts", e.asset)
        book = lots.setdefault(key, [])
        if e.qty <= EPS:
            continue
        if e.kind in ("buy", "income"):
            cost = e.usd
            if np.isnan(cost):
                notes["unvalued"] += 1
                cost = 0.0
            book.append(Lot(e.qty, cost, e.time))
            if e.kind == "income":
                income.append({"Date received": e.time, "Asset": e.asset, "Quantity": e.qty,
                               "Value when received (USD)": cost, "Type": e.note, "Account": e.account})
        elif e.kind == "out":
            if per_account:                    # carry the coins' basis and dates to the next deposit
                taken, short = _take(book, e.qty, "FIFO")
                transit.setdefault(e.asset, []).extend(Lot(l.qty, l.cost, l.acquired, l.missing, True) for l, _ in taken)
        elif e.kind == "in":
            if per_account:
                pool = transit.setdefault(e.asset, [])
                taken, short = _take(pool, e.qty, "FIFO")
                book.extend(l for l, _ in taken)
                if short > EPS:                # came from outside: we don't know what was paid
                    book.append(Lot(short, 0.0, e.time, missing=True, moved=True))
                    notes["unmatched_in"] += 1
        elif e.kind == "sell":
            proceeds = e.usd
            if np.isnan(proceeds):
                notes["unvalued"] += 1
                proceeds = 0.0
            taken, short = _take(book, e.qty, method)
            if short > EPS:
                taken.append((Lot(short, 0.0, pd.NaT, missing=True, moved=True), short))
            for lot, q in taken:
                share = proceeds * q / e.qty
                lt = long_term(lot.acquired, e.time) if not pd.isna(lot.acquired) else False
                rows.append({
                    "Description": f"{q:.8g} {e.asset}",
                    "Date acquired": lot.acquired.strftime("%m/%d/%Y") if not pd.isna(lot.acquired) else "VARIOUS",
                    "Date sold": e.time.strftime("%m/%d/%Y"),
                    "Proceeds": round(share, 2), "Cost basis": round(lot.cost, 2),
                    "Gain or loss": round(round(share, 2) - round(lot.cost, 2), 2),   # (h) = (d) - (e) as printed
                    "Term": "Long-term" if lt else "Short-term",
                    "Account": e.account, "Asset": e.asset, "Quantity": q,
                    "Missing cost basis": "YES" if lot.missing else "",
                    "Note": e.note, "_sold": e.time,
                    # covered for Form 1099-DA: acquired on/after Jan 1 2026 and never moved out of this account
                    "_covered": bool(per_account and not lot.missing and not lot.moved and not pd.isna(lot.acquired)
                                     and lot.acquired >= COVERED_FROM),
                })
                notes["missing"] += bool(lot.missing)
    for r in rows:
        r["NFT"] = "YES" if str(r["Asset"]).startswith("NFT:") else ""
    hold = []
    for (acc, asset), book in lots.items():
        q, c = sum(l.qty for l in book), sum(l.cost for l in book)
        if q > 1e-8:
            hold.append({"Account": acc, "Asset": asset, "Quantity": q, "Cost basis (USD)": c,
                         "Average cost": c / q, "Missing cost basis": "YES" if any(l.missing for l in book) else ""})
    for asset, pool in transit.items():
        q, c = sum(l.qty for l in pool), sum(l.cost for l in pool)
        if q > 1e-8:
            hold.append({"Account": "Sent out (not matched to a deposit)", "Asset": asset, "Quantity": q,
                         "Cost basis (USD)": c, "Average cost": c / q, "Missing cost basis": ""})
    return pd.DataFrame(rows), pd.DataFrame(income), pd.DataFrame(hold), notes


SAMPLES = ["wallet-transactions.csv", "wallet-token-transfers.csv", "wallet-nft-transfers.csv", "wallet-pool-lending.csv",
           "kraken-margin-ledgers.csv", "template-swaps-nft-futures.csv"]


def template_full_csv() -> bytes:
    """Every row type, with the extra columns for swaps."""
    return ("date,type,asset,quantity,total_usd,fee_usd,account,to_asset,to_quantity\n"
            "2025-01-15 10:00,buy,ETH,1,2000,5,MetaMask,,\n"
            "2025-02-03 18:20,swap,ETH,0.5,1400,3,MetaMask,UNI,120\n"
            "2025-04-11 09:00,buy,NFT:MyCollection#42,1,600,,MetaMask,,\n"
            "2025-09-30 21:15,sell,NFT:MyCollection#42,1,900,20,MetaMask,,\n"
            "2025-06-30 16:00,margin,BTC,,-120.50,,Kraken,,\n"
            "2025-12-31 23:59,futures,BTC,,850,,Coinbase futures,,\n"
            "2025-11-02 12:00,perpetual,ETH,,-60,,Offshore exchange,,\n").encode()


def template_csv() -> bytes:
    return ("date,type,asset,quantity,total_usd,fee_usd,account\n"
            "2025-01-15 10:00,buy,BTC,0.05,2100,5,Coinbase\n"
            "2025-03-02 14:30,income,ETH,0.01,22,,Coinbase\n"
            "2025-11-20 09:15,sell,BTC,0.02,1800,4,Coinbase\n"
            "2025-12-01 12:00,send,BTC,0.01,,,Coinbase\n"
            "2025-12-01 12:30,receive,BTC,0.01,,,Ledger wallet\n").encode()


# ================================================================ IRS forms (Form 8949 boxes, Schedule D, statement PDF)
BOX = {"Short": {"reported": "G", "notreported": "H", "none": "I"}, "Long": {"reported": "J", "notreported": "K", "none": "L"}}
BOX_TEXT = {
    "G": "Short-term transactions reported on Form(s) 1099-DA showing basis was reported to the IRS",
    "H": "Short-term transactions reported on Form(s) 1099-DA showing basis was not reported to the IRS",
    "I": "Short-term digital asset transactions not reported to you on Form 1099-DA or Form 1099-B",
    "J": "Long-term transactions reported on Form(s) 1099-DA showing basis was reported to the IRS",
    "K": "Long-term transactions reported on Form(s) 1099-DA showing basis was not reported to the IRS",
    "L": "Long-term digital asset transactions not reported to you on Form 1099-DA or Form 1099-B",
    "C": "Short-term transactions not reported to you on Form 1099-B",
    "F": "Long-term transactions not reported to you on Form 1099-B"}
SCHED_D_LINE = {"G": "1b", "H": "2", "I": "3", "J": "8b", "K": "9", "L": "10", "C": "3", "F": "10"}
US_BROKERS = {"Coinbase", "Kraken", "Binance.US", "Gemini", "Crypto.com", "Cash App", "Robinhood", "PayPal", "Uphold", "Bitstamp"}
DA_CHOICES = {"auto": "Yes: sort each sale by covered / noncovered (recommended)",
              "notreported": "Yes, and basis was NOT reported to the IRS",
              "reported": "Yes, and basis WAS reported to the IRS",
              "none": "No Form 1099-DA (wallet, non-US exchange...)"}


def box_for(term: str, covered: bool, status: str, year: int) -> str:
    """Form 8949 box. Boxes G-L exist from tax year 2025; earlier years used C (short) / F (long).
    status 'auto' (2026+): covered sales -> basis reported (G/J), others -> not reported (H/K)."""
    long_ = term == "Long-term"
    if year and year < 2025:
        return "F" if long_ else "C"
    st_ = status or "none"
    if st_ == "auto":
        st_ = "reported" if (year >= 2026 and covered) else "notreported"
    return BOX["Long" if long_ else "Short"][st_]


def assign_boxes(g: pd.DataFrame, status: dict, year: int) -> pd.DataFrame:
    g = g.copy()
    g["Box"] = [box_for(t, c, status.get(a, "none"), year) for t, c, a in zip(g["Term"], g["_covered"], g["Account"])]
    g["1099-DA"] = ["covered" if b in "GJ" else "noncovered" if b in "HK" else "not reported" for b in g["Box"]]
    return g


def schedule_d(g: pd.DataFrame) -> pd.DataFrame:
    if not len(g):
        return pd.DataFrame(columns=["Box", "Schedule D line", "Proceeds", "Cost basis", "Gain or loss", "Sales"])
    t = g.groupby("Box").agg(Proceeds=("Proceeds", "sum"), **{"Cost basis": ("Cost basis", "sum")},
                             **{"Gain or loss": ("Gain or loss", "sum")}, Sales=("Proceeds", "size")).reset_index()
    t.insert(1, "Schedule D line", t["Box"].map(SCHED_D_LINE))
    for c in ("Proceeds", "Cost basis", "Gain or loss"):
        t[c] = t[c].round(2)
    return t.sort_values("Box")


# ---------------------------------------------------------------- tax-software exports
# TXF (Tax Exchange Format V042), read by TurboTax Desktop. Reference numbers for Form 8949 detail lines:
# short-term box A/B/C = 321/711/712, long-term box D/E/F = 323/713/714. TXF has no digital-asset (1099-DA) fields yet,
# so boxes G-L map to their 1099-B twins and the user ticks "digital asset" after import.
TXF_CODE = {"G": 321, "H": 711, "I": 712, "J": 323, "K": 713, "L": 714, "C": 712, "F": 714}


def turbotax_csv(g: pd.DataFrame) -> bytes:
    """Gain/loss CSV in the five-column layout TurboTax's crypto upload reads."""
    # margin/futures P&L rows have no coin and "VARIOUS" as acquired date: use the description and the sale date
    name = g["Asset"].astype(str).where(g["Asset"].astype(str).str.len() > 0, g["Description"].astype(str))
    bought = g["Date acquired"].where(g["Date acquired"] != "VARIOUS", g["Date sold"])
    out = pd.DataFrame({"Currency Name": name, "Purchase Date": bought,
                        "Cost Basis": g["Cost basis"].round(2), "Date Sold": g["Date sold"],
                        "Proceeds": g["Proceeds"].round(2)})
    return out.to_csv(index=False, float_format="%.2f").encode()


def txf_file(g: pd.DataFrame, today: pd.Timestamp | None = None) -> bytes:
    today = today or pd.Timestamp.now()
    lines = ["V042", "AGainGauge", "D" + today.strftime("%m/%d/%Y"), "^"]
    for _, r in g.iterrows():
        lines += ["TD", f"N{TXF_CODE.get(r['Box'], 712)}", "C1", "L1", f"P{_latin(r['Description'])}",
                  f"D{r['Date acquired']}", f"D{r['Date sold']}", f"${r['Cost basis']:.2f}", f"${r['Proceeds']:.2f}", "^"]
    return ("\r\n".join(lines) + "\r\n").encode("latin-1", "replace")


def software_csv(g: pd.DataFrame) -> bytes:
    """Generic 1099-B style CSV for TaxAct, H&R Block, FreeTaxUSA and others (map the columns when importing)."""
    out = pd.DataFrame({"Description": g["Description"], "Date Acquired": g["Date acquired"], "Date Sold": g["Date sold"],
                        "Proceeds": g["Proceeds"].round(2), "Cost Basis": g["Cost basis"].round(2),
                        "Gain or Loss": g["Gain or loss"].round(2), "Term": g["Term"], "Form 8949 Box": g["Box"]})
    return out.to_csv(index=False, float_format="%.2f").encode()


def _latin(s) -> str:
    return str(s).encode("latin-1", "replace").decode("latin-1")


_COLS = (("(a) Description of property", 150, "L"), ("(b) Date acquired", 70, "L"), ("(c) Date sold or disposed of", 80, "L"),
         ("(d) Proceeds (sales price)", 95, "R"), ("(e) Cost or other basis", 95, "R"), ("(f) Code(s)", 45, "C"),
         ("(g) Adjustment", 70, "R"), ("(h) Gain or (loss)", 95, "R"))


def _sales_table(pdf, rows: pd.DataFrame, L, m) -> None:
    """Form 8949 detail rows drawn cell by cell: same layout as an fpdf table, ~10x faster on big files.
    Column headings repeat at the top of every page."""
    pad, lh = 3, 11
    bottom = pdf.h - 40

    def headings():
        y, x0 = pdf.get_y(), pdf.l_margin
        hgt = 2 * lh + 2 * pad
        pdf.set_fill_color(14, 59, 46)
        pdf.set_draw_color(190, 200, 195)
        pdf.rect(x0, y, sum(w for _, w, _ in _COLS), hgt, "DF")
        pdf.set_text_color(255)
        pdf.set_font("helvetica", "B", 8.5)
        x = x0
        for txt, w, a in _COLS:
            pdf.set_xy(x + pad, y + pad)
            pdf.multi_cell(w - 2 * pad, lh, txt, align=a, new_x="RIGHT", new_y="TOP")
            x += w
        pdf.set_xy(x0, y + hgt)
        pdf.set_text_color(0)
        pdf.set_font("helvetica", "", 8.5)

    def line(vals, bold=False, fill=None):
        desc = vals[0]
        w0 = _COLS[0][1] - 2 * pad
        lines = [desc] if pdf.get_string_width(desc) <= w0 else pdf.multi_cell(w0, lh, desc, dry_run=True, output="LINES")
        hgt = lh * len(lines) + 2 * pad
        if pdf.get_y() + hgt > bottom:
            pdf.add_page()
            headings()
            if bold:
                pdf.set_font("helvetica", "B", 8.5)
        y, x = pdf.get_y(), pdf.l_margin
        if fill:
            pdf.set_fill_color(*fill)
        for (txt, w, a), v in zip(_COLS, vals):
            pdf.rect(x, y, w, hgt, "DF" if fill else "D")
            if v:
                if len(lines) > 1 and v is desc:
                    pdf.set_xy(x + pad, y + pad)
                    pdf.multi_cell(w - 2 * pad, lh, v, align=a, new_x="RIGHT", new_y="TOP")
                else:
                    pdf.set_xy(x + pad, y + pad)
                    pdf.cell(w - 2 * pad, lh, v, align=a)
            x += w
        pdf.set_xy(pdf.l_margin, y + hgt)

    pdf.set_auto_page_break(False)
    if pdf.get_y() + 60 > bottom:
        pdf.add_page()
    headings()
    for d, a, sd, pr, cb, gl, miss in zip(rows["Description"], rows["Date acquired"], rows["Date sold"], rows["Proceeds"],
                                          rows["Cost basis"], rows["Gain or loss"], rows["Missing cost basis"]):
        line([_latin(str(d) + (" *" if miss == "YES" else "")), str(a), str(sd), m(pr), m(cb), "", "", m(gl)])
    pdf.set_font("helvetica", "B", 8.5)
    line(["Totals", "", "", m(L["Proceeds"]), m(L["Cost basis"]), "", "", m(L["Gain or loss"])], bold=True, fill=(238, 243, 240))
    pdf.set_font("helvetica", "", 8.5)
    pdf.set_auto_page_break(True, margin=40)


def statement_pdf(g: pd.DataFrame, sched: pd.DataFrame, year: int, name: str, method: str, per_acc: bool,
                  income_total: float, has_income: bool) -> bytes:
    """Form 8949 attached statement (Exception 2): a summary page, then one page per box with every sale."""
    from fpdf import FPDF
    from fpdf.fonts import FontFace

    def m(x):
        return f"({abs(x):,.2f})" if x < 0 else f"{x:,.2f}"

    pdf = FPDF(orientation="L", unit="pt", format="letter")
    pdf.set_auto_page_break(True, margin=40)
    pdf.set_margins(40, 36, 40)
    head = FontFace(emphasis="BOLD", color=(255, 255, 255), fill_color=(14, 59, 46))

    def header(title):
        pdf.add_page()
        pdf.set_font("helvetica", "B", 14)
        pdf.cell(0, 18, _latin(title), new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("helvetica", "", 9.5)
        pdf.cell(360, 14, _latin(f"Name(s) shown on return: {name or '______________________________'}"))
        pdf.cell(0, 14, "Social security number: ____________________ (write in)", align="R", new_x="LMARGIN", new_y="NEXT")
        pdf.ln(4)

    header(f"Crypto tax summary, tax year {year}")
    pdf.set_font("helvetica", "", 10)
    pdf.cell(0, 14, f"Cost-basis method: {method}. Cost basis tracked {'per exchange/wallet' if per_acc else 'with all accounts pooled'}.",
             new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)
    pdf.set_font("helvetica", "", 9)
    with pdf.table(col_widths=(40, 270, 55, 85, 95, 85, 40), headings_style=head, line_height=13, padding=4,
                   text_align=("LEFT", "LEFT", "LEFT", "RIGHT", "RIGHT", "RIGHT", "RIGHT")) as t:
        t.row(["Box", "Description", "Sched. D line", "(d) Proceeds", "(e) Cost or other basis", "(h) Gain or (loss)", "Sales"])
        for _, r in sched.iterrows():
            t.row([r["Box"], BOX_TEXT[r["Box"]], r["Schedule D line"], m(r["Proceeds"]), m(r["Cost basis"]),
                   m(r["Gain or loss"]), str(int(r["Sales"]))])
        t.row(["", "Total", "", m(sched["Proceeds"].sum()), m(sched["Cost basis"].sum()), m(sched["Gain or loss"].sum()),
               str(int(sched["Sales"].sum()))], style=FontFace(emphasis="BOLD", fill_color=(238, 243, 240)))
    pdf.ln(10)
    st_g = g.loc[g["Term"] == "Short-term", "Gain or loss"].sum() if len(g) else 0.0
    lt_g = g.loc[g["Term"] == "Long-term", "Gain or loss"].sum() if len(g) else 0.0

    def para(txt, bold=False, size=10):
        pdf.set_font("helvetica", "B" if bold else "", size)
        pdf.multi_cell(0, 13, _latin(txt), new_x="LMARGIN", new_y="NEXT")
        pdf.ln(3)

    para(f"Short-term gain or (loss): {m(st_g)}     Long-term gain or (loss): {m(lt_g)}", bold=True)
    para(f"Form 1040 digital asset question: {'Yes' if len(g) or has_income else 'No'}.")
    if has_income:
        line = "line 8v" if year < 2026 else f"line 8v on the 2025 form; confirm the line on your {year} form"
        para(f"Schedule 1 (Form 1040), digital assets received as ordinary income ({line}): {m(income_total)} "
             "(staking and rewards, valued when received).")
    if year >= 2026:
        para(f"From {year}, Form 1099-DA reports cost for covered coins (acquired on or after Jan 1, 2026 and held at the "
             "same exchange): those sales are in box G or J here, the rest in H or K. Match each sale to your 1099-DA, "
             "which marks it covered or noncovered.")
    n_missing = int((g["Missing cost basis"] == "YES").sum()) if len(g) else 0
    if n_missing:
        para(f"WARNING: {n_missing} sale row(s) marked * have missing cost basis, shown as 0.00. Find the original "
             "purchase records before filing.", bold=True)
    para('How to use this statement: on Form 8949, for each box above, enter one row with the description "See attached '
         'statement" and the totals shown, check that box, and attach the pages that follow (Form 8949 instructions, '
         "Exception 2). Carry the totals to the Schedule D lines shown. If a Form 1099-DA shows different proceeds, your "
         "tax preparer may need an adjustment in columns (f) and (g).")
    pdf.set_text_color(110)
    para("Prepared with GainGauge / Strategy Checker from transaction files supplied by the taxpayer. Not tax advice: "
         "review with a qualified tax professional before filing.", size=8.5)
    pdf.set_text_color(0)

    for _, L in sched.iterrows():
        b = L["Box"]
        part = "Part I, Short-Term" if b in "GHIC" else "Part II, Long-Term"
        header(f"Form 8949 ({year}): attached statement, {part}")
        pdf.set_font("helvetica", "B", 10)
        pdf.multi_cell(0, 13, _latin(f"Box {b} checked: {BOX_TEXT[b]}"), new_x="LMARGIN", new_y="NEXT")
        pdf.ln(4)
        rows = g[g["Box"] == b]
        _sales_table(pdf, rows, L, m)
        if (rows["Missing cost basis"] == "YES").any():
            pdf.set_font("helvetica", "", 8.5)
            pdf.cell(0, 14, "* Missing cost basis: shown as 0.00. Replace with the actual cost before filing.")
    n = pdf.page_no()
    pdf.set_auto_page_break(False)          # writing footers near the bottom must not start new pages
    for i in range(1, n + 1):
        pdf.page = i
        pdf.set_y(-26)
        pdf.set_font("helvetica", "", 8)
        pdf.set_text_color(120)
        pdf.cell(0, 10, f"Page {i} of {n} - Prepared with GainGauge - Not tax advice", align="C")
    return bytes(pdf.output())


# ================================================================ page
def _table(df: pd.DataFrame, fmt: dict) -> None:
    """st.dataframe with number formatting. Pandas Styler refuses tables over ~262k cells, so big tables
    (tens of thousands of sales) are formatted as text instead."""
    if df.size <= 200_000:
        st.dataframe(df.style.format(fmt), width="stretch", hide_index=True)
        return
    d = df.copy()
    for c, f in fmt.items():
        if c in d:
            d[c] = d[c].map(f if callable(f) else (lambda v, f=f: f.format(v) if pd.notna(v) else ""))
    st.dataframe(d, width="stretch", hide_index=True)


def usd(v) -> str:
    return "—" if v is None or (isinstance(v, float) and np.isnan(v)) else (f"-${abs(v):,.2f}" if v < 0 else f"${v:,.2f}")


def rows(n: int) -> str:
    return f"{n} row" + ("" if n == 1 else "s")


def _csv(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode()


# ================================================================ connection tabs
KEY_NOTE = ("🔒 Use a **read-only** key: view/query permissions only, **never trading or withdrawals**. "
            "Your key is used once for this import and is **never saved**. Delete it on the exchange "
            "afterwards if you like; your report stays until you close this page.")


def _take_keys(*names: str) -> None:
    """Form callback: move pasted keys out of the input boxes into a one-time slot, and blank the boxes."""
    st.session_state["_one_time"] = {n: st.session_state.get(n, "") for n in names}
    for n in names:
        st.session_state[n] = ""


def _one_time() -> dict:
    return st.session_state.pop("_one_time", None) or {}


def _run_import(label: str, sources: dict, fn) -> None:
    import connectors as cx
    bar = st.progress(0.0, text=f"Connecting to {label}…")
    try:
        p = fn(lambda frac, msg: bar.progress(min(max(frac, 0.0), 1.0), text=msg))
    except cx.ConnectError as e:
        bar.empty()
        st.error(str(e))
        return
    except Exception as e:
        bar.empty()
        st.error(f"Couldn't import from {label} ({type(e).__name__}). Please try again in a minute.")
        return
    bar.empty()
    sources[label] = p
    st.success(f"✓ {label}: {rows(len(p.events))} imported.")


def _coinbase_cfg():
    try:
        return st.secrets["coinbase_oauth"] if "coinbase_oauth" in st.secrets else None
    except Exception:
        return None


def _coinbase_tab() -> None:
    import connectors as cx
    cfg = _coinbase_cfg()
    st.write("Log in on **Coinbase.com** and approve **read-only** access (view accounts and transactions). "
             "We import your history and disconnect right away. No API key to copy.")
    if not cfg:
        st.info("Coinbase connection is coming soon. For now, use **Upload files** with the Coinbase "
                "transaction history CSV.")
        return
    st.link_button("Connect with Coinbase", cx.coinbase_auth_url(cfg["client_id"], cfg["client_secret"],
                                                                cfg["redirect_uri"]), type="primary")
    st.caption("Coinbase opens in a new tab and brings you back here when you approve.")


def _coinbase_return(sources: dict) -> None:
    import connectors as cx
    qp = st.query_params
    code, state = qp.get("code"), qp.get("state")
    if not code or not str(state or "").startswith("cb."):
        return
    cfg = _coinbase_cfg()
    for k in ("code", "state", "scope"):
        qp.pop(k, None)
    if not cfg or not cx.coinbase_state_ok(state, cfg["client_secret"]):
        st.error("That Coinbase link expired or wasn't valid. Please click Connect with Coinbase again.")
        return
    try:
        token = cx.coinbase_exchange(code, state, cfg["client_id"], cfg["client_secret"], cfg["redirect_uri"])
    except cx.ConnectError as e:
        st.error(str(e))
        return
    try:
        _run_import("Coinbase", sources, lambda prog: cx.coinbase_import(token, prog))
    finally:
        cx.coinbase_revoke(token, cfg["client_id"], cfg["client_secret"])


def _kraken_tab(sources: dict) -> None:
    import connectors as cx
    with st.expander("How to create a read-only Kraken key (2 minutes)", expanded=False):
        st.markdown("1. On **kraken.com**, go to **Settings** → **Connections & API** (or **API**) → **Create API key**.\n"
                    "2. Name it `GainGauge read-only`.\n"
                    "3. Turn on **only** these permissions: **Query Funds** and **Query Ledger Entries**. "
                    "Leave everything else off (no trading, no deposits, no withdrawals).\n"
                    "4. Click **Generate key**, then copy the **API Key** and the **Private Key** here.")
    with st.form("kraken_form"):
        st.text_input("API key", type="password", key="kr_k")
        st.text_input("Private key", type="password", key="kr_s")
        go = st.form_submit_button("Import from Kraken", type="primary", on_click=_take_keys, args=("kr_k", "kr_s"))
    st.caption(KEY_NOTE)
    if go:
        keys = _one_time()
        k, s_ = keys.get("kr_k", "").strip(), keys.get("kr_s", "").strip()
        if not k or not s_:
            st.warning("Paste both the API key and the private key.")
        else:
            _run_import("Kraken", sources, lambda prog: cx.kraken_import(k, s_, prog))


def _binance_tab(sources: dict) -> None:
    import connectors as cx
    with st.expander("How to create a read-only Binance.US key (2 minutes)", expanded=False):
        st.markdown("1. On **binance.us**, open your **Profile** → **API Management** → **Create API**.\n"
                    "2. Choose **System generated** (HMAC) and name it `GainGauge read-only`.\n"
                    "3. Keep **only Reading** enabled. Make sure **trading and withdrawals are off**.\n"
                    "4. Copy the **API Key** and **Secret Key** here.\n\n"
                    "Binance.com (international) can't be connected from the US. Use its Trade History CSV instead.")
    with st.form("binance_form"):
        st.text_input("API key", type="password", key="bn_k")
        st.text_input("Secret key", type="password", key="bn_s")
        extra = st.text_input("Coins you traded but no longer hold (optional)", placeholder="e.g. BTC, ETH, SOL")
        go = st.form_submit_button("Import from Binance.US", type="primary", on_click=_take_keys, args=("bn_k", "bn_s"))
    st.caption(KEY_NOTE + " Keys that can trade or withdraw are refused.")
    if go:
        keys = _one_time()
        k, s_ = keys.get("bn_k", "").strip(), keys.get("bn_s", "").strip()
        if not k or not s_:
            st.warning("Paste both the API key and the secret key.")
        else:
            _run_import("Binance.US", sources, lambda prog: cx.binanceus_import(k, s_, extra, prog))


def _wallet_tab(sources: dict) -> None:
    import connectors as cx
    st.write("Paste a **public address** from a self-custody wallet (Ledger, Trezor, MetaMask…). "
             "No key or login needed, and it can't move your coins.")
    with st.form("wallet_form", clear_on_submit=True):
        chain = st.radio("Network", ["Bitcoin", "Ethereum"], horizontal=True)
        addr = st.text_input("Wallet address", placeholder="bc1q… or 0x…")
        go = st.form_submit_button("Import wallet", type="primary")
    if go:
        addr = addr.strip()
        if not addr:
            st.warning("Paste a wallet address.")
            return
        label = f"{chain} {addr[:6]}…{addr[-4:]}"
        fn = cx.btc_import if chain == "Bitcoin" else cx.eth_import
        _run_import(label, sources, lambda prog: fn(addr, prog))


def _signin_options(logged_in, login, login_email) -> None:
    """Before buying: sign in with Google, or with any email by one-time code when that is set up."""
    if logged_in or not login:
        return
    if login_email:
        st.markdown("**Sign in to buy** with Google, or with any email (Yahoo, Outlook, iCloud...). Use the email you'll pay with.")
        st.button("✉️ Continue with email", key="tax_login_email", on_click=login_email)
    else:
        st.caption("Sign in with Google to buy, using the email you'll pay with. No Gmail? Create a free Google account "
                   "with your current email (Yahoo, Outlook, iCloud...) at "
                   "[accounts.google.com/signup](https://accounts.google.com/signup) and choose \"Use my current email address instead\".")


def _past_year_panel(plan, plans, n_tx, year, over, logged_in, links, email, login) -> None:
    """Earlier tax years: a one-time purchase per year, sized by that year's transactions."""
    if over:
        st.warning(f"Your {year} history has **{n_tx:,} transactions**, more than the {plans[plan]['name']} purchase for "
                   f"{year} covers ({plans[plan]['limit']:,}).")
    _promo_banner()
    st.info(f"🔒 **{year} is an earlier tax year.** Yearly plans cover the year you're filing now; each earlier year "
            f"is a one-time purchase (no renewal), useful for amending with Form 1040-X. When you pay, pick **{year}** in "
            f"the **Tax year** box.")
    fit = next((p for p, v in plans.items() if v["limit"] is None or n_tx <= v["limit"]), None)
    items = list(plans.items())
    for i in range(0, len(items), 3):
        for col, (p, v) in zip(st.columns(3), items[i:i + 3]):
            with col.container(border=True):
                st.markdown(f"**{v['name']} · {year}**" + (" ⭐ fits you" if p == fit else ""))
                st.markdown(f"### {v.get('past_price', v['price'].split('/')[0])}")
                save = "" if v.get("past_cents", 0) >= int(v.get("cents", 0)) else \
                    f" · {round(100 - 100 * v['past_cents'] / v['cents'])}% off"
                st.caption(f"one time · up to {v['limit']:,} transactions{save}")
                ok = n_tx <= v["limit"]
                if plan != "free" and p == plan:
                    st.caption(f"Your {year} purchase")
                elif logged_in and links.get(p):
                    st.link_button("Buy " + str(year) if ok else "Too small for your file", buy_link(links[p], email),
                                   type="primary" if p == fit else "secondary", use_container_width=True, disabled=not ok)
                elif not logged_in and login:
                    st.button("Sign in with Google", key=f"buyp_{p}", on_click=login, use_container_width=True,
                              type="primary" if p == fit else "secondary")
                else:
                    st.caption("Coming soon: email support@getgaingauge.com")
    st.caption(f"Already paid for {year}? Refresh in a minute. Pay with the same email you sign in with.")


def _upgrade_panel(plan, plans, n_tx, year, over, logged_in, links, email, login) -> None:
    _promo_banner()
    if over:
        st.warning(f"Your {year} history has **{n_tx:,} transactions**, more than your {plans[plan]['name']} plan covers "
                   f"({plans[plan]['limit']:,}). Upgrade to download your forms.")
    else:
        st.info("🔒 The Form 8949 PDF, every sale and the CSV downloads come with a yearly tax plan.")
    fit = next((p for p, v in plans.items() if v["limit"] is None or n_tx <= v["limit"]), None)
    order = ["free"] + list(plans)
    items = list(plans.items())
    for i in range(0, len(items), 3):
        for col, (p, v) in zip(st.columns(3), items[i:i + 3]):
            with col.container(border=True):
                st.markdown(f"**{v['name']}**" + (" ⭐ fits you" if p == fit else ""))
                st.markdown(f"### {v['price'].split('/')[0]}")
                st.caption("per year · " + ("unlimited transactions" if v["limit"] is None else f"up to {v['limit']:,} transactions"))
                ok = v["limit"] is None or n_tx <= v["limit"]
                if plan != "free" and order.index(p) <= order.index(plan):
                    st.caption("Your current plan" if p == plan else "Included")
                elif logged_in and links.get(p):
                    st.link_button("Choose" if ok else "Too small for your file", buy_link(links[p], email),
                                   type="primary" if p == fit else "secondary", use_container_width=True, disabled=not ok)
                elif not logged_in and login:
                    st.button("Sign in with Google", key=f"buy_{p}", on_click=login, use_container_width=True,
                              type="primary" if p == fit else "secondary")
                else:
                    st.caption("Coming soon")
    if fit is None:
        st.caption(f"More than {max(v['limit'] for v in plans.values()):,} transactions? Email support@getgaingauge.com.")
    st.caption("Already paid? Refresh in a minute. Pay with the same email you sign in with.")




# Holiday offer: 10% off every plan until Dec 31, 2026, 11:59 PM Pacific (Stripe promotion code, prefilled at checkout)
PROMO_CODE, PROMO_END = "HOLIDAY10", datetime(2027, 1, 1, 8, 0)   # UTC


def promo_code() -> str:
    return PROMO_CODE if datetime.utcnow() < PROMO_END else ""


def buy_link(link: str, email: str) -> str:
    url = attribution.pay_link(link, email)
    code = promo_code()
    if url and code:
        url += ("&" if "?" in url else "?") + "prefilled_promo_code=" + code
    return url


def _promo_banner() -> None:
    if promo_code():
        st.success(f"🎉 **Holiday offer: 10% off any plan through Dec 31** with code **{PROMO_CODE}**, already filled in at checkout.")


def covered_years(today=None) -> set:
    """Tax years a yearly plan covers: the current year, plus last year until the October 15 extension deadline."""
    today = today or datetime.now().date()
    return {today.year} | ({today.year - 1} if (today.month, today.day) <= (10, 15) else set())


def render(plan: str = "free", plans: dict | None = None, logged_in: bool = True,
           links: dict | None = None, email: str = "", login=None, login_email=None, past: dict | None = None,
           past_links: dict | None = None, all_years: bool = False) -> None:
    st.title("🧾 GainGauge crypto tax report")
    st.write("Connect your exchanges or upload their history and get **profit or loss on every sale**, "
             "short-term vs long-term, plus staking and reward income, ready for your accountant or tax software.")
    st.info("🔒 **How your files are handled here:** this is GainGauge's report app, which builds your Form 8949 PDF. "
            "Add the same files you used on getgaingauge.com. They're processed in memory to make your report "
            "and are **not saved**; close the page and they're gone. Exchange connections are read-only.")
    sources: dict = st.session_state.setdefault("tax_sources", {})
    _coinbase_return(sources)

    st.subheader("1. Add your accounts")
    t_up, t_cb, t_kr, t_bn, t_w = st.tabs(["📁 Upload files", "Coinbase", "Kraken", "Binance.US", "Wallet address"])
    with t_up:
        with st.expander("📥 How to download your history from each exchange"):
            st.markdown(
                "- **Coinbase:** Profile → **Statements** (or Taxes → Documents) → **Transaction history** → "
                "All time, All assets → **Generate report (CSV)**.\n"
                "- **Kraken:** **Documents** → **Export** → choose **Ledgers**, all time → download and unzip.\n"
                "- **Binance / Binance.US:** **Orders** → **Spot Order** → **Trade History** → **Export** (CSV).\n"
                "- **Gemini:** **Transaction History** → download the **.xlsx**, open it and **Save As → CSV**.\n"
                "- **Crypto.com App:** **Accounts** → history icon → **Export** → **Crypto Wallet** (CSV).\n"
                "- **Cash App:** on the web at cash.app → **Statements** → **Export CSV**.\n"
                "- **Solana wallets (Phantom, Solflare…):** your address on **solscan.io** → **Transfers** → "
                "**Export CSV**, all dates (new: check a few rows).\n"
                "- **Uphold:** **Activity** → download icon → **Transaction history** (CSV).\n"
                "- **Bitstamp:** **Transactions** → **Export** → All (CSV).\n"
                "- **KuCoin:** **Orders → Spot Trade History → Export** → Spot Orders → **Filled Orders** (CSV).\n"
                "- **OKX:** **Assets → Order center → Trading history → Download** (CSV), UTC time zone.\n"
                "- **Bybit:** **Orders → Spot Order → Trade History → Export** (CSV).\n"
                "- **Robinhood, PayPal and others:** export the crypto transaction history as CSV; we match the "
                "columns automatically (check a few rows).\n"
                "- **MetaMask and other Ethereum-type wallets (DeFi swaps, NFTs, pools, lending):** open your address on "
                "Etherscan or the network's own explorer (Basescan, Arbiscan, Optimistic Etherscan, Polygonscan, BscScan for "
                "BNB Chain, Snowscan for Avalanche, Lineascan, Scrollscan) and use **Download CSV Export** on each tab: "
                "Transactions, Internal Transactions, Token Transfers and NFT Transfers. Add them all; we join a swap across "
                "files by transaction. Pool deposits and withdrawals count as trades; Aave, Spark and Compound III interest "
                "counts as income when withdrawn.\n"
                "- **Margin and futures:** Kraken margin results come with the Ledgers file. For other exchanges, add one "
                "template row per closed position with type `margin`, `perpetual` or `futures` (regulated US futures, "
                "Form 6781) and the profit or loss in total_usd.\n"
                "- **Anything else** (other exchanges, wallets): fill in our template.\n\n"
                "Add **all** your exchanges, including past years, so every sale can be matched to the coins "
                "it came from.")
            st.download_button("Download template", template_full_csv(), "crypto_tax_template.csv", "text/csv")
        files = st.file_uploader("Transaction history CSV files (you can pick several)", type=["csv"],
                                 accept_multiple_files=True, key="tax_files")
        example = st.checkbox("No files handy? Use an example", key="tax_example")
        example2 = st.checkbox("Use a DeFi & NFT example (sample wallets with a pool and lending, Kraken margin, futures)", key="tax_example2")
    with t_cb:
        _coinbase_tab()
    with t_kr:
        _kraken_tab(sources)
    with t_bn:
        _binance_tab(sources)
    with t_w:
        _wallet_tab(sources)

    if sources:
        st.markdown("**Connected:**")
        for name in list(sources):
            a, b = st.columns([5, 1])
            a.caption(f"🔗 {name}: {rows(len(sources[name].events))} imported")
            if b.button("Remove", key=f"rm_{name}"):
                sources.pop(name)
                st.rerun()

    st.subheader("2. Your report")
    c1, c2, c3 = st.columns(3)
    method = METHODS[c1.selectbox("Cost-basis method", list(METHODS), key="tax_method",
                                  help="FIFO is the IRS default if you don't pick specific coins. HIFO usually "
                                       "gives the lowest gains, but you need records that identify which coins you sold. "
                                       "Use the same method your exchange reports, and keep it consistent.")]
    try:
        _here = str(st.context.timezone or "")
    except Exception:
        _here = ""
    _zones = dict(TIME_ZONES)
    if _here and _here not in _zones:
        _zones = {_here: _here.replace("_", " ") + " (this computer)", **_zones}
    _keys = list(_zones)
    tz = c3.selectbox("Your time zone", _keys, format_func=lambda z: _zones[z], key="tax_tz",
                      index=_keys.index(_here) if _here in _keys else _keys.index("America/New_York"),
                      help="Exchange files are mostly in UTC. A sale late on Dec 31 belongs to the tax year in "
                           "your own time zone, so dates on your forms use this zone.")
    per_acc = c2.toggle("Track cost basis per exchange", value=True, key="tax_per_acc",
                        help="Since 2025 the IRS expects cost basis to be tracked wallet by wallet (each exchange "
                             "account separately). Turn off only for years before 2025 if you used one pool.")

    parsed: list[tuple[str, Parsed]] = list(sources.items())
    if example:
        parsed.append(("example.csv", parse_file("example.csv", template_csv())))
    if example2:
        here = Path(__file__).resolve().parent / "samples"
        for n in SAMPLES:
            if (here / n).exists():
                parsed.append((f"example-{n}", parse_file(n, (here / n).read_bytes())))
    for f in files or []:
        try:
            parsed.append((f.name, _parse_cached(f.name, f.getvalue())))
        except Exception as e:
            st.error(f"{f.name}: couldn't read this file ({e}).")
    if not parsed:
        st.info("Connect an account or upload a file to see your report.")
        st.caption(DISCLAIMER)
        return

    events = to_time_zone(all_events([p for _, p in parsed]), tz)
    for name, p in parsed:
        n_sk = sum(p.skipped.values())
        st.caption(f"✓ **{name}** read as **{p.source}**: "
                   + (f"{len(p.legs):,} coin movements (joined with your other wallet files)" if p.legs is not None
                      else f"{rows(len(p.events))} with buys, sales, rewards or transfers")
                   + (f", {rows(n_sk)} skipped" if n_sk else ""))
        if p.skipped:
            with st.expander(f"Skipped rows in {name}"):
                st.write(pd.Series(p.skipped, name="rows"))
        for w in dict.fromkeys(p.warnings):
            st.warning(w)
    if not events:
        st.warning("No buys, sells or rewards found yet.")
        return

    gains, income, hold, notes = compute(events, method, per_acc)
    years = sorted({t.year for t in (list(gains["_sold"]) if len(gains) else [])}
                   | {t.year for t in (list(income["Date received"]) if len(income) else [])}
                   | {f["Date"].year for f in notes["futures"]}, reverse=True)
    if not years:
        st.info("No sales or income yet, so there's nothing taxable. Your holdings are below.")
        year = None
    else:
        year = st.selectbox("Tax year", years, key="tax_year")
    g = gains[gains["_sold"].dt.year == year] if year and len(gains) else gains.iloc[0:0]
    inc = income[income["Date received"].dt.year == year] if year and len(income) else income.iloc[0:0]

    # ---- plan and transaction limit (transactions = buys, sales, rewards and transfers dated in the tax year)
    plans = plans or {}
    n_tx = sum(1 for e in events if year and e.time.year == year)
    # a yearly plan covers the year being filed; each earlier year is bought separately (one-time)
    past_year = bool(year) and not all_years and year not in covered_years()
    if past_year:
        plan = (past or {}).get(year, "free")
    limit = (plans.get(plan) or {}).get("limit") if plan != "free" else 0
    paid = plan != "free"
    over = paid and limit is not None and n_tx > limit
    full = paid and not over

    # ---- Form 1099-DA per account -> Form 8949 boxes
    status = st.session_state.setdefault("tax_da", {})
    accounts = list(dict.fromkeys(g["Account"])) if len(g) else []
    for a_ in accounts:
        status.setdefault(f"{year}|{a_}", "none" if a_ not in US_BROKERS else ("auto" if year >= 2026 else "notreported"))
    if year and year >= 2025 and accounts:
        with st.expander("📄 Did you get a Form 1099-DA? (decides the Form 8949 box)", expanded=False):
            st.caption("From 2026, exchanges report your cost on Form 1099-DA for **covered** coins: bought on or after "
                       "January 1, 2026 and kept on that exchange. Older coins and coins you moved in are **noncovered**."
                       if year >= 2026 else
                       f"US exchanges send Form 1099-DA for {year} sales, usually without your cost (basis).")
            for a_ in accounts:
                opts = [k for k in DA_CHOICES if year >= 2026 or k != "auto"]
                k_ = f"{year}|{a_}"
                status[k_] = st.selectbox(a_, opts, index=opts.index(status[k_]) if status[k_] in opts else 0,
                                          format_func=DA_CHOICES.get, key=f"da_{k_}")
    if len(g):
        g = assign_boxes(g, {a_: status.get(f"{year}|{a_}", "none") for a_ in accounts}, year)
    sched = schedule_d(g)

    st.subheader(f"Summary {year or ''}")
    st_g = g.loc[g["Term"] == "Short-term", "Gain or loss"].sum() if len(g) else 0.0
    lt_g = g.loc[g["Term"] == "Long-term", "Gain or loss"].sum() if len(g) else 0.0
    inc_v = inc["Value when received (USD)"].sum() if len(inc) else 0.0
    a, b, c, d = st.columns(4)
    a.metric("Short-term", usd(st_g))
    b.metric("Long-term", usd(lt_g))
    c.metric("Total gain/loss", usd(st_g + lt_g))
    d.metric("Reward income", usd(inc_v))
    if year:
        st.caption(f"{n_tx:,} transactions in {year} · method {method} · {'per exchange' if per_acc else 'all accounts pooled'}")
    if notes["missing"]:
        st.warning(f"⚠️ {rows(notes['missing'])} of sales {'has' if notes['missing'] == 1 else 'have'} **missing cost basis** (shown as $0, which overstates your "
                   "gain). The coins probably came from another exchange or wallet: upload that file too, or add "
                   "the original purchase with the template.")
    if notes["unvalued"]:
        st.warning(f"⚠️ {rows(notes['unvalued'])} had no USD price available and {'was' if notes['unvalued'] == 1 else 'were'} "
                   "counted as $0. Refresh in a minute, or add the value with the template.")

    if len(sched):
        st.markdown("**Where it goes on your tax return**")
        _table(sched.assign(**{"Box": "Box " + sched["Box"], "Schedule D line": "Line " + sched["Schedule D line"]}),
               {"Proceeds": usd, "Cost basis": usd, "Gain or loss": usd})
        st.caption("Form 1040 digital asset question: **Yes**."
                   + (f" Schedule 1 (Form 1040), digital assets received as ordinary income: **{usd(inc_v)}**"
                      + (" (line 8v on the 2025 form)." if year >= 2026 else " (line 8v).") if len(inc) else ""))

    f6 = form_6781(notes["futures"], year) if year else {"rows": []}
    if f6["rows"]:
        st.markdown(f"**Form 6781 (regulated futures, Section 1256):** net {usd(f6['net'])}, split 60/40 whatever the "
                    f"holding time: **{usd(f6['short40'])}** short-term (Schedule D line 4) and **{usd(f6['long60'])}** "
                    "long-term (Schedule D line 11). These are not on Form 8949.")
        st.caption("For US-regulated futures, such as Coinbase futures. Offshore and on-chain perpetuals are not Section 1256 "
                   "contracts; enter them as type “perpetual” and they go on Form 8949.")
        _table(pd.DataFrame(f6["rows"]).assign(Date=lambda d: d["Date"].dt.strftime("%m/%d/%Y")), {"Gain or loss": usd})
    nft = g[g["NFT"] == "YES"] if len(g) and "NFT" in g.columns else g.iloc[0:0]
    if len(nft):
        st.info(f"🖼️ **NFTs:** {len(nft)} NFT sale{'s' if len(nft) != 1 else ''}, {usd(nft['Gain or loss'].sum())} gain or loss. "
                "The IRS may treat an NFT as a collectible (for example, digital art), with long-term gains taxed at up "
                "to 28%. Ask your tax pro which of yours are collectibles; they're marked in the NFT column.")

    show = ["Description", "Date acquired", "Date sold", "Proceeds", "Cost basis", "Gain or loss", "Term",
            "Box", "1099-DA", "Account", "Missing cost basis", "NFT", "Note"]
    fmt = {"Proceeds": usd, "Cost basis": usd, "Gain or loss": usd}
    st.subheader("Sales (Form 8949)")
    if len(g):
        view = g[show] if full else g[show].head(10)
        _table(view, fmt)
        if not full and len(g) > 10:
            st.caption(f"Showing 10 of {len(g)} sales.")
    else:
        st.write("No sales in this year.")

    if len(inc):
        st.subheader("Staking and reward income")
        _table(inc.assign(**{"Date received": inc["Date received"].dt.strftime("%m/%d/%Y")}),
               {"Value when received (USD)": usd, "Quantity": "{:.8g}"})

    st.subheader("What you still hold")
    if len(hold):
        h = hold.copy()
        prices = {}
        for coin in h["Asset"].unique():
            if not re.fullmatch(r"[A-Z0-9]{1,12}", str(coin)):     # NFTs and odd names: no market price
                prices[coin] = np.nan
                continue
            try:
                prices[coin] = ex.spot_price("Coinbase", coin)
            except Exception:
                prices[coin] = np.nan
        now_val = h["Asset"].map(prices).astype(float) * h["Quantity"]
        h["Value now"] = now_val.map(usd)
        h["Unrealized gain"] = (now_val - h["Cost basis (USD)"]).map(usd)
        _table(h, {"Quantity": "{:.8g}", "Cost basis (USD)": "${:,.2f}", "Average cost": "${:,.4g}"})
    else:
        st.write("Nothing left.")

    st.subheader("⬇️ Your tax forms")
    if full:
        name = st.text_input("Your name (printed on the PDF, optional)", key="tax_name")
        out = g[["Box", "Description", "Date acquired", "Date sold", "Proceeds", "Cost basis", "Gain or loss", "Term",
                 "Account", "1099-DA", "Missing cost basis"]] if len(g) else pd.DataFrame(columns=show)
        k0, k1, k2, k3 = st.columns(4)
        if len(g):
            pdf_key = (year, name, method, per_acc, round(float(inc_v), 2),
                       int(pd.util.hash_pandas_object(g[["Description", "Date acquired", "Date sold", "Proceeds",
                                                         "Cost basis", "Box"]], index=False).sum()))
            pages = len(g) // 29 + 2
            slot = k0.empty()
            cached = st.session_state.get("tax_pdf")
            pdf_bytes = cached[1] if cached and cached[0] == pdf_key else None
            if pdf_bytes is None and (len(g) <= 3000 or slot.button(f"Build Form 8949 PDF (about {pages:,} pages)",
                                                                     type="primary", use_container_width=True,
                                                                     key="tax_build_pdf")):
                with st.spinner(f"Building your {pages:,}-page Form 8949 statement"
                                + (". Big files can take a minute or two; keep this tab open." if len(g) > 3000 else "...")):
                    pdf_bytes = statement_pdf(g, sched, year, name, method, per_acc, inc_v, bool(len(inc)))
                st.session_state["tax_pdf"] = (pdf_key, pdf_bytes)
            if pdf_bytes is not None:
                slot.download_button("Form 8949 statement (PDF)", pdf_bytes, f"form8949_statement_{year}.pdf",
                                     "application/pdf", type="primary", use_container_width=True)
        k1.download_button("Sales (CSV)", _csv(out), f"form8949_sales_{year}.csv", "text/csv", use_container_width=True)
        k2.download_button("Income (CSV)", _csv(inc.assign(**{"Date received": inc["Date received"].dt.strftime("%m/%d/%Y")})
                                                 if len(inc) else inc), f"crypto_income_{year}.csv", "text/csv",
                           use_container_width=True)
        k3.download_button("Holdings (CSV)", _csv(hold), "crypto_holdings.csv", "text/csv", use_container_width=True)
        st.caption("On Form 8949, enter each box's totals with the description \"See attached statement\" and attach the PDF "
                   "(the IRS accepts an attached statement in the same format). Many tax programs can import the Sales CSV.")
        if len(g):
            st.markdown("**For your tax software**")
            t0, t1, t2 = st.columns(3)
            t0.download_button("TurboTax Desktop (.txf)", txf_file(g), f"gaingauge_turbotax_{year}.txf", "text/plain",
                               use_container_width=True)
            t1.download_button("TurboTax crypto upload (CSV)", turbotax_csv(g), f"gaingauge_turbotax_{year}.csv", "text/csv",
                               use_container_width=True)
            t2.download_button("H&R Block, TaxAct & others (CSV)", software_csv(g), f"gaingauge_8949_{year}.csv",
                               "text/csv", use_container_width=True)
            st.caption("Did GainGauge save you time? A one-sentence review helps other people trust it: "
                       "[send yours](mailto:support@getgaingauge.com?subject=My%20GainGauge%20review&body=In%20one%20sentence%3A%20"
                       "%0A%0AName%20or%20initials%20to%20show%20(or%20%22anonymous%22)%3A%20) and say how you'd like your name shown.")
            with st.expander("How to import into TurboTax, H&R Block or TaxAct"):
                st.markdown(
                    "- **TurboTax Desktop:** File → Import → From Accounting Software, and pick the **.txf** file. "
                    "The TXF format doesn't have 1099-DA fields yet, so open each imported sale and mark it as a digital "
                    "asset and check its Form 8949 box against this report.\n"
                    "- **TurboTax (crypto upload):** in the Investments section, choose to upload crypto from another "
                    "source and pick the **TurboTax crypto upload CSV**. TurboTax changes this screen often; if the upload "
                    "isn't offered, use the summary method below.\n"
                    "- **H&R Block, TaxAct, FreeTaxUSA and others:** use their 1099-B / crypto CSV import with the "
                    "**H&R Block, TaxAct & others CSV**, matching the column names when asked.\n"
                    "- **Works in every program (simplest):** add one entry per Form 8949 box using the totals in the "
                    "Schedule D table above, with the description \"See attached statement\", and attach the PDF.\n\n"
                    "Always compare the totals in your tax software with this report before you file.")
    else:
        if past_year:
            _signin_options(logged_in, login, login_email)
            _past_year_panel(plan, plans, n_tx, year, over, logged_in, past_links or {}, email, login)
        else:
            _signin_options(logged_in, login, login_email)
            _upgrade_panel(plan, plans, n_tx, year, over, logged_in, links or {}, email, login)

    st.divider()
    st.caption("How it works: every buy and reward creates a 'lot' with its cost; each sale uses up lots by the "
               "method you picked; held more than one year = long-term. Crypto-to-crypto trades count as a sale of "
               "one coin and a purchase of the other at market value. Stablecoins (USDC, USDT…) are treated as cash. "
               "Trades in euros, pounds and other currencies are valued at the coin's USD price that day. Wallet exports are "
               "joined by transaction, so a DeFi swap or NFT purchase becomes a sale of what you paid with. Margin results "
               "are short-term gains or losses; regulated futures go on Form 6781. Network fees for sending "
               "coins are counted as small sales. Rewards are income at their value when received. "
               + DISCLAIMER)
