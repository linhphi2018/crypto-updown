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
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import streamlit as st

import exchanges as ex

CASH = {"USD", "USDC", "USDT", "BUSD", "DAI", "PYUSD", "FDUSD", "USDP", "GUSD", "TUSD", "ZUSD"}
FIAT_OTHER = {"EUR", "GBP", "CAD", "AUD", "JPY", "CHF", "ZEUR", "ZGBP", "ZCAD", "ZAUD", "ZJPY", "CHF"}
METHODS = {"FIFO (first in, first out)": "FIFO", "HIFO (highest cost first)": "HIFO",
           "LIFO (last in, first out)": "LIFO"}
EPS = 1e-10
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


@dataclass
class Parsed:
    events: list[Event] = field(default_factory=list)
    skipped: dict[str, int] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    source: str = ""

    def skip(self, what: str):
        self.skipped[what] = self.skipped.get(what, 0) + 1


def norm_asset(a) -> str:
    a = str(a).strip().upper()
    a = re.sub(r"\.(S|F|M|B|P|HOLD)$", "", a)            # Kraken staking/earn variants: ETH2.S, DOT.F ...
    kraken = {"XXBT": "BTC", "XBT": "BTC", "XBT.M": "BTC", "XXDG": "DOGE", "XDG": "DOGE", "XETH": "ETH",
              "XXRP": "XRP", "XLTC": "LTC", "XXLM": "XLM", "XETC": "ETC", "XZEC": "ZEC", "XXMR": "XMR",
              "XREP": "REP", "XMLN": "MLN", "ZUSD": "USD", "ZEUR": "EUR", "ZGBP": "GBP", "ZCAD": "CAD",
              "ZJPY": "JPY", "ZAUD": "AUD", "ETH2": "ETH"}
    return kraken.get(a, a)


def money(x) -> float:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return np.nan
    s = str(x).strip().replace("$", "").replace(",", "").replace("USD", "").strip()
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
    t = pd.to_datetime(str(x).replace(" UTC", "").replace("UTC", "").strip(), utc=True, errors="coerce")
    return t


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
    for _, r in df.iterrows():
        t, ty = to_time(r[c_t]), str(r[c_ty]).strip().lower()
        a, q = norm_asset(r[c_a]), abs(money(r[c_q]))
        usd, fee = money(r[c_u]) if c_u else np.nan, money(r[c_f]) if c_f else 0.0
        fee = 0.0 if np.isnan(fee) else fee
        acc = str(r[c_acc]).strip() if c_acc and str(r[c_acc]).strip() else account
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
    for _, r in df.iterrows():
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
        if cur not in ("USD", "", "NAN") and ty not in CB_OUT | CB_IN | CB_IGNORE:
            p.skip(f"priced in {cur} (only USD is supported)")
            continue
        if a in CASH and ty not in ("convert",):
            p.skip("cash deposit/withdrawal (not taxable)")
            continue
        value = sub if not np.isnan(sub) else (px * q if not np.isnan(px) else np.nan)
        if ty in CB_BUY:
            cost = tot if not np.isnan(tot) else value + fee
            p.events.append(Event(t, "buy", a, q, cost, account))
        elif ty in CB_SELL:
            proceeds = tot if not np.isnan(tot) else value - fee
            if not np.isnan(tot) and not np.isnan(sub) and tot > sub:   # some exports show gross total for sells
                proceeds = sub - fee
            p.events.append(Event(t, "sell", a, q, proceeds, account))
        elif ty == "convert":
            m = re.search(r"converted\s+([\d.,]+)\s+(\w+)\s+to\s+([\d.,]+)\s+(\w+)", str(r[c_notes] if c_notes else ""), re.I)
            if not m:
                p.skip("convert without readable notes")
                continue
            q1, a1, q2, a2 = money(m.group(1)), norm_asset(m.group(2)), money(m.group(3)), norm_asset(m.group(4))
            gross = value if not np.isnan(value) else tot
            if a1 not in CASH:
                p.events.append(Event(t, "sell", a1, q1, gross - fee, account, f"convert to {a2}"))
            if a2 not in CASH:
                p.events.append(Event(t, "buy", a2, q2, gross - fee, account, f"convert from {a1}", order=-1))
        elif ty in CB_INCOME or "reward" in ty or "income" in ty:
            p.events.append(Event(t, "income", a, q, value, account, str(r[c_ty]).strip()))
        elif ty in CB_OUT:
            p.events.append(Event(t, "out", a, q, account=account))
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
        if tys & {"trade", "spend", "receive"}:
            given = g[g["_amt"] < 0]
            got = g[g["_amt"] > 0]
            if given.empty or got.empty:
                p.skip("trade with only one side")
                continue
            ga, gq, gfee = given["_a"].iloc[0], -given["_amt"].sum(), given["_fee"].sum()
            ra, rq, rfee = got["_a"].iloc[0], got["_amt"].sum(), got["_fee"].sum()
            if ga in FIAT_OTHER or ra in FIAT_OTHER:
                p.skip("trade in a non-USD currency (only USD is supported)")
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
                p.events.append(Event(r["_t"], "out", a, abs(amt) + fee, account=account))
            elif ty == "deposit":
                p.events.append(Event(r["_t"], "in", a, amt - fee, account=account))
            elif ty in ("transfer", "earn", "staking"):
                p.skip("move between Kraken wallets (not taxable)")
            else:
                p.skip(f"type '{ty}'")
    return p


def split_amount(s) -> tuple[float, str]:
    m = re.match(r"\s*([-\d.,eE]+)\s*([A-Za-z0-9]+)\s*$", str(s))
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
        if quote in FIAT_OTHER:
            p.skip("trade in a non-USD currency (only USD is supported)")
            continue
        fq = 0.0 if np.isnan(fq) else fq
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


def parse_file(name: str, data: bytes) -> Parsed:
    rows = read_any(data)
    if (df := frame_from(rows, {"timestamp", "transaction type", "asset"})) is not None:
        return parse_coinbase(df, "Coinbase")
    if (df := frame_from(rows, {"refid", "time", "type", "asset", "amount"})) is not None:
        return parse_kraken(df, "Kraken")
    if (df := frame_from(rows, {"pair", "side", "executed"})) is not None or \
       (df := frame_from(rows, {"market", "type", "amount", "total"})) is not None:
        acc = "Binance.US" if "us" in name.lower() else "Binance"
        return parse_binance(df, acc)
    if (df := frame_from(rows, {"date", "type", "asset", "quantity"})) is not None:
        return parse_template(df, "My account")
    p = Parsed(source="Unknown")
    p.warnings.append(f"{name}: couldn't recognize this file. Use the transaction-history export from Coinbase, "
                      "Kraken (Ledgers) or Binance (Trade History), or our template.")
    return p


# ================================================================ cost-basis engine
@dataclass
class Lot:
    qty: float
    cost: float          # total USD basis for qty
    acquired: pd.Timestamp
    missing: bool = False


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
        taken.append((Lot(q, part_cost, lot.acquired, lot.missing), q))
        lot.qty -= q
        lot.cost -= part_cost
        left -= q
    lots[:] = [l for l in lots if l.qty > EPS]
    return taken, max(left, 0.0)


def long_term(acquired: pd.Timestamp, sold: pd.Timestamp) -> bool:
    return sold > acquired + pd.DateOffset(years=1)


def compute(events: list[Event], method: str = "FIFO", per_account: bool = True):
    """Returns (disposals, income, holdings, notes)."""
    evs = sorted(events, key=lambda e: (e.time, e.order, 0 if e.kind in ("buy", "income", "in") else 1))
    lots: dict[tuple[str, str], list[Lot]] = {}
    transit: dict[str, list[Lot]] = {}
    rows, income, notes = [], [], {"missing": 0, "unvalued": 0, "unmatched_in": 0}
    for e in evs:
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
                transit.setdefault(e.asset, []).extend(l for l, _ in taken)
        elif e.kind == "in":
            if per_account:
                pool = transit.setdefault(e.asset, [])
                taken, short = _take(pool, e.qty, "FIFO")
                book.extend(l for l, _ in taken)
                if short > EPS:                # came from outside: we don't know what was paid
                    book.append(Lot(short, 0.0, e.time, missing=True))
                    notes["unmatched_in"] += 1
        elif e.kind == "sell":
            proceeds = e.usd
            if np.isnan(proceeds):
                notes["unvalued"] += 1
                proceeds = 0.0
            taken, short = _take(book, e.qty, method)
            if short > EPS:
                taken.append((Lot(short, 0.0, pd.NaT, missing=True), short))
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
                })
                notes["missing"] += bool(lot.missing)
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


def template_csv() -> bytes:
    return ("date,type,asset,quantity,total_usd,fee_usd,account\n"
            "2025-01-15 10:00,buy,BTC,0.05,2100,5,Coinbase\n"
            "2025-03-02 14:30,income,ETH,0.01,22,,Coinbase\n"
            "2025-11-20 09:15,sell,BTC,0.02,1800,4,Coinbase\n"
            "2025-12-01 12:00,send,BTC,0.01,,,Coinbase\n"
            "2025-12-01 12:30,receive,BTC,0.01,,,Ledger wallet\n").encode()


# ================================================================ page
def usd(v) -> str:
    return "—" if v is None or (isinstance(v, float) and np.isnan(v)) else (f"-${abs(v):,.2f}" if v < 0 else f"${v:,.2f}")


def rows(n: int) -> str:
    return f"{n} row" + ("" if n == 1 else "s")


def _csv(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode()


# ================================================================ connection tabs
KEY_NOTE = ("🔒 Your key is used once for this import and is **never saved**. Delete it on the exchange "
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


def render(paid: bool, upgrade_hint: str) -> None:
    st.title("🧾 Crypto tax report")
    st.write("Connect your exchanges or upload their history and get **profit or loss on every sale**, "
             "short-term vs long-term, plus staking and reward income, ready for your accountant or tax software.")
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
                "- **Anything else** (other exchanges, wallets): fill in our template.\n\n"
                "Add **all** your exchanges, including past years, so every sale can be matched to the coins "
                "it came from.")
            st.download_button("Download template", template_csv(), "crypto_tax_template.csv", "text/csv")
        files = st.file_uploader("Transaction history CSV files (you can pick several)", type=["csv"],
                                 accept_multiple_files=True, key="tax_files")
        example = st.checkbox("No files handy? Use an example", key="tax_example")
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
    c1, c2 = st.columns(2)
    method = METHODS[c1.selectbox("Cost-basis method", list(METHODS), key="tax_method",
                                  help="FIFO is the IRS default if you don't pick specific coins. HIFO usually "
                                       "gives the lowest gains, but you need records that identify which coins you sold. "
                                       "Use the same method your exchange reports, and keep it consistent.")]
    per_acc = c2.toggle("Track cost basis per exchange", value=True, key="tax_per_acc",
                        help="Since 2025 the IRS expects cost basis to be tracked wallet by wallet (each exchange "
                             "account separately). Turn off only for years before 2025 if you used one pool.")

    parsed: list[tuple[str, Parsed]] = list(sources.items())
    if example:
        parsed.append(("example.csv", parse_file("example.csv", template_csv())))
    for f in files or []:
        try:
            parsed.append((f.name, parse_file(f.name, f.getvalue())))
        except Exception as e:
            st.error(f"{f.name}: couldn't read this file ({e}).")
    if not parsed:
        st.info("Connect an account or upload a file to see your report.")
        st.caption(DISCLAIMER)
        return

    events = [e for _, p in parsed for e in p.events]
    for name, p in parsed:
        n_sk = sum(p.skipped.values())
        st.caption(f"✓ **{name}** read as **{p.source}**: {rows(len(p.events))} with buys, sales, rewards or transfers"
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
                   | {t.year for t in (list(income["Date received"]) if len(income) else [])}, reverse=True)
    if not years:
        st.info("No sales or income yet, so there's nothing taxable. Your holdings are below.")
        year = None
    else:
        year = st.selectbox("Tax year", years, key="tax_year")
    g = gains[gains["_sold"].dt.year == year] if year and len(gains) else gains.iloc[0:0]
    inc = income[income["Date received"].dt.year == year] if year and len(income) else income.iloc[0:0]

    st.subheader(f"Summary {year or ''}")
    st_g = g.loc[g["Term"] == "Short-term", "Gain or loss"].sum() if len(g) else 0.0
    lt_g = g.loc[g["Term"] == "Long-term", "Gain or loss"].sum() if len(g) else 0.0
    inc_v = inc["Value when received (USD)"].sum() if len(inc) else 0.0
    a, b, c, d = st.columns(4)
    a.metric("Short-term", usd(st_g))
    b.metric("Long-term", usd(lt_g))
    c.metric("Total gain/loss", usd(st_g + lt_g))
    d.metric("Reward income", usd(inc_v))
    if len(g):
        st.caption(f"{rows(len(g))} of sales · proceeds {usd(g['Proceeds'].sum())} · cost basis {usd(g['Cost basis'].sum())} "
                   f"· method {method} · {'per exchange' if per_acc else 'all accounts pooled'}")
    if notes["missing"]:
        st.warning(f"⚠️ {rows(notes['missing'])} of sales {'has' if notes['missing'] == 1 else 'have'} **missing cost basis** (shown as $0, which overstates your "
                   "gain). The coins probably came from another exchange or wallet: upload that file too, or add "
                   "the original purchase with the template.")
    if notes["unvalued"]:
        st.warning(f"⚠️ {rows(notes['unvalued'])} had no USD price available and {'was' if notes['unvalued'] == 1 else 'were'} "
                   "counted as $0. Refresh in a minute, or add the value with the template.")

    show = ["Description", "Date acquired", "Date sold", "Proceeds", "Cost basis", "Gain or loss", "Term",
            "Account", "Missing cost basis", "Note"]
    fmt = {"Proceeds": usd, "Cost basis": usd, "Gain or loss": usd}
    st.subheader("Sales (Form 8949 style)")
    if len(g):
        view = g[show] if paid else g[show].head(10)
        st.dataframe(view.style.format(fmt), width="stretch", hide_index=True)
        if not paid and len(g) > 10:
            st.caption(f"Showing 10 of {len(g)} rows.")
    else:
        st.write("No sales in this year.")

    if len(inc):
        st.subheader("Staking and reward income")
        st.dataframe(inc.assign(**{"Date received": inc["Date received"].dt.strftime("%m/%d/%Y")})
                     .style.format({"Value when received (USD)": usd, "Quantity": "{:.8g}"}),
                     width="stretch", hide_index=True)

    st.subheader("What you still hold")
    if len(hold):
        h = hold.copy()
        prices = {}
        for coin in h["Asset"].unique():
            try:
                prices[coin] = ex.spot_price("Coinbase", coin)
            except Exception:
                prices[coin] = np.nan
        now_val = h["Asset"].map(prices).astype(float) * h["Quantity"]
        h["Value now"] = now_val.map(usd)
        h["Unrealized gain"] = (now_val - h["Cost basis (USD)"]).map(usd)
        st.dataframe(h.style.format({"Quantity": "{:.8g}", "Cost basis (USD)": "${:,.2f}", "Average cost": "${:,.4g}"}),
                     width="stretch", hide_index=True)
    else:
        st.write("Nothing left.")

    st.subheader("⬇️ Download")
    if paid:
        out = g[show[:-2] + ["Missing cost basis"]] if len(g) else pd.DataFrame(columns=show)
        k1, k2, k3 = st.columns(3)
        k1.download_button("Sales / Form 8949 (CSV)", _csv(out), f"crypto_gains_{year}.csv", "text/csv",
                           type="primary", use_container_width=True)
        k2.download_button("Income (CSV)", _csv(inc.assign(**{"Date received": inc["Date received"].dt.strftime("%m/%d/%Y")})
                                                 if len(inc) else inc), f"crypto_income_{year}.csv", "text/csv",
                           use_container_width=True)
        k3.download_button("Holdings (CSV)", _csv(hold), "crypto_holdings.csv", "text/csv", use_container_width=True)
        st.caption("Give the Sales CSV to your accountant, or import it into tax software that accepts a Form 8949 CSV. "
                   "If your exchange sent you a Form 1099-DA, compare its proceeds with this report.")
    else:
        st.info(f"🔒 CSV downloads and the full list of sales come with any paid plan. {upgrade_hint}")

    st.divider()
    st.caption("How it works: every buy and reward creates a 'lot' with its cost; each sale uses up lots by the "
               "method you picked; held more than one year = long-term. Crypto-to-crypto trades count as a sale of "
               "one coin and a purchase of the other at market value. Stablecoins (USDC, USDT…) are treated as cash. "
               "Network fees on transfers are not counted. Rewards are income at their value when received. "
               + DISCLAIMER)
