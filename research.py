"""
Research tools for traders, shown inside the Strategy Checker app.

Every tool shows facts (prices, risk, history). None of them tells anyone what to buy or sell.
"""
from __future__ import annotations

import math
from datetime import date, timedelta

import numpy as np
import pandas as pd
import streamlit as st

import exchanges as ex

COINS = ["BTC", "ETH", "XRP", "SOL", "DOGE", "ADA", "LINK", "AVAX", "LTC", "DOT", "BCH", "SHIB"]
SOURCE = "Coinbase"  # set by render() from the "Prices from" picker
DISCLAIMER = ("Research tool only, not investment advice. It describes past prices; it does not predict them "
              "or recommend buying or selling anything.")


# ---------------------------------------------------------------- helpers
def coin_picker(label: str, key: str, default: str = "BTC") -> str:
    opts = COINS + ["Other…"]
    choice = st.selectbox(label, opts, index=opts.index(default) if default in opts else 0, key=key)
    if choice == "Other…":
        choice = st.text_input("Coin symbol (e.g. MATIC, ATOM)", "ATOM", key=key + "_other").strip().upper()
    return f"{choice}-USD"


def money(x: float) -> str:
    if x >= 1000:
        return f"${x:,.0f}"
    if x >= 1:
        return f"${x:,.2f}"
    return f"${x:,.6f}".rstrip("0").rstrip(".")


def pct(x: float) -> str:
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:+.1%}"


def daily(get_prices, product: str, days: int) -> pd.Series:
    df = get_prices(product, "1d", days)
    return df["close"].astype(float)


def max_drawdown(c: pd.Series) -> float:
    return float((c / c.cummax() - 1).min())


def ann_vol(c: pd.Series) -> float:
    r = np.log(c).diff().dropna()
    return float(r.std() * math.sqrt(365))


def growth_stats(net: pd.Series) -> dict:
    eq = (1 + net).cumprod()
    std = net.std()
    return {"total": float(eq.iloc[-1] - 1), "maxdd": float((eq / eq.cummax() - 1).min()),
            "sharpe": float(net.mean() / std * math.sqrt(365)) if std > 0 else 0.0}


def load_or_explain(fn, *args):
    try:
        return fn(*args)
    except Exception as e:
        st.error(f"Couldn't load prices: {e}. Check the coin symbol, or try another exchange in \"Prices from\".")
        st.stop()


# ---------------------------------------------------------------- 1. coin snapshot
def snapshot(get_prices, fear_greed):
    st.subheader("📈 Coin snapshot")
    st.caption("Where a coin stands today: recent moves, how bumpy it is, and its trend lines.")
    product = coin_picker("Coin", "snap_coin")
    c = load_or_explain(daily, get_prices, product, 600)
    if len(c) < 30:
        st.warning("Not enough price history for this coin yet.")
        return
    last = c.iloc[-1]
    ch = lambda d: (last / c.iloc[-1 - d] - 1) if len(c) > d else float("nan")
    yr = c.iloc[-365:]
    a, b, d_, e = st.columns(4)
    a.metric("Last daily close", money(last), pct(ch(1)) + " vs day before")
    b.metric("7 days", pct(ch(7)))
    d_.metric("30 days", pct(ch(30)))
    e.metric("1 year", pct(ch(365)))
    a, b, d_, e = st.columns(4)
    a.metric("Volatility (30d, yearly)", f"{ann_vol(c.iloc[-31:]):.0%}",
             help="How much the price swings. Bitcoin is often 40–70%; stocks around 15–20%.")
    b.metric("Biggest drop (1 yr)", f"{max_drawdown(yr):.0%}", help="Largest fall from a peak in the last year.")
    d_.metric("Below 1-yr high", f"{last / yr.max() - 1:.0%}")
    fg = fear_greed()
    if fg is not None and len(fg):
        v = float(fg.iloc[-1])
        label = ("Extreme fear" if v < 25 else "Fear" if v < 45 else "Neutral" if v <= 55
                 else "Greed" if v <= 75 else "Extreme greed")
        e.metric("Market mood (Fear & Greed)", f"{v:.0f} · {label}", help="Crypto-wide sentiment index, 0–100.")
    chart = pd.DataFrame({"Price": c, "50-day average": c.rolling(50).mean(),
                          "200-day average": c.rolling(200).mean()}).iloc[-365:]
    st.line_chart(chart)
    st.caption(f"{product} daily closes from {SOURCE} (UTC days). " + DISCLAIMER)


# ---------------------------------------------------------------- 2. indicator signals
def _rsi(c: pd.Series, n: int = 14) -> pd.Series:
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def _rsi_positions(rsi: pd.Series) -> pd.Series:
    """Classic mean-reversion rule: buy when RSI < 30, sell when it gets back above 50."""
    pos, holding = [], 0.0
    for v in rsi:
        if not np.isnan(v):
            if holding == 0 and v < 30:
                holding = 1.0
            elif holding == 1 and v > 50:
                holding = 0.0
        pos.append(holding)
    return pd.Series(pos, index=rsi.index)


def indicator_signals(get_prices):
    st.subheader("🚦 Indicator signals")
    st.caption("What popular indicators say about a coin right now, and how following each one would have done "
               "on this coin over the last 2 years, after fees, compared with just holding.")
    c1, c2 = st.columns([2, 1])
    with c1:
        product = coin_picker("Coin", "sig_coin")
    with c2:
        fee = st.number_input("Fee per trade (%)", 0.0, 2.0, ex.FEES[SOURCE], 0.01, key=f"sig_fee_{SOURCE}",
                              help=ex.FEE_NOTES[SOURCE]) / 100
    c = load_or_explain(daily, get_prices, product, 1000)
    if len(c) < 260:
        st.warning("Needs at least about 9 months of daily prices.")
        return
    ma20, ma50, ma200 = c.rolling(20).mean(), c.rolling(50).mean(), c.rolling(200).mean()
    ema12, ema26 = c.ewm(span=12, adjust=False).mean(), c.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    sig = macd.ewm(span=9, adjust=False).mean()
    rsi = _rsi(c)
    last = c.index[-1]

    rules = [
        ("RSI (14)", f"{rsi[last]:.0f} · " + ("oversold (below 30)" if rsi[last] < 30 else
                                                "overbought (above 70)" if rsi[last] > 70 else "neutral (30–70)"),
         "Buy when RSI < 30, sell when back above 50", _rsi_positions(rsi)),
        ("Short trend: 20 vs 50-day", "20-day above 50-day (up)" if ma20[last] > ma50[last] else
         "20-day below 50-day (down)", "Hold while 20-day > 50-day", (ma20 > ma50).astype(float)),
        ("Long trend: 50 vs 200-day", "Above, a \"golden cross\" (up)" if ma50[last] > ma200[last] else
         "Below, a \"death cross\" (down)", "Hold while 50-day > 200-day", (ma50 > ma200).astype(float)),
        ("Price vs 200-day average", f"{c[last] / ma200[last] - 1:+.0%} " +
         ("above" if c[last] > ma200[last] else "below"), "Hold while price > 200-day", (c > ma200).astype(float)),
        ("MACD (12, 26, 9)", "MACD above its signal line (up)" if macd[last] > sig[last] else
         "MACD below its signal line (down)", "Hold while MACD > signal line", (macd > sig).astype(float)),
    ]

    fwd = c.pct_change().shift(-1)
    window = c.index[-730:-1]  # last ~2 years; last day has no next-day return yet
    hold = fwd[window]
    hold_total = growth_stats(hold)["total"] - fee  # one buy at the start
    rows, curves = [], {"Just holding": (1 + hold).cumprod() * 1000}
    for name, now, rule, pos in rules:
        p = pos.reindex(window).fillna(0.0)
        turn = p.diff().abs().fillna(p.abs())
        net = p * fwd[window] - turn * fee
        s = growth_stats(net)
        rows.append({"Indicator": name, "What it says now": now, "Rule tested": rule,
                     "$1,000 following (2 yrs)": 1000 * (1 + s["total"]),
                     "$1,000 just holding": 1000 * (1 + hold_total),
                     "Beat holding?": "✅ Yes" if s["total"] > hold_total else "❌ No",
                     "Trades": int((turn > 0).sum()), "Biggest drop": s["maxdd"]})
        curves[name] = (1 + net).cumprod() * 1000
    table = pd.DataFrame(rows)
    st.dataframe(table.style.format({"$1,000 following (2 yrs)": "${:,.0f}", "$1,000 just holding": "${:,.0f}",
                                     "Biggest drop": "{:.0%}"}), hide_index=True, width="stretch")
    beat = (table["Beat holding?"] == "✅ Yes").sum()
    st.info(f"{beat} of {len(table)} indicators beat simply holding {product.split('-')[0]} over the last 2 years "
            f"after fees. A reading like \"up\" or \"oversold\" only describes the chart; check its track record "
            f"before trusting it. Test any rule in more depth (with the luck test) in 🧪 Strategy Checker.")
    with st.expander("Growth of $1,000 for each rule"):
        st.line_chart(pd.DataFrame(curves))
    st.caption(f"{product} daily closes from {SOURCE}. Each rule is in the coin or in cash (no shorting), "
               f"acts at the daily close, and pays {fee:.2%} per trade. " + DISCLAIMER)


# ---------------------------------------------------------------- 3. compare coins
def compare(get_prices):
    st.subheader("📊 Compare coins")
    st.caption("How several coins did over the same period: returns, swings, drops, and how closely they move together.")
    c1, c2 = st.columns([3, 1])
    picks = c1.multiselect("Coins (2–5)", COINS, default=["BTC", "ETH", "XRP"], max_selections=5, key="cmp_coins")
    period = c2.selectbox("Period", ["90 days", "180 days", "1 year", "2 years"], index=2, key="cmp_period")
    days = {"90 days": 90, "180 days": 180, "1 year": 365, "2 years": 730}[period]
    if len(picks) < 2:
        st.info("Pick at least two coins.")
        return
    closes = {}
    for s in picks:
        try:
            closes[s] = daily(get_prices, f"{s}-USD", days + 5)
        except Exception as e:
            st.warning(f"Skipped {s}: {e}")
    df = pd.DataFrame(closes).dropna().iloc[-days:]
    if len(df) < 20 or df.shape[1] < 2:
        st.warning("Not enough overlapping price history for these coins.")
        return
    st.line_chart(df / df.iloc[0] * 1000)
    st.caption("Growth of $1,000 put into each coin at the start of the period.")
    rets = df.pct_change().dropna()
    stats = pd.DataFrame({
        "Return": df.iloc[-1] / df.iloc[0] - 1,
        "Volatility (yearly)": rets.std() * math.sqrt(365),
        "Biggest drop": (df / df.cummax() - 1).min(),
        "Best day": rets.max(), "Worst day": rets.min(),
    })
    st.dataframe(stats.style.format({c: "{:+.1%}" if c in ("Return", "Best day", "Worst day") else "{:.0%}"
                                     for c in stats.columns}), width="stretch")
    st.markdown("**How closely they move together** (1.00 = always together, 0 = unrelated)")
    st.dataframe(rets.corr().style.format("{:.2f}").background_gradient(cmap="Reds", vmin=0, vmax=1),
                 width="stretch")
    st.caption(f"Daily closes from {SOURCE}. " + DISCLAIMER)


# ---------------------------------------------------------------- 4. DCA vs lump sum
def dca(get_prices):
    st.subheader("💰 DCA vs. lump sum")
    st.caption("What regular buying (dollar-cost averaging) would be worth today, compared with putting the "
               "same total in all at once on the first day.")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        product = coin_picker("Coin", "dca_coin")
    amount = c2.number_input("Amount each time ($)", 1.0, 1_000_000.0, 50.0, 10.0, key="dca_amt")
    freq = c3.selectbox("How often", ["Weekly", "Every 2 weeks", "Monthly"], key="dca_freq")
    start = c4.date_input("Start date", date.today() - timedelta(days=365),
                          min_value=date.today() - timedelta(days=1800), max_value=date.today() - timedelta(days=14),
                          key="dca_start")
    fee = st.number_input("Fee per purchase (%)", 0.0, 3.0, ex.FEES[SOURCE], 0.01, key=f"dca_fee_{SOURCE}",
                          help=ex.FEE_NOTES[SOURCE]) / 100
    days = (date.today() - start).days + 3
    c = load_or_explain(daily, get_prices, product, days)
    c = c[c.index >= pd.Timestamp(start, tz="UTC")]
    if len(c) < 10:
        st.warning("Not enough price history from that start date.")
        return
    step = {"Weekly": pd.Timedelta(days=7), "Every 2 weeks": pd.Timedelta(days=14)}.get(freq)
    buys, t = [], c.index[0]
    while t <= c.index[-1]:
        buys.append(c.index[c.index >= t][0])
        t = t + step if step else t + pd.DateOffset(months=1)
    buys = pd.DatetimeIndex(sorted(set(buys)))
    units_each = amount * (1 - fee) / c[buys]
    units = units_each.reindex(c.index).fillna(0).cumsum()
    invested = pd.Series(amount, index=buys).reindex(c.index).fillna(0).cumsum()
    total = amount * len(buys)
    lump_units = total * (1 - fee) / c.iloc[0]
    dca_value, lump_value = units * c, lump_units * c
    a, b, d_, e = st.columns(4)
    a.metric("Total put in", money(total), f"{len(buys)} purchases")
    b.metric("DCA worth today", money(dca_value.iloc[-1]), pct(dca_value.iloc[-1] / total - 1))
    d_.metric("Lump sum worth today", money(lump_value.iloc[-1]), pct(lump_value.iloc[-1] / total - 1))
    e.metric("Average DCA buy price", money(total * (1 - fee) / units.iloc[-1]), f"now {money(c.iloc[-1])}",
             delta_color="off")
    better = "DCA" if dca_value.iloc[-1] > lump_value.iloc[-1] else "the lump sum"
    st.info(f"Over this period, **{better}** ended higher. That depends on the dates: lump sums tend to win in "
            f"rising markets, DCA in falling or choppy ones.")
    st.line_chart(pd.DataFrame({"DCA value": dca_value, "Lump sum value": lump_value, "Money put in (DCA)": invested}))
    st.caption(f"{product} daily closes from {SOURCE}; each purchase at that day's close, {fee:.2%} fee. " + DISCLAIMER)


# ---------------------------------------------------------------- 5. position size
def position_size(get_prices):
    st.subheader("🧮 Position size & risk")
    st.caption("How much to buy so that, if your stop-loss is hit, you lose only the share of your account you chose.")
    c1, c2 = st.columns(2)
    account = c1.number_input("Account size ($)", 10.0, 100_000_000.0, 5000.0, 100.0, key="ps_acct")
    risk_pct = c2.number_input("Risk per trade (% of account)", 0.1, 20.0, 1.0, 0.1, key="ps_risk") / 100
    with st.expander("Fill the entry price with a coin's latest price (optional)"):
        coin = st.selectbox("Coin", ["(type my own)"] + COINS, key="ps_coin")
        latest = None
        if coin != "(type my own)":
            try:
                latest = float(daily(get_prices, f"{coin}-USD", 5).iloc[-1])
                st.caption(f"Latest daily close for {coin}: {money(latest)}")
            except Exception as e:
                st.caption(f"Couldn't load the price: {e}")
    c1, c2, c3, c4 = st.columns(4)
    entry = c1.number_input("Entry price", 0.0000001, 10_000_000.0, latest or 100.0, format="%.6g", key=f"ps_entry_{coin}")
    stop = c2.number_input("Stop-loss price", 0.0, 10_000_000.0, round((latest or 100.0) * 0.95, 8), format="%.6g",
                           key=f"ps_stop_{coin}")
    target = c3.number_input("Target price (optional)", 0.0, 10_000_000.0, round((latest or 100.0) * 1.10, 8),
                             format="%.6g", key=f"ps_target_{coin}")
    fee = c4.number_input("Fee per trade (%)", 0.0, 3.0, ex.FEES[SOURCE], 0.01, key=f"ps_fee_{SOURCE}") / 100
    if stop >= entry:
        st.warning("For a buy, the stop-loss must be below the entry price.")
        return
    risk_dollars = account * risk_pct
    loss_per_unit = (entry - stop) + entry * fee + stop * fee
    units = risk_dollars / loss_per_unit
    size = units * entry
    a, b, d_ = st.columns(3)
    a.metric("Buy this many coins", f"{units:,.6g}")
    b.metric("Position size", money(size), f"{size / account:.0%} of your account", delta_color="off")
    d_.metric("Loss if the stop is hit (with fees)", money(risk_dollars), f"{risk_pct:.1%} of account",
              delta_color="off")
    if target > entry:
        gain = units * (target - entry) - units * (entry + target) * fee
        st.metric("Profit if the target is hit (after fees)", money(gain),
                  f"reward : risk = {gain / risk_dollars:.1f} : 1", delta_color="off")
    if size > account:
        st.warning(f"This position ({money(size)}) is bigger than your account. With a tight stop, you'd need "
                   f"borrowed money (leverage) to take it. Consider a wider stop or a smaller risk %.")
    st.caption("Assumes the stop fills at your price; in fast markets it can fill lower (slippage). " + DISCLAIMER)


# ---------------------------------------------------------------- 6. compare exchanges
@st.cache_data(ttl=30, show_spinner=False)
def _spot(exchange: str, coin: str) -> float:
    return ex.spot_price(exchange, coin)


def compare_exchanges(get_prices):
    st.subheader("🏦 Compare exchanges")
    st.caption("A coin's latest price on Coinbase, Kraken, Binance and Binance.US, the gap between them, "
               "and each exchange's basic trading fee.")
    coin = coin_picker("Coin", "exq_coin").split("-")[0]
    rows = []
    for x in ex.EXCHANGES:
        try:
            price, err = _spot(x, coin), ""
        except Exception as e:
            price, err = float("nan"), str(e)[:60] or "not available"
        rows.append({"Exchange": x, "Price": price, "Quoted in": ex.QUOTE[x],
                     "Basic fee (taker)": ex.FEES[x] / 100, "Note": err})
    df = pd.DataFrame(rows)
    ok = df["Price"].notna()
    if not ok.any():
        st.warning(f"Couldn't load {coin} prices from any exchange right now. Try again in a minute.")
        return
    mid = float(df.loc[ok, "Price"].median())
    df["vs. middle price"] = df["Price"] / mid - 1
    lo, hi = df.loc[ok].nsmallest(1, "Price").iloc[0], df.loc[ok].nlargest(1, "Price").iloc[0]
    st.dataframe(df.style.format({"Price": lambda v: "–" if pd.isna(v) else money(v), "Basic fee (taker)": "{:.2%}",
                                  "vs. middle price": lambda v: "–" if pd.isna(v) else f"{v:+.2%}"}),
                 hide_index=True, width="stretch")
    if ok.sum() > 1:
        gap = hi["Price"] / lo["Price"] - 1
        fees = (ex.FEES[lo["Exchange"]] + ex.FEES[hi["Exchange"]]) / 100
        st.info(f"Biggest gap: {lo['Exchange']} {money(lo['Price'])} vs {hi['Exchange']} {money(hi['Price'])} "
                f"({gap:+.2%}). Buying on one and selling on the other would cost about {fees:.2%} in basic fees, "
                f"plus transfer time and costs, so small gaps usually aren't worth chasing.")
    st.caption(f"Fees: lowest tier, market orders, checked {ex.FEE_AS_OF}; yours may be lower. "
               "Binance quotes prices in USDT (a dollar stablecoin), which can differ slightly from USD. "
               "Binance.com isn't available to US residents; US traders use Binance.US. "
               "Prices refresh every 30 seconds. " + DISCLAIMER)


# ---------------------------------------------------------------- router
TOOLS = ["🧪 Strategy Checker", "📈 Coin snapshot", "🚦 Indicator signals", "📊 Compare coins",
         "💰 DCA vs. lump sum", "🧮 Position size", "🏦 Compare exchanges", "🧾 Tax report"]
# Links from the website: strategy-checker.streamlit.app/?tool=signals
TOOL_SLUGS = {"checker": TOOLS[0], "snapshot": TOOLS[1], "signals": TOOLS[2], "compare": TOOLS[3],
              "dca": TOOLS[4], "position": TOOLS[5], "exchanges": TOOLS[6], "tax": TOOLS[7], "taxes": TOOLS[7]}


def render(tool: str, get_prices, fear_greed):
    global SOURCE
    if tool != "🏦 Compare exchanges":
        SOURCE = st.selectbox("Prices from", ex.EXCHANGES, key="research_source",
                              help="Binance prices are in USDT. Kraken provides about 2 years of daily prices.")
        get_prices = (lambda f, src: (lambda product, tf, days: f(product, tf, days, src)))(get_prices, SOURCE)
    {"📈 Coin snapshot": lambda: snapshot(get_prices, fear_greed),
     "🚦 Indicator signals": lambda: indicator_signals(get_prices),
     "📊 Compare coins": lambda: compare(get_prices),
     "💰 DCA vs. lump sum": lambda: dca(get_prices),
     "🧮 Position size": lambda: position_size(get_prices),
     "🏦 Compare exchanges": lambda: compare_exchanges(get_prices)}[tool]()
