"""Crypto Up/Down — simple trading signal.   Start with:  streamlit run app.py"""
import streamlit as st

import forecast as fc

st.set_page_config(page_title="Crypto Up/Down", page_icon="📈", layout="centered")

COINS = {"Bitcoin": "BTC-USD", "Ethereum": "ETH-USD", "XRP": "XRP-USD"}
HORIZONS = {"Next hour": "1h", "Next 6 hours": "6h", "Next day": "1d"}
HISTORY_DAYS = {"1h": 365, "6h": 730, "1d": 1500}

st.title("📈 Crypto Up/Down")

horizon = st.radio("Prediction for", list(HORIZONS), index=2, horizontal=True)
tf = HORIZONS[horizon]

with st.expander("⚙️ Advanced settings (optional)"):
    confidence = st.slider("Only trade when the model is at least this sure", 0.50, 0.70, 0.55, 0.01,
                           help="Higher = fewer trades, only the strongest signals.")
    allow_short = st.checkbox("Allow SELL signals (short selling)", value=False,
                              help="Off = the app only says BUY or WAIT.")
    fee_bps = st.number_input("Trading fee + slippage per trade (%)", 0.0, 1.0, 0.40, 0.05) * 100
    demo = st.checkbox("Use fake demo data (no internet)")
    st.caption("Tip: 'Next day' is fastest and pays fewer fees than hourly trading.")

go = st.button("Get signals for Bitcoin, Ethereum & XRP", type="primary")


TRAIN = {3600: 24 * 90, 21600: 4 * 180, 86400: 365}
TEST = {3600: 24 * 30, 21600: 4 * 60, 86400: 60}  # retrain monthly-ish: much lighter on CPU


@st.cache_data(ttl=1800, show_spinner=False, max_entries=12)
def prices(product, tf, demo):
    g = fc.TIMEFRAMES[tf]
    if demo:
        seed = {"BTC-USD": 7, "ETH-USD": 8, "XRP-USD": 9}.get(product, 7)
        return fc.synthetic_data(n=int(HISTORY_DAYS[tf] * 86400 / g), granularity=g, seed=seed)
    return fc.fetch_coinbase(product, g, HISTORY_DAYS[tf])


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def fear_greed():
    return fc.fetch_fear_greed()


@st.cache_data(ttl=1800, show_spinner=False, max_entries=12)
def heavy(product, tf, demo):
    """Download + walk-forward backtest + latest probability. Doesn't depend on the settings,
    so moving sliders afterwards is instant."""
    g = fc.TIMEFRAMES[tf]
    df = prices(product, tf, demo)
    btc = None if product == "BTC-USD" else prices("BTC-USD", tf, demo)
    fng = fc.synthetic_fear_greed(df.index) if demo else fear_greed()
    feats, fwd = fc.make_features(df, btc, fng)
    oos = fc.walk_forward(feats, fwd, TRAIN[g], TEST[g])
    sig = fc.latest_signal(feats, fwd, TRAIN[g], 0.5, False)
    return float(df["close"].iloc[-1]), sig, oos


def run_model(product, tf, conf, short, fee, demo):
    price, sig, oos = heavy(product, tf, demo)
    metrics, curves = fc.evaluate(oos, fc.TIMEFRAMES[tf], conf, fee, short)
    p = sig["prob_up"]
    action = "LONG" if p > conf else ("SHORT" if short and p < 1 - conf else "FLAT")
    return price, {**sig, "action": action}, metrics, curves, oos


if not go:
    st.caption("Click the button to see today's signals.")
    st.stop()

results = {}
with st.spinner("Downloading prices and testing the model for 3 coins..."):
    for name, product in COINS.items():
        try:
            results[name] = run_model(product, tf, confidence, allow_short, fee_bps, demo)
        except Exception as e:
            results[name] = e


def money(x):
    return f"${x:,.0f}" if x >= 1000 else (f"${x:,.2f}" if x >= 1 else f"${x:,.4f}")


def describe(sig, conf):
    p = sig["prob_up"]
    if sig["action"] == "LONG":
        return "BUY", "UP ⬆️", "#16a34a", p
    if sig["action"] == "SHORT":
        return "SELL", "DOWN ⬇️", "#dc2626", 1 - p
    if p < 1 - conf:  # strong down signal but shorting is off
        return "AVOID", "DOWN ⬇️ · sell if you own it", "#ea580c", 1 - p
    return "WAIT", ("leaning up" if p >= 0.5 else "leaning down"), "#6b7280", max(p, 1 - p)


# ------------------------------------------------------------ three signal cards
cols = st.columns(3)
for col, (name, res) in zip(cols, results.items()):
    with col:
        if isinstance(res, Exception):
            st.error(f"{name}: couldn't get data ({res})")
            continue
        price, sig, metrics, curves, oos = res
        action, direction, color, sure = describe(sig, confidence)
        gb, hold = metrics.loc["Gradient boosting"], metrics.loc["Buy & hold"]
        trusted = gb["Total return"] > hold["Total return"] and gb["AUC"] >= 0.52
        badge = "✅ beat holding in tests" if trusted else "⚠️ weak in tests"
        st.markdown(
            f"""
            <div style="border:2px solid {color};border-radius:16px;padding:18px 10px;text-align:center">
              <div style="font-size:18px;font-weight:600">{name}</div>
              <div style="font-size:13px;opacity:.7">{money(price)}</div>
              <div style="font-size:38px;font-weight:700;color:{color};margin:4px 0">{action}</div>
              <div style="font-size:15px">{direction} · {sure:.0%} sure</div>
              <div style="font-size:12px;margin-top:8px;opacity:.85">{badge}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.caption(f"Signals are for the {horizon.lower()}. BUY / SELL / AVOID appear only when the model is at least "
           f"{confidence:.0%} sure; otherwise WAIT. AVOID = model expects a drop: don't buy, consider selling "
           "if you hold it.")
if not demo and fear_greed() is None:
    st.caption("Fear & Greed Index was unavailable this time, so the model ran without it.")

# ------------------------------------------------------------ can I trust it?
st.subheader("Can I trust it?")
st.caption("Replays recent months as if you had followed every signal (after fees), versus just holding $1,000.")
ok = {n: r for n, r in results.items() if not isinstance(r, Exception)}
for tab, (name, (price, sig, metrics, curves, oos)) in zip(st.tabs(list(ok)), ok.items()):
    with tab:
        gb, hold = metrics.loc["Gradient boosting"], metrics.loc["Buy & hold"]
        months = max(1, round((oos.index[-1] - oos.index[0]).days / 30))
        a, b, c = st.columns(3)
        a.metric("Right on direction", f"{gb['Accuracy']:.0%}", help="50% = a coin flip")
        b.metric(f"$1,000 following signals ({months} mo)", f"${1000 * (1 + gb['Total return']):,.0f}")
        c.metric("$1,000 just holding", f"${1000 * (1 + hold['Total return']):,.0f}")
        if gb["Total return"] > hold["Total return"] and gb["AUC"] >= 0.52:
            st.success(f"Following the {name} signals beat holding in testing. Paper trade before using real money.")
        else:
            st.warning(f"Following the {name} signals did **not** beat holding in testing. Don't trade on it alone.")
        st.line_chart(curves[["Gradient boosting", "Buy & hold"]].rename(
            columns={"Gradient boosting": "Following signals", "Buy & hold": f"Just holding {name}"}) * 1000)
        with st.expander("Details for nerds"):
            st.dataframe(metrics.style.format({
                "Total return": "{:.1%}", "Sharpe (ann.)": "{:.2f}", "Max drawdown": "{:.1%}", "Trades": "{:,.0f}",
                "Time in market": "{:.0%}", "Win rate (active bars)": "{:.1%}", "Accuracy": "{:.1%}",
                "AUC": "{:.3f}", "Brier": "{:.4f}"}, na_rep="-"), width="stretch")

st.caption("Educational tool, not financial advice. Crypto is very volatile. Never trade money you can't afford to lose.")
