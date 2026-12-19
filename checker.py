"""
Strategy Checker — "Test before you trade."

Upload any bot's / signal group's BUY & SELL calls and see, after fees, whether they
beat simply holding the coin, plus a luck test (could random timing have done as well?).

Run:  streamlit run checker.py

Plans: Free (30 days) / Starter $5 / Plus $10 / Pro $15. Paywall works fully free until you add [auth] and [stripe] to Streamlit secrets.
See CHECKER_SETUP.md.
"""
from __future__ import annotations

import io
import sys
import re
import math

import numpy as np
import pandas as pd
import streamlit as st

import forecast as fc
import exchanges as ex
import research
import helpbot
import taxes
import attribution

st.set_page_config(page_title="Strategy Checker — test before you trade", page_icon="🧪", layout="centered")
attribution.capture()   # remember ?src=reddit etc. through sign-in, for Stripe

# Visitors don't need Streamlit Cloud's developer icons (GitHub, Fork) in the top bar.
st.markdown("<style>[data-testid='stToolbarActions'],[data-testid='stAppDeployButton'],.stAppDeployButton"
            "{display:none!important}</style>", unsafe_allow_html=True)
if (str(st.query_params.get("tool", "")).lower() == "tax"
        or str(st.query_params.get("state", "")).startswith("cb.")):
    # Coming from getgaingauge.com: same menu as the website, so people can always get back.
    st.markdown(
        "<style>.ggnav{display:flex;flex-wrap:wrap;align-items:center;gap:6px 18px;background:#0E3B2E;"
        "border-radius:14px;padding:10px 16px;margin:-8px 0 14px}.ggnav a{color:#fff!important;"
        "text-decoration:none!important;font-weight:600;font-size:15px}.ggnav a:hover{color:#C8F169!important}"
        ".ggnav .ggb{font-weight:800;font-size:17px;margin-right:auto}.ggnav .ggb span{color:#C8F169}</style>"
        "<nav class='ggnav' aria-label='GainGauge'>"
        "<a class='ggb' href='https://getgaingauge.com/' target='_top'>Gain<span>Gauge</span></a>"
        "<a href='https://getgaingauge.com/report.html' target='_top'>New report</a>"
        "<a href='https://getgaingauge.com/#pricing' target='_top'>Pricing</a>"
        "<a href='https://getgaingauge.com/#faq' target='_top'>Help</a>"
        "<a href='https://getgaingauge.com/' target='_top'>← Back to site</a></nav>",
        unsafe_allow_html=True)

PLANS = {
    "free":    {"name": "Free",    "price": "$0",         "days": 30,   "trades": False, "luck": False, "csv": False},
    "starter": {"name": "Starter", "price": "$5/month",   "days": 365,  "trades": True,  "luck": False, "csv": False},
    "plus":    {"name": "Plus",    "price": "$10/month",  "days": None, "trades": True,  "luck": False, "csv": True},
    "pro":     {"name": "Pro",     "price": "$15/month",  "days": None, "trades": True,  "luck": True,  "csv": True},
}
MAX_DAYS = {"1h": 365, "6h": 730, "1d": 2000}
PPY = {"1h": 24 * 365, "6h": 4 * 365, "1d": 365}
BUY_WORDS = {"BUY", "LONG", "1", "+1", "ENTER", "OPEN LONG", "BULLISH", "UP"}
SELL_WORDS = {"SELL", "SHORT", "-1", "OPEN SHORT", "BEARISH", "DOWN"}
EXIT_WORDS = {"EXIT", "CLOSE", "FLAT", "CASH", "0", "TAKE PROFIT", "TP", "STOP", "SL", "STOP LOSS", "OUT"}


# =============================================================== access / paywall
def _secret(section):
    try:
        return st.secrets[section] if section in st.secrets else None
    except Exception:  # no secrets file at all
        return None


def email_login_ready() -> bool:
    """Sign-in by one-time email code (any email: Yahoo, Outlook, iCloud...) when [auth.email] is in Secrets."""
    a = _secret("auth")
    try:
        return a is not None and "email" in a and bool(a["email"].get("client_id"))
    except Exception:
        return False


def login_email() -> None:
    st.login("email")


NO_GMAIL_HINT = ("No Gmail? You can create a free Google account with your current email (Yahoo, Outlook, iCloud...) "
                 "at [accounts.google.com/signup](https://accounts.google.com/signup) and choose "
                 "\"Use my current email address instead\".")


def login_buttons(key: str, google_label: str = "Continue with Google") -> None:
    st.button(google_label, on_click=st.login, type="primary", key=f"{key}_g", use_container_width=True)
    if email_login_ready():
        st.button("✉️ Continue with email (Yahoo, Outlook, iCloud, any email)", on_click=login_email,
                  key=f"{key}_e", use_container_width=True)
    else:
        st.caption(NO_GMAIL_HINT)


def paywall_enabled() -> bool:
    return _secret("auth") is not None and _secret("stripe") is not None


RANK = ["free", "starter", "plus", "pro"]


TAX_PLANS = {   # yearly crypto tax report plans (separate Stripe prices), smallest first
    "tax_lite":        {"name": "Lite",    "price": "$39/year",    "limit": 100,    "cents": 3900},
    "tax_lite_plus":   {"name": "Lite+",   "price": "$89/year",    "limit": 1000,    "cents": 8900},
    "tax_active":      {"name": "Active",  "price": "$189/year",   "limit": 3000,   "cents": 18900},
    "tax_active_plus": {"name": "Active+", "price": "$259/year",   "limit": 5000,   "cents": 25900},
    "tax_max":         {"name": "Max",     "price": "$499/year",   "limit": 10000,  "cents": 49900},
    "tax_max_plus":    {"name": "Max+",    "price": "$1,899/year", "limit": 50000,  "cents": 189900},
}
TAX_RANK = ["free"] + list(TAX_PLANS)
# one-time price for each earlier tax year (a plan covers the year being filed); bigger plans get 10-15% off
PAST_CENTS = {"tax_lite": 3900, "tax_lite_plus": 8900, "tax_active": 16900, "tax_active_plus": 22900,
              "tax_max": 42900, "tax_max_plus": 161900}
for _p, _c in PAST_CENTS.items():
    TAX_PLANS[_p]["past_cents"] = _c
    TAX_PLANS[_p]["past_price"] = f"${_c // 100:,}"


@st.cache_data(ttl=300, show_spinner=False)
def active_prices(email: str) -> list[dict]:
    """Every price on the customer's active or trialing Stripe subscriptions: [{id, cents, interval}]."""
    cfg = _secret("stripe")
    if not cfg or not email:
        return []
    import stripe
    stripe.api_key = cfg["api_key"]
    out = []
    for cust in stripe.Customer.list(email=email, limit=10).auto_paging_iter():
        for status in ("active", "trialing"):
            for sub in stripe.Subscription.list(customer=cust.id, status=status, limit=10).data:
                for item in sub["items"]["data"]:
                    price = item["price"]
                    out.append({"id": price["id"], "cents": price.get("unit_amount") or 0,
                                "interval": (price.get("recurring") or {}).get("interval", "month")})
    return out


def _is_free_pro(email: str) -> bool:
    cfg = _secret("stripe") or {}
    return bool(email) and email.lower() in [e.lower() for e in cfg.get("free_pro_emails", [])]


def subscription_plan(email: str) -> str:
    """Best Strategy Checker plan ('free', 'starter', 'plus' or 'pro') among the customer's monthly subscriptions."""
    cfg = _secret("stripe")
    if not cfg or not email:
        return "free"
    if _is_free_pro(email):
        return "pro"  # you / friends / testers
    ids = {p: cfg.get(f"{p}_price_id", "") for p in ("starter", "plus", "pro")}
    tax_ids = {cfg.get(f"{p}_price_id", "") for p in TAX_PLANS} - {""}
    best = "free"
    for pr in active_prices(email):
        if pr["id"] in tax_ids or pr["interval"] == "year":
            continue                                    # yearly tax plans are not Strategy Checker plans
        plan = next((p for p, i in ids.items() if i and pr["id"] == i), None)
        if plan is None:  # price IDs not configured: fall back to the amount
            plan = "pro" if pr["cents"] >= 1500 else "plus" if pr["cents"] >= 1000 else "starter"
        if RANK.index(plan) > RANK.index(best):
            best = plan
    return best


def tax_plan(email: str) -> str:
    """Best yearly tax plan ('free' or a key of TAX_PLANS)."""
    if not paywall_enabled():
        return "free"                                   # tax forms are never free, even during the free launch period
    cfg = _secret("stripe")
    if not cfg or not email:
        return "free"
    if _is_free_pro(email):
        return TAX_RANK[-1]
    ids = {p: cfg.get(f"{p}_price_id", "") for p in TAX_PLANS}
    best = "free"
    for pr in active_prices(email):
        plan = next((p for p, i in ids.items() if i and pr["id"] == i), None)
        if plan is None and pr["interval"] == "year":   # price IDs not configured: match the yearly amount
            plan = next((p for p, v in TAX_PLANS.items() if pr["cents"] == v["cents"]), None)
        if plan and TAX_RANK.index(plan) > TAX_RANK.index(best):
            best = plan
    return best


@st.cache_data(ttl=300, show_spinner=False)
def past_year_purchases(email: str) -> dict:
    """Earlier tax years bought one at a time: {year: plan}. Each purchase is a paid one-time Stripe Checkout whose
    "Tax year" field holds the year; fully refunded payments don't count."""
    cfg = _secret("stripe")
    if not cfg or not email:
        return {}
    import stripe
    stripe.api_key = cfg["api_key"]
    by_id = {v: p for p in TAX_PLANS if (v := cfg.get(f"past_{p}_price_id", ""))}
    by_cents = {v: p for p, v in PAST_CENTS.items()}
    out: dict = {}
    sessions = stripe.checkout.Session.list(customer_details={"email": email}, status="complete", limit=100,
                                            expand=["data.line_items", "data.payment_intent.latest_charge"])
    for s in sessions.auto_paging_iter():
        if s.get("mode") != "payment" or s.get("payment_status") != "paid":
            continue
        pi = s.get("payment_intent")
        ch = (pi.get("latest_charge") or {}) if hasattr(pi, "get") else {}
        ch = ch if hasattr(ch, "get") else {}
        if ch.get("refunded"):
            continue
        year = None
        for f in s.get("custom_fields") or []:
            if "year" in (f.get("key", "") + str((f.get("label") or {}).get("custom", ""))).lower():
                val = (f.get("dropdown") or {}).get("value") or (f.get("numeric") or {}).get("value") or (f.get("text") or {}).get("value") or ""
                m = re.search(r"(19|20)\d\d", str(val))
                year = int(m.group(0)) if m else None
        if not year:
            continue
        plan = None
        for li in ((s.get("line_items") or {}).get("data") or []):
            plan = plan or by_id.get((li.get("price") or {}).get("id", ""))
        plan = plan or by_cents.get(s.get("amount_total") or 0) or by_cents.get(s.get("amount_subtotal") or 0)
        if plan and TAX_RANK.index(plan) > TAX_RANK.index(out.get(year, "free")):
            out[year] = plan
    return out


def access_panel() -> str:
    """Shows login/upgrade UI in the sidebar. Returns the user's plan."""
    if str(st.query_params.get("tool", "")).lower() == "tax" or str(st.query_params.get("state", "")).startswith("cb."):
        return _tax_sidebar()
    with st.sidebar:
        st.markdown("### 🧪 Strategy Checker")
        if not paywall_enabled():
            st.success("All Pro features are unlocked (free launch period).")
            return "pro"
        cfg = _secret("stripe")
        user = st.user
        if not user.get("is_logged_in", False):
            st.write(f"**Free:** last {PLANS['free']['days']} days, verdict and chart.")
            st.write(f"**Starter ({PLANS['starter']['price']}):** last 1 year + trade list.")
            st.write(f"**Plus ({PLANS['plus']['price']}):** full history + trade list + CSV export.")
            st.write(f"**Pro ({PLANS['pro']['price']}):** everything, including the luck test.")
            login_buttons("side", "Sign up / Log in with Google")
            return "free"
        email = user.get("email", "")
        st.caption(f"Signed in as {email}")
        st.button("Log out", on_click=st.logout)
        try:
            plan = subscription_plan(email)
        except Exception as e:  # bad/missing Stripe key, Stripe outage, etc. -> never crash the app
            reason = f"{type(e).__name__}: {getattr(e, 'user_message', None) or e}"
            print(f"[stripe] subscription check failed: {reason}", file=sys.stderr, flush=True)
            st.warning("Couldn't check your subscription right now, so you're on the Free plan for the moment. "
                       "Please refresh in a minute.")
            with st.expander("Details (for the site owner)"):
                st.code(reason[:300])  # Stripe masks keys in its messages
            plan = "free"
        st.success(f"{PLANS[plan]['name']} plan" + (" ✅" if plan != "free" else ""))
        links = {"starter": cfg.get("starter_link"), "plus": cfg.get("plus_link"),
                 "pro": cfg.get("pro_link", cfg.get("payment_link"))}
        for p in RANK[RANK.index(plan) + 1:]:
            if links.get(p):
                st.link_button(f"{PLANS[p]['name']}: {PLANS[p]['price']}", attribution.pay_link(links[p], email),
                               type="primary" if p == "pro" else "secondary")
        if plan != "free" and plan != "pro":
            st.caption("Upgrading? Cancel your old plan from your Stripe receipt so you aren't charged twice.")
        if plan != "pro":
            st.caption("Already paid? Refresh in a minute.")
        return plan


def _tax_sidebar() -> str:
    """GainGauge tax page: only sign-in and GainGauge pricing in the sidebar, never the backtester's plans."""
    with st.sidebar:
        st.markdown("### 📄 GainGauge tax forms")
        st.caption("Form 8949 PDF and TurboTax / H&R Block import files. Plans from $39 per tax year, "
                   "shown on this page next to your results.")
        st.caption("🔒 Your files are processed in memory to build the PDF and are not saved.")
        if not paywall_enabled():
            return "free"
        if not st.user.get("is_logged_in", False):
            login_buttons("side_tax", "Sign in with Google")
            return "free"
        st.caption(f"Signed in as {st.user.get('email', '')}")
        st.button("Log out", on_click=st.logout, key="tax_logout")
        st.markdown("[← Back to getgaingauge.com](https://getgaingauge.com)")
        return "free"


def signup_screen(plan: str) -> None:
    """Shown when someone arrives from a 'Sign up' button (?signup=1, optionally &plan=starter|plus|pro)."""
    if not paywall_enabled() or "signup" not in st.query_params:
        return
    want = str(st.query_params.get("plan", "")).lower()
    if not st.user.get("is_logged_in", False):
        st.title("🧪 Create your free account")
        st.write("Sign up with Google in one click. No password, and no card needed for the Free plan.")
        cols = st.columns(4)
        for c, p_ in zip(cols, RANK):
            with c.container(border=True):
                st.markdown(f"**{PLANS[p_]['name']}**" + (" ⭐" if p_ == want else ""))
                st.caption(PLANS[p_].get("price", "$0"))
        login_buttons("signup_login", "Sign up with Google")
        st.caption("Already have an account? The same buttons log you in. "
                   "After signing in, pick a paid plan in the sidebar whenever you want.")
        st.divider()
        st.caption("Or skip it and use the free check below without an account.")
        return
    if plan == "free":
        cfg = _secret("stripe")
        email = st.user.get("email", "")
        st.success(f"🎉 You're signed up as {email} (Free plan).")
        links = {"starter": cfg.get("starter_link"), "plus": cfg.get("plus_link"),
                 "pro": cfg.get("pro_link", cfg.get("payment_link"))}
        order = [want] + [x for x in ("starter", "plus", "pro") if x != want] if want in links else ["starter", "plus", "pro"]
        cols = st.columns(3)
        for c, p_ in zip(cols, order):
            if links.get(p_):
                c.link_button(f"{PLANS[p_]['name']}: {PLANS[p_]['price']}", attribution.pay_link(links[p_], email),
                              type="primary" if p_ == (want or "pro") else "secondary", use_container_width=True)
        st.caption("Upgrade any time, or keep using the Free plan. Pay with the same email you signed in with.")


# ================================================================ signal parsing
def to_product(sym: str) -> str:
    s = str(sym).upper().replace("/", "-").replace("USDT", "USD").strip()
    if "-" not in s:
        s = f"{s.replace('USD', '')}-USD" if s.endswith("USD") and len(s) > 3 else f"{s}-USD"
    return s


def parse_signals(raw: pd.DataFrame, sell_means: str) -> tuple[pd.DataFrame, list[str]]:
    """Returns DataFrame[time, pos, (coin)] and a list of warnings."""
    warn = []
    df = raw.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    tcol = next((c for c in ("time", "date", "datetime", "timestamp", "time_utc") if c in df.columns), None)
    scol = next((c for c in ("signal", "action", "side", "position", "call") if c in df.columns), None)
    if not tcol or not scol:
        raise ValueError("The file needs a time column (time/date) and a signal column (signal/action/side). "
                         "Download the template to see the format.")
    t = pd.to_datetime(df[tcol], utc=True, errors="coerce")
    if t.isna().all():
        raise ValueError(f"Couldn't read the dates in column '{tcol}'. Use a format like 2026-11-30 14:00.")
    if t.isna().any():
        warn.append(f"Skipped {int(t.isna().sum())} rows with unreadable dates.")
    sell_val = -1.0 if sell_means == "short" else 0.0

    def conv(v):
        if pd.isna(v):
            return np.nan
        s = str(v).strip().upper()
        if s in ("", "HOLD", "WAIT", "NONE", "NAN"):
            return np.nan
        if s in BUY_WORDS:
            return 1.0
        if s in SELL_WORDS:
            return sell_val
        if s in EXIT_WORDS:
            return 0.0
        try:
            x = float(s)
            return float(np.sign(x)) if x != 0 else 0.0
        except ValueError:
            return "BAD"

    pos = df[scol].map(conv)
    bad = (pos == "BAD").sum()
    if bad:
        warn.append(f"Ignored {int(bad)} rows with unknown signals (use BUY, SELL, EXIT or HOLD).")
    out = pd.DataFrame({"time": t, "pos": pd.to_numeric(pos.where(pos != "BAD"), errors="coerce")})
    ccol = next((c for c in ("coin", "symbol", "ticker", "pair", "asset") if c in df.columns), None)
    if ccol:
        out["coin"] = df[ccol].map(to_product)
    out = out.dropna(subset=["time"]).sort_values("time")
    if out["pos"].notna().sum() == 0:
        raise ValueError("No BUY/SELL/EXIT signals found in the file.")
    return out, warn


def guess_timeframe(times: pd.Series) -> str:
    gaps = times.sort_values().diff().dropna().dt.total_seconds()
    gaps = gaps[gaps > 0]
    if gaps.empty:
        return "1d"
    med = gaps.median()
    return "1h" if med < 6 * 3600 else ("6h" if med < 86400 else "1d")


# ==================================================================== evaluation
@st.cache_data(ttl=1800, show_spinner=False, max_entries=20)
def get_prices(product: str, tf: str, days: int, exchange: str = "Coinbase") -> pd.DataFrame:
    return ex.fetch_candles(exchange, product, fc.TIMEFRAMES[tf], days)


def build_positions(sig: pd.DataFrame, bars: pd.DatetimeIndex, g: int) -> pd.Series:
    """Signal at time s -> position starts at the close of the candle containing s (no peeking ahead)."""
    s = sig.dropna(subset=["pos"]).copy()
    s["bar"] = s["time"].dt.floor(pd.Timedelta(seconds=g))
    last = s.groupby("bar")["pos"].last()
    pos = last.reindex(bars.union(last.index)).ffill().reindex(bars)
    return pos.fillna(0.0)


def equity_stats(net: pd.Series, pos: pd.Series, ppy: int, fee_rate: float) -> dict:
    eq = (1 + net).cumprod()
    turnover = pos.diff().abs().fillna(pos.abs())
    years = max(len(net) / ppy, 1e-9)
    total = eq.iloc[-1] - 1
    std = net.std()
    return {
        "Total return": total,
        "Per year": (1 + total) ** (1 / years) - 1 if total > -1 else -1.0,
        "Max drawdown": (eq / eq.cummax() - 1).min(),
        "Sharpe": net.mean() / std * math.sqrt(ppy) if std > 0 else 0.0,
        "Trades": int((turnover > 0).sum()),
        "Time in market": float((pos != 0).mean()),
        "Fees paid (per $1,000)": float((turnover * fee_rate * eq.shift().fillna(1)).sum() * 1000),
    }


def trade_list(pos: pd.Series, net: pd.Series, close: pd.Series) -> pd.DataFrame:
    rows, start = [], None
    vals = pos.values
    for i in range(len(vals) + 1):
        cur = vals[i] if i < len(vals) else 0.0
        prev = vals[i - 1] if i > 0 else 0.0
        if cur != prev:
            if start is not None and prev != 0:
                seg = net.iloc[start:i]
                rows.append({"Side": "Long" if prev > 0 else "Short", "Entry": f"{pos.index[start]:%Y-%m-%d %H:%M}",
                             "Exit": f"{pos.index[i]:%Y-%m-%d %H:%M}" if i < len(vals) else "still open",
                             "Entry price": close.iloc[start], "Return": (1 + seg).prod() - 1,
                             "Bars held": i - start})
            start = i if cur != 0 else None
    return pd.DataFrame(rows)


def luck_test(pos: np.ndarray, fwd: np.ndarray, fee_rate: float, strat_ret: float, n: int = 500,
              seed: int = 1) -> tuple[float, np.ndarray]:
    """Shift the same pattern of trades to random start points in time. If many random shifts do as well,
    the result is probably luck, not skill."""
    rng = np.random.default_rng(seed)
    L = len(pos)
    if L < 30:
        return float("nan"), np.array([])
    shifts = rng.integers(max(1, L // 20), L - max(1, L // 20), size=n)
    out = np.empty(n)
    for k, sft in enumerate(shifts):
        p = np.roll(pos, sft)
        turn = np.abs(np.diff(p, prepend=0.0))
        out[k] = np.prod(1 + p * fwd - turn * fee_rate) - 1
    return float((out >= strat_ret).mean()), out


def verdict(strat: dict, hold: dict, p_luck: float, n_trades: int):
    beat = strat["Total return"] > hold["Total return"]
    if n_trades < 10:
        return "🟡", "Not enough trades to judge", (
            f"Only {n_trades} trades. Results this small can easily be luck. Test more history.")
    if not beat:
        return "❌", "Did NOT beat just holding", (
            "After fees, you would have done better simply buying and holding the coin.")
    if not np.isnan(p_luck) and p_luck < 0.05:
        return "✅", "Beat holding — and unlikely to be luck", (
            f"Only {p_luck:.0%} of random-timing versions did as well. Still: past results don't guarantee "
            "future ones.")
    return "🟡", "Beat holding — but could be luck", (
        f"{p_luck:.0%} of random-timing versions did just as well, so this may not be real skill.")


# ===================================================================== examples
def template_csv() -> bytes:
    t = pd.date_range("2026-01-05", periods=8, freq="7D", tz="UTC")
    return pd.DataFrame({"time": t.strftime("%Y-%m-%d %H:%M"), "coin": "BTC",
                         "signal": ["BUY", "HOLD", "SELL", "BUY", "HOLD", "HOLD", "EXIT", "BUY"]}).to_csv(
        index=False).encode()


def example_signals(product="BTC-USD") -> pd.DataFrame:
    """A classic moving-average crossover (20/50 day) — the kind of thing signal groups sell."""
    px = get_prices(product, "1d", 730)
    fast, slow = px["close"].rolling(20).mean(), px["close"].rolling(50).mean()
    state = (fast > slow).astype(int).where(slow.notna())
    change = state.diff().fillna(0) != 0
    sig = np.where(state[change] == 1, "BUY", "SELL")
    return pd.DataFrame({"time": state[change].index, "coin": product.split("-")[0], "signal": sig})


# ============================================================================ UI
_TAX_ONLY = (str(st.query_params.get("tool", "")).lower() == "tax"
             or str(st.query_params.get("state", "")).startswith("cb."))   # GainGauge checkout: no trading tools
plan = access_panel()
if not _TAX_ONLY:
    helpbot.sidebar()
signup_screen(plan)
P = PLANS[plan]
pro = plan == "pro"


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def fear_greed():
    return fc.fetch_fear_greed()


_linked = research.TOOL_SLUGS.get(str(st.query_params.get("tool", "")).lower(), research.TOOLS[0])
if str(st.query_params.get("state", "")).startswith("cb."):   # coming back from "Connect with Coinbase"
    _linked = "🧾 Tax report"
if _TAX_ONLY:
    tool = "🧾 Tax report"
else:
    tool = st.segmented_control("Tools", research.TOOLS, default=_linked, label_visibility="collapsed",
                                key="tool") or research.TOOLS[0]
if tool == "🧾 Tax report":
    _email = st.user.get("email", "") if paywall_enabled() and st.user.get("is_logged_in", False) else ""
    try:
        _tplan = tax_plan(_email)
    except Exception as e:   # Stripe outage etc.: never crash, fall back to free
        print(f"[stripe] tax plan check failed: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
        _tplan = "free"
    try:
        _past = past_year_purchases(_email) if paywall_enabled() else {}
    except Exception as e:
        print(f"[stripe] past-year check failed: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
        _past = {}
    _cfg = _secret("stripe") or {}
    taxes.render(plan=_tplan, plans=TAX_PLANS, logged_in=bool(_email) or not paywall_enabled(),
                 links={p: _cfg.get(f"{p}_link", "") for p in TAX_PLANS}, email=_email,
                 login=st.login if paywall_enabled() else None,
                 login_email=login_email if paywall_enabled() and email_login_ready() else None,
                 past=_past, past_links={p: _cfg.get(f"past_{p}_link", "") for p in TAX_PLANS},
                 all_years=_is_free_pro(_email))
    st.stop()
if tool != research.TOOLS[0]:
    research.render(tool, get_prices, fear_greed)
    st.stop()

st.title("🧪 Strategy Checker")
st.markdown("#### Test before you trade.")
helpbot.video()
st.write("Paying for a trading bot or a signal group? Upload its BUY/SELL calls and see, **after fees**, "
         "whether it actually beat simply holding the coin, and whether the result could just be luck.")

src = st.radio("Signals", ["Upload a CSV file", "Paste signals", "Try an example (20/50-day moving average on Bitcoin)"],
               horizontal=False)
raw = None
if src == "Upload a CSV file":
    c1, c2 = st.columns([3, 2])
    up = c1.file_uploader("CSV with columns: time, signal (and optionally coin)", type=["csv"])
    c2.download_button("Download template", template_csv(), "signals_template.csv", "text/csv")
    if up is not None:
        raw = pd.read_csv(up, nrows=50000)
elif src == "Paste signals":
    txt = st.text_area("One per line: time, coin, signal", height=150,
                       placeholder="time,coin,signal\n2026-06-01 09:00,BTC,BUY\n2026-06-04 15:00,BTC,SELL")
    if txt.strip():
        raw = pd.read_csv(io.StringIO(txt.strip()))
else:
    st.caption("A popular 'free' strategy: buy when the 20-day average crosses above the 50-day average, "
               "sell when it crosses below.")

with st.expander("⚙️ Settings"):
    exchange = st.selectbox("Prices from", ex.EXCHANGES, key="chk_exchange",
                            help="Use the exchange your bot or signal group trades on. Binance prices are in USDT.")
    fee_pct = st.number_input("Fee + slippage per trade (%)", 0.0, 2.0, ex.FEES[exchange], 0.01, key=f"chk_fee_{exchange}",
                              help=f"Filled in with {ex.FEE_NOTES[exchange]} (lowest tier, {ex.FEE_AS_OF}). "
                                   "Change it to your own rate, and add a little for slippage.")
    sell_means = st.radio("A SELL signal means…", ["exit to cash", "short"], horizontal=True,
                          help="Most spot traders can only sell what they own (exit to cash).")
    tf_choice = st.selectbox("Candle size", ["Auto-detect", "1h", "6h", "1d"])

run = st.button("Check this strategy", type="primary")
if not run:
    st.stop()

# ------------------------------------------------------------------- run
try:
    with st.spinner("Downloading prices and testing..."):
        if src.startswith("Try"):
            raw = example_signals()
        if raw is None or raw.empty:
            st.warning("Add some signals first.")
            st.stop()
        sig, warns = parse_signals(raw, "short" if sell_means == "short" else "exit")
        if "coin" in sig.columns and sig["coin"].nunique() > 1:
            coin = st.session_state.get("coin_pick") or sig["coin"].mode()[0]
            warns.append(f"Your file has several coins; testing {coin}. (One coin per test.)")
            sig = sig[sig["coin"] == coin]
        product = sig["coin"].iloc[0] if "coin" in sig.columns else "BTC-USD"
        tf = guess_timeframe(sig["time"]) if tf_choice == "Auto-detect" else tf_choice
        g = fc.TIMEFRAMES[tf]

        now = pd.Timestamp.now(tz="UTC")
        first = sig["time"].min()
        if P["days"] and first < now - pd.Timedelta(days=P["days"]):
            nxt = ("Starter tests 1 year; Plus and Pro test the full history." if plan == "free"
                   else "Plus and Pro test the full history.")
            warns.append(f"{P['name']} plan: only the last {P['days']} days are tested. {nxt}")
            first = now - pd.Timedelta(days=P["days"])
        days = int(min(MAX_DAYS[tf], (now - first).days + 3))
        if (now - sig["time"].min()).days + 3 > MAX_DAYS[tf]:
            warns.append(f"Using the most recent {MAX_DAYS[tf]} days for {tf} candles.")
        ex_cap = ex.MAX_DAYS.get(exchange, {}).get(tf)
        if ex_cap and days > ex_cap:
            warns.append(f"{exchange} only provides about {ex_cap} days of {tf} candles, so only that period is tested. "
                         "Pick Coinbase or Binance in Settings for a longer history.")
            days = ex_cap
            first = max(first, now - pd.Timedelta(days=ex_cap))
        px = get_prices(product, tf, days, exchange)

        bars = px.index[px.index >= first.floor(pd.Timedelta(seconds=g))]
        pos_all = build_positions(sig, px.index, g)
        pos = pos_all.reindex(bars)
        fwd = px["close"].pct_change().shift(-1).reindex(bars)
        pos, fwd = pos.iloc[:-1], fwd.iloc[:-1]          # last bar has no next-bar return yet
        if len(pos) < 5:
            raise ValueError("Not enough price history after your first signal to test.")
        fee = fee_pct / 100
        turn = pos.diff().abs().fillna(pos.abs())
        net = pos * fwd - turn * fee
        hold_pos = pd.Series(1.0, index=pos.index)
        hold_net = fwd - hold_pos.diff().abs().fillna(1.0) * fee

        s_stats = equity_stats(net, pos, PPY[tf], fee)
        h_stats = equity_stats(hold_net, hold_pos, PPY[tf], fee)
        p_luck, rand = luck_test(pos.values, fwd.values, fee, s_stats["Total return"])
except Exception as e:
    st.error(f"Couldn't run the test: {e}")
    st.stop()

for w in warns:
    st.info(w)

# ------------------------------------------------------------------ results
icon, title, detail = verdict(s_stats, h_stats, p_luck if P["luck"] else float("nan"), s_stats["Trades"])
if not P["luck"] and icon == "✅":
    icon, title, detail = "🟡", "Beat holding", "Upgrade to Pro to run the luck test and see if it's real skill."
st.markdown(f"## {icon} {title}")
st.write(detail)
st.caption(f"{product} · {tf} candles · {pos.index[0]:%Y-%m-%d} → {pos.index[-1]:%Y-%m-%d} · "
           f"fees {fee_pct:.2f}% per trade · SELL = {sell_means}")

a, b, c = st.columns(3)
a.metric("$1,000 following signals", f"${1000 * (1 + s_stats['Total return']):,.0f}")
b.metric("$1,000 just holding", f"${1000 * (1 + h_stats['Total return']):,.0f}")
c.metric("Trades", f"{s_stats['Trades']:,}")

st.line_chart(pd.DataFrame({"Following signals": (1 + net).cumprod() * 1000,
                            f"Just holding {product.split('-')[0]}": (1 + hold_net).cumprod() * 1000}))

table = pd.DataFrame({"Signals": s_stats, "Just holding": h_stats})
fmt = {"Total return": "{:.1%}", "Per year": "{:.1%}", "Max drawdown": "{:.1%}", "Sharpe": "{:.2f}",
       "Trades": "{:,.0f}", "Time in market": "{:.0%}", "Fees paid (per $1,000)": "${:,.0f}"}
st.dataframe(table.T.style.format(fmt), width="stretch")

st.subheader("🎲 Luck test")
if P["luck"]:
    if np.isnan(p_luck):
        st.write("Not enough data for the luck test.")
    else:
        st.write(f"We moved the same trades to **500 random dates**. **{p_luck:.0%}** of those random versions "
                 f"did as well or better. Under 5% suggests real skill; above 20% suggests luck.")
        hist = pd.Series(rand).clip(-1, 5)
        counts, edges = np.histogram(hist, bins=30)
        st.bar_chart(pd.DataFrame({"random versions": counts},
                                  index=[f"{(edges[i] + edges[i + 1]) / 2:+.0%}" for i in range(len(counts))]))
        st.caption(f"Your strategy's return: {s_stats['Total return']:+.1%}")
else:
    st.info(f"🔒 Pro feature ({PLANS['pro']['price']}). See whether the result is skill or luck.")

st.subheader("📒 Trades")
trades = trade_list(pos, net, px["close"].reindex(pos.index))
if P["trades"]:
    if trades.empty:
        st.write("No completed trades.")
    else:
        wins = (trades["Return"] > 0).mean()
        st.write(f"{len(trades)} trades · {wins:.0%} winners · average {trades['Return'].mean():+.2%} per trade")
        st.dataframe(trades.style.format({"Return": "{:+.2%}", "Entry price": "${:,.4g}"}), width="stretch")
        if P["csv"]:
            st.download_button("Download results (CSV)", pd.DataFrame(
                {"position": pos, "bar_return": fwd, "strategy_net": net, "hold_net": hold_net}).to_csv().encode(),
                "strategy_check.csv", "text/csv")
        else:
            st.caption(f"🔒 CSV export: Plus ({PLANS['plus']['price']}) and Pro.")
else:
    st.info(f"🔒 Starter ({PLANS['starter']['price']}) and up: every trade with its result.")

st.divider()
st.caption("How it works: each signal takes effect at the close of the candle it falls in (no peeking ahead). "
           "Prices from " + exchange + ". Fees are charged on every position change. Educational tool, not financial advice. "
           "We don't recommend any strategy, bot or signal provider.")
