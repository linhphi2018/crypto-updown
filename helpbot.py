"""Help bot and explainer video for the Strategy Checker app (same answers as the website's bot)."""
from __future__ import annotations

import re
from pathlib import Path
import streamlit as st

APP = "https://strategy-checker.streamlit.app"
SITE = "https://linhphi2018.github.io/crypto-updown"
EMAIL = "support@getgaingauge.com"

FAQ = [
    dict(q="What is Strategy Checker?", w=0.5, k=["what is", "what does", "about", "explain", "purpose"],
         a="Strategy Checker tests a trading bot's or signal group's BUY/SELL calls on past prices. You see, "
           "after fees, whether following them beat simply holding the coin, plus a luck test."),
    dict(q="How does it work?", k=["how does", "how it work", "work", "steps", "use it", "start", "get started"],
         a="1. Upload or paste the signals (date, coin, BUY/SELL/EXIT).\n"
           "2. We replay every trade on real exchange prices (Coinbase, Kraken, Binance or Binance.US), with fees.\n"
           "3. You get a verdict: $1,000 following the signals vs. $1,000 just holding.\n\n"
           "There's also a 6-minute video at the top of this page."),
    dict(q="How much does it cost?", k=["price", "pricing", "cost", "plan", "plans", "pay", "paid", "subscription",
                                        "how much", "$", "dollar", "free", "upgrade"],
         a="- **Free:** last 30 days, verdict and chart, all 6 research tools\n"
           "- **Starter $5/month:** last 1 year + trade list\n"
           "- **Plus $10/month:** full history + trade list + CSV export\n"
           "- **Pro $15/month:** everything, including the luck test\n"
           "\n**Crypto tax report (yearly, by transactions per year):** Lite $39 (100), Lite+ $89 (250), "
           "Active $189 (1,000), Active+ $259 (2,500), Max $499 (10,000), Max+ $1,899 (50,000). The summary is free.\n\n"
           "Upgrade in the sidebar. Cancel anytime."),
    dict(q="What research tools are there?",
         k=["tool", "tools", "research", "snapshot", "indicator", "indicators", "rsi", "macd", "golden cross",
            "moving average", "compare", "dca", "dollar cost", "lump sum", "position size", "stop loss",
            "stop-loss", "calculator", "buy signal", "sell signal", "chart"],
         a="Six free tools, in the buttons at the top of this page:\n"
           "- 📈 **Coin snapshot:** price, trends, swings, Fear & Greed\n"
           "- 🚦 **Indicator signals:** what RSI/MACD/moving averages say now, and whether following them beat holding\n"
           "- 📊 **Compare coins**\n- 💰 **DCA vs. lump sum**\n- 🧮 **Position size & risk**\n"
           "- 🏦 **Compare exchanges**\n- 🧾 **Tax report:** profit/loss on every sale (forms with a yearly tax plan)\n\n"
           "They show facts, not buy/sell advice."),
    dict(q="Can it make a crypto tax report?",
         k=["tax", "taxes", "8949", "irs", "capital gain", "gains", "profit and loss", "profit/loss", "cost basis",
            "fifo", "hifo", "turbotax", "accountant", "1099", "statement", "connect", "api key", "sync",
            "wallet address", "import"],
         a="Yes: open **🧾 Tax report** in the buttons at the top. Connect Coinbase, Kraken, Binance.US or a "
           "Bitcoin/Ethereum wallet address, or upload CSV history (Binance and others too). You get profit or loss "
           "on every sale, short-term vs long-term, reward income and what you still hold, with FIFO, HIFO or LIFO.\n\n"
           "Connections are read-only, and keys are used once and never saved.\n\n"
           "The summary is free. The Form 8949 PDF, every sale and the CSVs come with a yearly tax plan, from "
           "Lite at $39 (100 transactions) up to Max+ at $1,899 (50,000). "
           "It's not tax advice, so check it with a tax professional."),
    dict(q="What is the luck test?", k=["luck", "random", "skill", "chance", "significant", "p-value"],
         a="We move the same trades to 500 random dates. If many random versions do as well, the result is "
           "probably luck. Under 5% suggests real skill; above 20% suggests luck. It's in the Pro plan."),
    dict(q="What file format do I need?", k=["csv", "file", "format", "upload", "template", "columns", "paste", "excel"],
         a="A CSV with a **time** column and a **signal** column (BUY, SELL, EXIT or HOLD). A **coin** column "
           "(BTC, ETH, XRP…) is optional. You can also paste signals as text. Use **Download template** below "
           "the upload box."),
    dict(q="Which coins are supported?", k=["coin", "coins", "bitcoin", "btc", "eth", "ethereum", "xrp", "solana",
                                            "sol", "doge", "token", "crypto", "stock", "stocks"],
         a="Any coin listed on Coinbase, Kraken, Binance or Binance.US, e.g. Bitcoin, Ethereum, XRP, Solana, Dogecoin. "
           "Stocks aren't supported yet."),
    dict(q="Is this investment advice?", w=3,
         k=["should i", "what should", "will it go", "go up", "go down", "going up", "going down", "predict",
            "forecast", "advice", "recommend", "should i buy", "should i sell", "which bot", "best bot",
            "make money", "profit", "guarantee"],
         a="No. Strategy Checker only measures how a set of signals would have performed in the past. It doesn't "
           "recommend any strategy, bot, signal provider or trade, and past results don't guarantee future ones."),
    dict(q="Do you store my data?", k=["data", "privacy", "store", "save", "secure", "security", "safe", "personal"],
         a="Your signals are processed to produce your report and aren't saved after your session. Payments are "
           f"handled by Stripe, so we never see your full card number. Details: {SITE}/privacy.html"),
    dict(q="How do I sign up or log in?", k=["sign up", "signup", "login", "log in", "account", "register", "google"],
         a="Click **Sign up / Log in with Google** in the sidebar: one click, no password, no card for the Free plan. "
           "Then choose a paid plan whenever you want. Pay with the same email you signed up with."),
    dict(q="How do I cancel?", w=1.5, k=["cancel", "refund", "stop", "unsubscribe", "billing", "receipt", "charge"],
         a=f"Use the **Manage subscription** link in your Stripe receipt email, or email {EMAIL}. "
           "You keep your plan until the end of the month you paid for."),
    dict(q="I paid but don't see my plan", w=2,
         k=["paid but", "not upgraded", "still free", "plan not", "don't see", "dont see", "doesnt show",
            "doesn't show", "not showing", "upgrade not"],
         a="Refresh the app after a minute or two. Make sure you're logged in with the **same email you paid with**. "
           f"Still stuck? Email {EMAIL} with your receipt."),
    dict(q="Is there a video?", k=["video", "watch", "youtube", "tutorial", "demo"],
         a="Yes: a 6-minute explainer. Open **▶ Watch the 6-minute explainer** at the top of this page."),
    dict(q="Which exchanges are supported?", w=1.5, k=["exchange", "exchanges", "kraken", "binance", "coinbase", "fee", "fees"],
         a="Prices can come from Coinbase, Kraken, Binance or Binance.US (pick under **Prices from**). The trading fee fills in with that exchange's basic rate, and you can change it. Kraken provides about 2 years of daily history; Binance prices are in USDT. The **Compare exchanges** tool shows a coin's price on all four side by side."),
    dict(q="Is there a phone app?", k=["iphone", "android", "phone app", "mobile", "install", "home screen"],
         a=f"Yes! On your phone, open {SITE}/app.html. iPhone: tap Share → **Add to Home Screen**. Android: tap **Install app**."),
    dict(q="Contact a person", k=["contact", "email", "human", "person", "support", "help", "talk", "phone"],
         a=f"Email {EMAIL} and we'll get back to you, usually within a day."),
]
CHIPS = [1, 2, 5, 3, 7, 11]


def answer(text: str) -> str:
    t = f" {text.lower()} "
    best, best_score = None, 0.0
    for f in FAQ:
        s = sum(2 for k in f["k"] if k in t) * f.get("w", 1)
        if s > best_score:
            best, best_score = f, s
    if best_score == 0 and re.match(r"\s*(hi|hello|hey|hola|chao|xin chao)\b", text.lower()):
        return "Hi! 👋 Ask me about pricing, how it works, file formats, privacy or cancelling."
    if best_score == 0 and "thank" in t:
        return "You're welcome! Anything else?"
    return best["a"] if best else (f"I'm not sure about that one. Email {EMAIL} and a person will help, "
                                   "or tap a question above.")


def sidebar() -> None:
    """💬 Help box in the sidebar: tap a common question or type your own."""
    with st.sidebar:
        st.divider()
        st.markdown("**💬 Questions? Ask here**")
        hist = st.session_state.setdefault("help_chat", [])
        cols = st.columns(2)
        for n, i in enumerate(CHIPS):
            if cols[n % 2].button(FAQ[i]["q"], key=f"help_chip_{i}", use_container_width=True):
                hist.append((FAQ[i]["q"], FAQ[i]["a"]))
        with st.form("help_form", clear_on_submit=True, border=False):
            q = st.text_input("Your question", placeholder="Type a question…", label_visibility="collapsed")
            if st.form_submit_button("Ask", use_container_width=True) and q.strip():
                hist.append((q.strip(), answer(q)))
        for q, a in reversed(hist[-3:]):
            with st.chat_message("user"):
                st.write(q)
            with st.chat_message("assistant", avatar="🧪"):
                st.markdown(a)
        if hist and st.button("Clear", key="help_clear"):
            hist.clear(); st.rerun()
        st.caption("Automated answers. Not investment advice.")


def video() -> None:
    """Collapsible explainer video. The URL can be overridden in Secrets: video_url."""
    def secret(key, default):
        try:
            return st.secrets.get(key, default)
        except Exception:  # no Secrets file
            return default
    url = secret("video_url", f"{SITE}/strategy-checker-explainer.mp4")
    vtt = Path(__file__).with_name("strategy-checker-explainer.vtt")
    with st.expander("▶ Watch the 6-minute explainer"):
        if "youtu" in url:
            st.video(url)
        else:
            st.video(url, subtitles={"English": vtt} if vtt.exists() else None)
