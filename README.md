# Crypto Up/Down

Click one button and get a simple answer for Bitcoin, Ethereum and XRP: **BUY**, **SELL**, or **WAIT**. The app also shows how well the signals would have done over recent months.

## Start it (one-time setup, about 5 minutes)

1. Install Python 3.10+ from python.org. On Windows, tick "Add Python to PATH" during setup.
2. Unzip this folder, then open a terminal inside it (Mac: Terminal; Windows: right-click the folder → "Open in Terminal").
3. Run:
   ```
   pip install -r requirements.txt
   streamlit run app.py
   ```
4. Your browser opens the app. Click **Get signals**.

After the first time, you only need `streamlit run app.py`.

## How it works
- Prices come free from Coinbase. No account or API key is needed.
- A machine-learning model (gradient boosting) looks at recent price moves, volatility, momentum and volume. It estimates the chance that the next hour, 6 hours or day closes **up**.
- **BUY** = model is at least 55% sure of UP. **SELL** = at least 55% sure of DOWN. **WAIT** = not sure enough.
- "Can I trust it?" replays the last several months as if you had followed every signal, including fees, and compares that with simply holding the coin.

## Important
This is an educational tool, not financial advice. Most price-prediction models stop working when markets change. Paper trade before using real money.

Command-line version: `python forecast.py --product ETH-USD --timeframe 1d`

---

# Auto-trading bot (`bot.py`)

The bot checks Bitcoin, Ethereum and XRP once per candle (hourly by default):
- **BUY** signal and not holding the coin → it buys $25 worth.
- No BUY signal and holding the coin → it sells.

## Step 1: Paper trade (fake money) for at least 2–4 weeks
```
python bot.py --loop        # keep this window open; it checks every hour
python bot.py --status      # in another window: see profit/loss and trades
```
Every trade is saved to `bot_trades_paper.csv`, which you can open in Excel or Google Sheets.

## Step 2: Going live (real money), only if paper trading made money
1. **Create an API key** with permission to *view* and *trade* only. Never turn on *withdraw/transfer*.
   - **Coinbase:** Coinbase → Settings → API → Advanced Trade / CDP API key.
   - **Kraken:** Kraken → Settings → API → Create key. Tick *Query Funds*, *Query Open/Closed Orders*, *Create & Modify Orders*. Leave *Withdraw Funds* off.
2. **Put the key in your terminal** (never in the code and never on GitHub):
   - Mac: `export KRAKEN_API_KEY="..."` and `export KRAKEN_API_SECRET="..."`
   - Windows PowerShell: `$env:KRAKEN_API_KEY="..."` and `$env:KRAKEN_API_SECRET="..."`
   - For Coinbase, use `COINBASE_API_KEY` and `COINBASE_API_SECRET` instead.
3. **Deposit only a small amount** (for example $100) and start the bot:
   ```
   python bot.py --live --exchange kraken --loop
   python bot.py --live --loop                     # Coinbase
   ```

## Safety limits (all adjustable)
| Setting | Default | Meaning |
|---|---|---|
| `--trade-usd` | 25 | dollars per buy |
| `--max-invested` | 75 | most money in coins at the same time |
| `--max-loss` | 50 | bot stops itself after losing this much |
| `--threshold` | 0.55 | how sure the model must be before buying |
| only trusted coins | on | won't buy a coin whose signals failed the backtest (`--allow-untrusted` turns this off) |

**Emergency stop:** create an empty file named `STOP` in the folder and the bot won't trade. You can also press Ctrl+C. The bot never sells coins it didn't buy.

**Fees matter.** Coinbase and Kraken retail fees are roughly 0.25–0.6% per trade. Hourly trading pays that fee often, which is why the paper test charges 0.6% by default.

The bot has to keep running, so leave your computer on or run it on a small cloud server. Streamlit Cloud only hosts the app; it can't run the bot.
