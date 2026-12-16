"""
Direct connections for the crypto tax report.

- Coinbase: "Connect with Coinbase" (OAuth2, read-only scopes). Token is used once and then revoked.
- Kraken and Binance.US: the user pastes a READ-ONLY API key. It's used for this import only and never saved.
- Wallets: a public Bitcoin address (mempool.space) or Ethereum address (Blockscout). No key at all.

Every function returns a taxes.Parsed (events + skipped counts + warnings), so connected data
goes through exactly the same cost-basis engine as uploaded CSVs.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
import time
import urllib.parse
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests

import taxes as tx
from taxes import Event, Parsed

UA = {"User-Agent": "strategy-checker-tax"}


class ConnectError(Exception):
    """A message that is safe and useful to show the user."""


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(float(ts), tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


# ===================================================================== Kraken
KRAKEN = "https://api.kraken.com"


def kraken_sign(path: str, data: dict, secret: str) -> str:
    post = urllib.parse.urlencode(data)
    digest = hashlib.sha256((str(data["nonce"]) + post).encode()).digest()
    mac = hmac.new(base64.b64decode(secret), path.encode() + digest, hashlib.sha512)
    return base64.b64encode(mac.digest()).decode()


def _kraken_private(method: str, key: str, secret: str, data: dict | None = None) -> dict:
    path = f"/0/private/{method}"
    for attempt in range(6):
        body = dict(data or {}, nonce=str(int(time.time() * 1000)))
        try:
            sig = kraken_sign(path, body, secret)
        except Exception:
            raise ConnectError("That private key doesn't look right. Copy the whole 'Private Key' from Kraken.")
        r = requests.post(KRAKEN + path, data=body, timeout=30,
                          headers={**UA, "API-Key": key.strip(), "API-Sign": sig})
        r.raise_for_status()
        js = r.json()
        errs = js.get("error") or []
        if not errs:
            return js["result"]
        err = ", ".join(errs)
        if "Rate limit" in err or "Throttled" in err:
            time.sleep(4 + 3 * attempt)
            continue
        if "Invalid key" in err or "Invalid signature" in err:
            raise ConnectError("Kraken didn't accept this key. Check that you copied both the API key and the private key.")
        if "Permission denied" in err:
            raise ConnectError("This key needs the 'Query Funds' and 'Query Ledger Entries' permissions (and nothing else).")
        if "Invalid nonce" in err:
            time.sleep(1)
            continue
        raise ConnectError(f"Kraken said: {err}")
    raise ConnectError("Kraken is rate-limiting this key. Wait a minute and try again.")


def kraken_import(key: str, secret: str, progress=None) -> Parsed:
    rows, ofs, total = [], 0, None
    while total is None or ofs < total:
        res = _kraken_private("Ledgers", key, secret, {"ofs": ofs, "type": "all"})
        total = int(res.get("count", 0))
        led = res.get("ledger", {})
        if not led:
            break
        for lid, e in led.items():
            rows.append({"txid": lid, "refid": e.get("refid", lid), "time": _iso(e["time"]), "type": e.get("type", ""),
                         "subtype": e.get("subtype", ""), "asset": e.get("asset", ""),
                         "amount": e.get("amount", "0"), "fee": e.get("fee", "0")})
        ofs += len(led)
        if progress:
            progress(min(ofs / max(total, 1), 1.0), f"Kraken: {ofs:,} of {total:,} ledger entries")
        time.sleep(1.2)                     # stay under Kraken's API counter
    if not rows:
        p = Parsed(source="Kraken (connected)")
        p.warnings.append("Kraken returned no ledger entries for this key.")
        return p
    p = tx.parse_kraken(pd.DataFrame(rows), "Kraken")
    p.source = "Kraken (connected)"
    return p


# ===================================================================== Binance.US
BINANCE_US = "https://api.binance.us"
QUOTES_US = ["USD", "USDT", "USDC", "BUSD", "BTC", "ETH"]


def binance_sign(query: str, secret: str) -> str:
    return hmac.new(secret.encode(), query.encode(), hashlib.sha256).hexdigest()


class BinanceUS:
    def __init__(self, key: str, secret: str):
        self.key, self.secret = key.strip(), secret.strip()
        try:
            server = requests.get(BINANCE_US + "/api/v3/time", headers=UA, timeout=15).json()["serverTime"]
            self.offset = int(server) - int(time.time() * 1000)
        except Exception:
            self.offset = 0

    def get(self, path: str, params: dict | None = None, signed: bool = True):
        params = dict(params or {})
        for attempt in range(5):
            if signed:
                params.update(timestamp=int(time.time() * 1000) + self.offset, recvWindow=10000)
                params.pop("signature", None)
                q = urllib.parse.urlencode(params)
                q += "&signature=" + binance_sign(q, self.secret)
            else:
                q = urllib.parse.urlencode(params)
            r = requests.get(f"{BINANCE_US}{path}?{q}", timeout=30, headers={**UA, "X-MBX-APIKEY": self.key})
            if r.status_code in (418, 429):
                time.sleep(int(r.headers.get("Retry-After", 5 * (attempt + 1))))
                continue
            if r.status_code == 451:
                raise ConnectError("Binance.US blocks requests from this server's location.")
            if r.status_code >= 400:
                try:
                    js = r.json()
                    code, msg = js.get("code"), js.get("msg", "")
                except Exception:
                    code, msg = r.status_code, r.text[:200]
                if code in (-2014, -2015, -1022):
                    raise ConnectError("Binance.US didn't accept this key. Check the API key and secret, and that "
                                       "the key isn't limited to other IP addresses.")
                raise ConnectError(f"Binance.US said: {msg or code}")
            return r.json()
        raise ConnectError("Binance.US is rate-limiting this key. Wait a minute and try again.")


def binanceus_import(key: str, secret: str, extra_coins: str = "", progress=None) -> Parsed:
    api = BinanceUS(key, secret)
    p = Parsed(source="Binance.US (connected)")
    # Refuse keys that can trade or withdraw, when Binance.US tells us.
    try:
        rest = api.get("/sapi/v1/account/apiRestrictions")
        if rest.get("enableWithdrawals") or rest.get("enableSpotAndMarginTrading") or rest.get("enableMargin"):
            raise ConnectError("For your safety, use a key with only 'Read' (or 'Enable Reading') turned on. "
                               "This key can trade or withdraw, so we didn't use it. Delete it on Binance.US.")
    except ConnectError as e:
        if "safety" in str(e):
            raise
        p.warnings.append("Couldn't check this key's permissions. Make sure it's read-only.")
    acct = api.get("/api/v3/account")
    coins = {b["asset"].upper() for b in acct.get("balances", [])
             if float(b.get("free", 0)) + float(b.get("locked", 0)) > 0}
    coins |= {c.strip().upper() for c in extra_coins.replace(";", ",").split(",") if c.strip()}
    coins -= set(tx.CASH)
    info = api.get("/api/v3/exchangeInfo", signed=False)
    symbols = [(s["symbol"], s["baseAsset"], s["quoteAsset"]) for s in info.get("symbols", [])
               if s["baseAsset"] in coins and s["quoteAsset"] in QUOTES_US]
    if not symbols:
        p.warnings.append("No coins found in this account. If you sold everything, type the coins you traded "
                          "(e.g. BTC, ETH, SOL) in 'Coins you traded' and connect again.")
        return p
    rows = []
    for i, (sym, base, quote) in enumerate(symbols):
        from_id = 0
        while True:
            trades = api.get("/api/v3/myTrades", {"symbol": sym, "limit": 1000, "fromId": from_id})
            for t in trades:
                rows.append({"Date(UTC)": _iso(t["time"] / 1000), "Pair": sym,
                             "Side": "BUY" if t.get("isBuyer") else "SELL",
                             "Executed": f"{t['qty']}{base}", "Amount": f"{t['quoteQty']}{quote}",
                             "Fee": f"{t.get('commission', '0')}{t.get('commissionAsset', quote)}"})
            if len(trades) < 1000:
                break
            from_id = int(trades[-1]["id"]) + 1
            time.sleep(0.3)
        if progress:
            progress((i + 1) / len(symbols), f"Binance.US: checked {i + 1} of {len(symbols)} markets")
        time.sleep(0.3)
    if rows:
        trades_p = tx.parse_binance(pd.DataFrame(rows), "Binance.US")
        p.events += trades_p.events
        p.warnings += trades_p.warnings
        for k, v in trades_p.skipped.items():
            p.skipped[k] = p.skipped.get(k, 0) + v
    # Crypto deposits and withdrawals (90-day windows), so moved coins keep their cost basis.
    try:
        start = min([pd.Timestamp(r["Date(UTC)"], tz="UTC") for r in rows] or [pd.Timestamp("2019-09-01", tz="UTC")])
        start = min(start - pd.Timedelta(days=30), pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=89))
        t0 = start
        while t0 < pd.Timestamp.now(tz="UTC"):
            t1 = t0 + pd.Timedelta(days=89)
            rng = {"startTime": int(t0.timestamp() * 1000), "endTime": int(t1.timestamp() * 1000)}
            for d in api.get("/sapi/v1/capital/deposit/hisrec", rng) or []:
                a = tx.norm_asset(d.get("coin", ""))
                if a not in tx.CASH and str(d.get("status")) in ("1", "6"):
                    p.events.append(Event(pd.Timestamp(int(d["insertTime"]), unit="ms", tz="UTC"), "in", a,
                                          float(d["amount"]), account="Binance.US"))
            for w in api.get("/sapi/v1/capital/withdraw/history", rng) or []:
                a = tx.norm_asset(w.get("coin", ""))
                if a not in tx.CASH and str(w.get("status")) == "6":
                    when = pd.Timestamp(w.get("applyTime") or w.get("completeTime"), tz="UTC")
                    p.events.append(Event(when, "out", a, float(w["amount"]) + float(w.get("transactionFee", 0) or 0),
                                          account="Binance.US"))
            t0 = t1
            time.sleep(0.3)
    except ConnectError:
        p.warnings.append("Couldn't read deposits and withdrawals from Binance.US, so coins you moved in or out "
                          "may show missing cost basis.")
    p.warnings.append("Binance.US staking rewards aren't imported by the connection yet. Add them with the template.")
    return p


# ===================================================================== Coinbase (OAuth2)
CB_AUTH = "https://login.coinbase.com/oauth2/auth"
CB_TOKEN = "https://login.coinbase.com/oauth2/token"
CB_REVOKE = "https://login.coinbase.com/oauth2/revoke"
CB_API = "https://api.coinbase.com"
CB_SCOPES = "wallet:accounts:read,wallet:transactions:read"


def _cb_mac(secret: str, msg: str) -> str:
    return hmac.new(secret.encode(), msg.encode(), hashlib.sha256).hexdigest()


def coinbase_auth_url(client_id: str, client_secret: str, redirect_uri: str) -> str:
    """The state carries a timestamp and a signature, so the return trip can be checked without storing anything.
    The PKCE verifier is derived from the state with our client secret, so it never has to be stored either."""
    nonce = secrets.token_hex(8)
    ts = str(int(time.time()))
    state = f"cb.{ts}.{nonce}.{_cb_mac(client_secret, ts + nonce)[:24]}"
    verifier = _cb_mac(client_secret, "pkce" + state)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).decode().rstrip("=")
    q = urllib.parse.urlencode({"response_type": "code", "client_id": client_id, "redirect_uri": redirect_uri,
                                "scope": CB_SCOPES, "state": state, "code_challenge": challenge,
                                "code_challenge_method": "S256"})
    return f"{CB_AUTH}?{q}"


def coinbase_state_ok(state: str, client_secret: str, max_age: int = 900) -> bool:
    try:
        tag, ts, nonce, sig = state.split(".")
    except ValueError:
        return False
    return (tag == "cb" and hmac.compare_digest(sig, _cb_mac(client_secret, ts + nonce)[:24])
            and 0 <= time.time() - int(ts) <= max_age)


def coinbase_exchange(code: str, state: str, client_id: str, client_secret: str, redirect_uri: str) -> str:
    r = requests.post(CB_TOKEN, timeout=30, headers=UA, data={
        "grant_type": "authorization_code", "code": code, "client_id": client_id, "client_secret": client_secret,
        "redirect_uri": redirect_uri, "code_verifier": _cb_mac(client_secret, "pkce" + state)})
    if r.status_code >= 400:
        raise ConnectError("Coinbase didn't complete the connection (the link may have expired). Please try again.")
    return r.json()["access_token"]


def coinbase_revoke(token: str, client_id: str, client_secret: str) -> None:
    try:
        requests.post(CB_REVOKE, timeout=15, headers=UA,
                      data={"token": token, "client_id": client_id, "client_secret": client_secret})
    except Exception:
        pass


def _cb_get_all(path: str, token: str) -> list[dict]:
    out, nxt = [], path
    while nxt:
        sep = "&" if "?" in nxt else "?"
        url = CB_API + nxt + ("" if "limit=" in nxt else f"{sep}limit=100")
        for attempt in range(4):
            r = requests.get(url, timeout=30, headers={**UA, "Authorization": f"Bearer {token}", "CB-VERSION": "2024-08-01"})
            if r.status_code == 429:
                time.sleep(3 * (attempt + 1))
                continue
            break
        if r.status_code == 401:
            raise ConnectError("Coinbase access expired. Please connect again.")
        r.raise_for_status()
        js = r.json()
        out += js.get("data", [])
        nxt = (js.get("pagination") or {}).get("next_uri")
    return out


CBX_BUY = {"buy", "retail_simple_dust"}
CBX_SELL = {"sell"}
CBX_INCOME = {"staking_reward", "inflation_reward", "interest", "earn_payout", "incentives_rewards_payout",
              "coinbase_earn", "learning_reward", "reward", "airdrop", "delegate_reward", "subscription_rebate"}
CBX_TRANSFER = {"send", "receive", "request", "transfer", "deposit", "withdrawal", "tx"}
CBX_INTERNAL = {"exchange_deposit", "exchange_withdrawal", "pro_deposit", "pro_withdrawal", "staking_transfer",
                "unstaking_transfer", "retail_unstaking_transfer", "retail_staking_transfer", "vault_withdrawal",
                "vault_deposit", "fiat_deposit", "fiat_withdrawal", "wrap_asset", "unwrap_asset"}


def coinbase_to_events(txs: list[dict]) -> Parsed:
    """Map Coinbase v2 transactions to tax events. native_amount (USD) is the value at the time."""
    p = Parsed(source="Coinbase (connected)")
    for t in txs:
        if t.get("status") not in (None, "completed"):
            p.skip("not completed")
            continue
        a = tx.norm_asset((t.get("amount") or {}).get("currency", ""))
        q = float((t.get("amount") or {}).get("amount", 0) or 0)
        nat = t.get("native_amount") or {}
        usd = abs(float(nat.get("amount", 0) or 0)) if nat.get("currency", "USD") == "USD" else np.nan
        typ = str(t.get("type", "")).lower()
        when = pd.Timestamp(t.get("created_at"))
        when = when.tz_convert("UTC") if when.tzinfo else when.tz_localize("UTC")
        if a in tx.CASH or a in tx.FIAT_OTHER or q == 0:
            p.skip("cash or zero amount")
            continue
        if nat.get("currency", "USD") != "USD" and typ not in CBX_TRANSFER | CBX_INTERNAL:
            p.skip(f"valued in {nat.get('currency')} (only USD is supported)")
            continue
        if typ == "advanced_trade_fill":
            fill = t.get("advanced_trade_fill") or {}
            fee = float(fill.get("commission", 0) or 0)
            if q > 0:
                p.events.append(Event(when, "buy", a, q, usd + fee, "Coinbase", order=-1))
            else:
                p.events.append(Event(when, "sell", a, -q, usd - fee, "Coinbase"))
        elif typ in CBX_BUY or (typ == "trade" and q > 0):
            p.events.append(Event(when, "buy", a, abs(q), usd, "Coinbase", "convert" if typ == "trade" else "", order=-1))
        elif typ in CBX_SELL or (typ == "trade" and q < 0):
            p.events.append(Event(when, "sell", a, abs(q), usd, "Coinbase", "convert" if typ == "trade" else ""))
        elif typ in CBX_INCOME or "reward" in typ or "payout" in typ:
            if q > 0:
                p.events.append(Event(when, "income", a, q, usd, "Coinbase", typ.replace("_", " ").title()))
            else:
                p.skip(f"negative {typ}")
        elif typ in CBX_TRANSFER:
            p.events.append(Event(when, "in" if q > 0 else "out", a, abs(q), account="Coinbase"))
        elif typ in CBX_INTERNAL:
            p.skip("internal Coinbase move (not taxable)")
        else:
            p.skip(f"type '{typ}'")
    p.warnings.append("Coinbase connection: buys and sells use Coinbase's USD value at the time. Simple "
                      "buy/sell fees may not be included; the Coinbase CSV export includes them if you want exact fees.")
    return p


def coinbase_import(token: str, progress=None) -> Parsed:
    accounts = _cb_get_all("/v2/accounts", token)
    txs = []
    for i, acc in enumerate(accounts):
        code = ((acc.get("currency") or {}).get("code") if isinstance(acc.get("currency"), dict)
                else acc.get("currency")) or ""
        if code.upper() in tx.CASH or code.upper() in tx.FIAT_OTHER:
            continue
        txs += _cb_get_all(f"/v2/accounts/{acc['id']}/transactions", token)
        if progress:
            progress((i + 1) / max(len(accounts), 1), f"Coinbase: read {i + 1} of {len(accounts)} wallets")
    return coinbase_to_events(txs)


# ===================================================================== Wallet addresses
MEMPOOL = "https://mempool.space/api"
BLOCKSCOUT = "https://eth.blockscout.com/api"


def _json(url: str, params: dict | None = None):
    for attempt in range(4):
        r = requests.get(url, params=params, headers=UA, timeout=30)
        if r.status_code == 429:
            time.sleep(3 * (attempt + 1))
            continue
        if r.status_code == 400:
            raise ConnectError("That address wasn't recognized.")
        r.raise_for_status()
        return r.json()
    raise ConnectError("The blockchain service is busy. Try again in a minute.")


def btc_tx_events(address: str, txs: list[dict], account: str) -> list[Event]:
    evs = []
    for t in txs:
        if not (t.get("status") or {}).get("confirmed"):
            continue
        sent = sum(i["prevout"]["value"] for i in t.get("vin", [])
                   if (i.get("prevout") or {}).get("scriptpubkey_address") == address)
        got = sum(o["value"] for o in t.get("vout", []) if o.get("scriptpubkey_address") == address)
        net = (got - sent) / 1e8
        when = pd.Timestamp(int(t["status"]["block_time"]), unit="s", tz="UTC")
        if net > 1e-9:
            evs.append(Event(when, "in", "BTC", net, account=account))
        elif net < -1e-9:
            # we paid the network fee only if every input was ours; the fee is a small sale of BTC
            all_mine = all((i.get("prevout") or {}).get("scriptpubkey_address") == address for i in t.get("vin", []))
            fee = (t.get("fee") or 0) / 1e8 if all_mine else 0.0
            if -net - fee > 1e-9:
                evs.append(Event(when, "out", "BTC", -net - fee, account=account))
            if fee > 0:
                evs.append(Event(when, "sell", "BTC", fee, tx.usd_value("BTC", fee, when, when - pd.Timedelta(days=30)),
                                 account, "network fee", order=1))
    return evs


def btc_import(address: str, progress=None) -> Parsed:
    address = address.strip()
    account = f"BTC wallet {address[:6]}…{address[-4:]}"
    txs, last = [], None
    while True:
        page = _json(f"{MEMPOOL}/address/{address}/txs/chain" + (f"/{last}" if last else ""))
        txs += page
        if progress:
            progress(0.5, f"Bitcoin: {len(txs)} transactions")
        if len(page) < 25 or len(txs) > 5000:
            break
        last = page[-1]["txid"]
        time.sleep(0.3)
    p = Parsed(source=account)
    p.events = btc_tx_events(address, txs, account)
    p.warnings.append("Wallet addresses add coins in and out (transfers). Coins received from outside your "
                      "connected exchanges show as missing cost basis until you add the purchase. Wallets that use "
                      "many addresses (xpub) need each address added.")
    return p


def eth_tx_events(address: str, normal: list[dict], tokens: list[dict], account: str) -> list[Event]:
    me, evs = address.lower(), []
    for t in normal:
        if str(t.get("isError", "0")) == "1":
            continue
        when = pd.Timestamp(int(t["timeStamp"]), unit="s", tz="UTC")
        val = int(t.get("value", 0) or 0) / 1e18
        if t.get("to", "").lower() == me and val > 0:
            evs.append(Event(when, "in", "ETH", val, account=account))
        elif t.get("from", "").lower() == me:
            fee = int(t.get("gasUsed", 0) or 0) * int(t.get("gasPrice", 0) or 0) / 1e18
            if val + fee > 0:
                evs.append(Event(when, "out", "ETH", val + fee, account=account))
    for t in tokens:
        sym = tx.norm_asset(t.get("tokenSymbol", ""))
        if not sym or sym in tx.CASH:
            continue
        dec = int(t.get("tokenDecimal", 18) or 18)
        val = int(t.get("value", 0) or 0) / 10 ** dec
        when = pd.Timestamp(int(t["timeStamp"]), unit="s", tz="UTC")
        if t.get("to", "").lower() == me:
            evs.append(Event(when, "in", sym, val, account=account))
        elif t.get("from", "").lower() == me:
            evs.append(Event(when, "out", sym, val, account=account))
    return evs


def eth_import(address: str, progress=None) -> Parsed:
    address = address.strip()
    if not (address.startswith("0x") and len(address) == 42):
        raise ConnectError("An Ethereum address starts with 0x and has 42 characters.")
    account = f"ETH wallet {address[:6]}…{address[-4:]}"
    q = {"module": "account", "address": address, "sort": "asc"}
    normal = (_json(BLOCKSCOUT, {**q, "action": "txlist"}) or {}).get("result") or []
    if progress:
        progress(0.5, "Ethereum: reading token transfers")
    tokens = (_json(BLOCKSCOUT, {**q, "action": "tokentx"}) or {}).get("result") or []
    p = Parsed(source=account)
    p.events = eth_tx_events(address, normal if isinstance(normal, list) else [],
                             tokens if isinstance(tokens, list) else [], account)
    p.warnings.append("Wallet addresses add coins in and out (transfers). Swaps and other DeFi inside the wallet "
                      "aren't counted as sales yet, so add those yourself with the template.")
    return p
