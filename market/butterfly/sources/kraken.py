"""Kraken public market data for xStocks (no key): the pair list, live
bid/ask spreads and daily candles.

Two ways to buy an xStock on Kraken cost very different amounts:
  * the app's Buy button / converting: a 1% spread built into the price
    (kraken.com/legal/xstocks), so ~2% for a round trip;
  * the Kraken Pro order book: a 0.10% taker fee (or a 0.02% rebate for
    limit orders that rest on the book) plus the bid/ask spread, which
    `spread_census` measures.

Candles are UTC days. A US trading day D maps to the candle that opens at
00:00 UTC on D, which closes at 19:00-20:00 New York time: after the
4 pm close, so it includes some after-hours trading. xStock tokens track the
share price; how dividends show up in the token price is not verified here.
"""
from __future__ import annotations

import csv
from datetime import datetime, timezone

import pandas as pd

from .. import config
from ..http import FetchError, get

API = "https://api.kraken.com/0/public"
ASSET_CLASS = {"asset_class": "tokenized_asset"}
CENSUS_COLUMNS = ["ts", "pair", "status", "bid", "ask", "spread_pct", "volume_24h_usd", "trades_24h"]


def _call(endpoint: str, params: dict) -> dict:
    r = get(f"{API}/{endpoint}", params=params)
    body = r.json()
    if body.get("error"):
        raise FetchError(f"kraken {endpoint}: {body['error']}")
    return body["result"]


def pair_for(ticker: str) -> str:
    """SPY -> SPYxUSD. Class shares drop the dot (BRK.B -> BRKBxUSD)."""
    return ticker.upper().replace(".", "").replace("-", "") + "xUSD"


def xstock_pairs() -> dict[str, dict]:
    """Every xStock/USD pair Kraken lists, with its status (online, post_only...)."""
    res = _call("AssetPairs", {"aclass_base": "tokenized_asset"})
    return {k: v for k, v in res.items() if k.endswith("xUSD")}


def parse_ticker(res: dict, statuses: dict[str, str], ts: str) -> list[dict]:
    rows = []
    for pair, v in res.items():
        bid, ask = float(v["b"][0]), float(v["a"][0])
        ok = bid > 0 and ask > bid
        rows.append({"ts": ts, "pair": pair, "status": statuses.get(pair, ""), "bid": bid, "ask": ask,
                     "spread_pct": round((ask - bid) / ((ask + bid) / 2) * 100, 5) if ok else None,
                     "volume_24h_usd": round(float(v["v"][1]) * float(v["p"][1]), 2),
                     "trades_24h": int(v["t"][1])})
    return rows


def spread_census() -> list[dict]:
    """Snapshot bid/ask for every listed xStock and append it to
    data/kraken/spreads.csv (one row per pair per run)."""
    pairs = xstock_pairs()
    statuses = {k: v.get("status", "") for k, v in pairs.items()}
    names = sorted(pairs)
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    rows = []
    for i in range(0, len(names), 40):
        rows += parse_ticker(_call("Ticker", {**ASSET_CLASS, "pair": ",".join(names[i:i + 40])}), statuses, ts)
    path = config.DATA / "kraken" / "spreads.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CENSUS_COLUMNS)
        if new:
            w.writeheader()
        w.writerows(rows)
    return rows


def summarize_census(rows: list[dict]) -> dict:
    """Median and quartiles of the full spread over pairs that are trading
    with both sides quoted."""
    sp = sorted(r["spread_pct"] for r in rows if r["spread_pct"] is not None and r["status"] == "online")
    if not sp:
        return {"n": 0}
    q = lambda f: sp[min(int(f * len(sp)), len(sp) - 1)]
    return {"n": len(sp), "median_pct": q(0.5), "p25_pct": q(0.25), "p75_pct": q(0.75), "p90_pct": q(0.9)}


def parse_ohlc(rows: list[list]) -> pd.DataFrame:
    """Kraken daily candles -> date, close, adj_close, source, trades.
    Weekend candles and candles with no trades are dropped: they are not
    US trading days, or the close is just a carried-over price."""
    df = pd.DataFrame(rows, columns=["t", "open", "high", "low", "close", "vwap", "volume", "count"])
    df["date"] = pd.to_datetime(df["t"].astype(int), unit="s", utc=True).dt.strftime("%Y-%m-%d")
    df = df[(pd.to_datetime(df["date"]).dt.dayofweek < 5) & (df["count"].astype(int) > 0)]
    out = pd.DataFrame({"date": df["date"], "close": df["close"].astype(float)})
    out["adj_close"] = out["close"]
    out["source"] = "kraken"
    out["trades"] = df["count"].astype(int).to_numpy()
    return out.reset_index(drop=True)


def daily(ticker: str) -> pd.DataFrame:
    """Daily candles since the xStock was listed (Kraken returns at most 720)."""
    res = _call("OHLC", {**ASSET_CLASS, "pair": pair_for(ticker), "interval": 1440, "since": 0})
    rows = next(v for k, v in res.items() if k != "last")
    return parse_ohlc(rows)
