"""Settings shared by every module. Nothing here is secret.

Override with environment variables rather than editing, so a run's settings
are visible in the command that started it.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent          # market/


def _load_dotenv(path: Path) -> None:
    """KEY=value lines from market/.env (gitignored); real environment wins."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv(ROOT / ".env")
DATA = Path(os.environ.get("BUTTERFLY_DATA", ROOT / "data"))
PRICES_DIR = DATA / "prices"
MACRO_DIR = DATA / "macro"
FX_DIR = DATA / "fx"
FILINGS_DIR = DATA / "filings"
NEWS_DIR = DATA / "news"
POLY_DIR = DATA / "polymarket"
REPORTS_DIR = DATA / "reports"

# Polymarket public read-only APIs (no key).
GAMMA_URL = "https://gamma-api.polymarket.com"
CLOB_URL = "https://clob.polymarket.com"
DATA_API_URL = "https://data-api.polymarket.com"   # price history moved here (clob's returns 410 since Dec 2026)
POLY_SAMPLE_PCT = int(os.environ.get("POLY_SAMPLE_PCT", "100"))     # deterministic share of events
POLY_MAX_MINUTES = float(os.environ.get("POLY_MAX_MINUTES", "240"))  # stop fetching and save by then
POLY_RPS = float(os.environ.get("POLY_RPS", "4"))                    # requests per second
LEDGER_PATH = Path(os.environ.get("BUTTERFLY_LEDGER", DATA / "ledger.jsonl"))
GRAPH_PATH = Path(os.environ.get("BUTTERFLY_GRAPH", DATA / "graph.json"))

# Cost of one buy or one sell, as a fraction of the amount traded. It depends on
# the route:
#   Kraken Pro order book: 0.10% taker fee (makers get a 0.02% rebate) plus half
#     the bid/ask spread. Measured 2026-12-20 on the 18 pairs trading that day:
#     median full spread 0.03%. 0.15% per side leaves room for thinner names and
#     slippage until the weekday census (data/kraken/spreads.csv) says otherwise.
#   App Buy button / convert: a 1% spread built into the price
#     (kraken.com/legal/xstocks), ~2% round trip. Don't trade this way.
SPREAD_PER_SIDE = float(os.environ.get("BUTTERFLY_SPREAD", "0.0015"))
INSTANT_BUY_COST = 0.01

# Benchmark every prediction is measured against.
BENCHMARK = "SPY"

# SEC requires automated clients to name themselves *and a contact email* in
# the User-Agent (sec.gov/os/accessing-edgar-data) and answers 403 otherwise.
# There is deliberately no default: set e.g.
#   SEC_USER_AGENT="Your Name your@email"
SEC_USER_AGENT = os.environ.get("SEC_USER_AGENT") or None
# Everything else is sent with the HTTP library's own User-Agent; some sites
# (FRED) refuse unfamiliar custom names.
HTTP_USER_AGENT = os.environ.get("HTTP_USER_AGENT") or None

# Underlying tickers that Kraken lists as xStocks (checked 2026-12-20 against
# the AssetPairs API; TLT, WMT, COST, BA and DIS are not listed). The list changes.
UNIVERSE = [
    "SPY", "QQQ", "IWM", "GLD", "SGOV",          # SGOV: T-bills, the "cash" leg
    "XLE", "ITA", "GDX",                         # energy, defense, gold miners: event-sensitive
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA",
    "JPM", "XOM", "CVX", "KO", "PG", "UNH", "LLY",
    "AMD", "INTC", "AVGO", "NFLX", "PFE", "MRK", "MCD", "CRM",
]

# Macro series pulled from FRED (fred.stlouisfed.org). Free, no key.
FRED_SERIES = {
    "DGS10": "10-year Treasury yield",
    "DGS2": "2-year Treasury yield",
    "DTB3": "3-month Treasury bill",
    "DCOILWTICO": "WTI crude oil",
    "DCOILBRENTEU": "Brent crude oil",
    "DHHNGSP": "Henry Hub natural gas",
    "DTWEXBGS": "Trade-weighted US dollar (broad)",
    "VIXCLS": "VIX",
    "BAMLH0A0HYM2": "High-yield credit spread",
    "T10YIE": "10-year breakeven inflation",
    "SP500": "S&P 500 index (price only, ~10 years)",
}

FX_BASE = "USD"
FX_SYMBOLS = ["EUR", "JPY", "GBP", "CNY", "CAD", "MXN", "BRL", "CHF", "AUD", "INR", "KRW"]
