"""Kalshi's UFC markets: what is there? A probe (F1-08): it saves what the
public market-data API answers and reports, nothing more. No pick, price
or app number reads it.

Kalshi, a US prediction market, publishes markets, prices and price
history with no key. Before any of it is used, this run answers:

  1. Which series are UFC's: the Sports series whose ticker or title says
     UFC or MMA; each one's markets (every status) are saved raw.
  2. Coverage: of the 2025 (and, reported beside it, 2026) UFC bouts on
     file, how many have a winner market
     (an event naming both fighters, expiring within DATE_WINDOW days of the
     card). Settled markets past Kalshi's historical cutoff come from its
     /historical endpoints, asked as well.
  3. Spread: for up to SPREAD_SAMPLE of those bouts (every k-th, in date
     order), one fighter's hourly candles over the three days before the
     card; the last candle ending before 00:00 UTC on the card's date (no
     card has started by then, wherever it is) gives the bid, the ask and
     their gap in cents.
  4. Method markets: how many markets whose title names a way of winning
     (KO, submission, decision, method) expire on or after 2026-09-01.

Decided before any answer was seen (F1-08's plan): a 2025 "close" file is
harvested only if coverage is at least HARVEST_COVERAGE and the median
spread at most HARVEST_SPREAD_CENTS. Even then, before it is used as a
close, the median gap to the books' median price on 2026 bouts priced by
both must be 3 points or less - a later step, not this one. Kalshi prices
are only ever shown as "reference, Kalshi", never as a ticket's payout.

Never raises: what fails is written into the report. A generic
User-Agent; requests are spaced PAUSE seconds apart.

    python engine/probe_kalshi.py    (needs network: GitHub's runner)
"""
import gzip
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

ENGINE = Path(__file__).resolve().parent
sys.path.insert(0, str(ENGINE))

BASE = "https://api.elections.kalshi.com/trade-api/v2"
AGENT = "lines-probe/1.0"
OUT = ENGINE / "data" / "kalshi_probe"
BOUTS = ENGINE / "data" / "UFC_with_mmr_rebuilt_dedup.csv"
PAUSE = 1.0                    # the first run (0.25 s) was answered 429 on three series
RETRIES_429 = 3
MAX_PAGES = 40
DATE_WINDOW = 2
SPREAD_SAMPLE = 60
HARVEST_COVERAGE = 0.70
HARVEST_SPREAD_CENTS = 4
METHOD_FROM = "2026-09-01"
UFC = re.compile(r"\b(ufc|mma)\b", re.I)
# The fight-winner series: their events are one bout with a market per
# fighter. Every prop series (round of victory, rounds, distance, method)
# names both fighters too, and matched beside them each bout twice (the
# second run: 15 of 566 2026 bouts found, the rest dropped as ambiguous).
WINNER_SERIES = re.compile(r"^(UFC|MMA) Fight$", re.I)
METHOD = re.compile(r"\b(ko|tko|knockout|submission|decision|method|how will)\b", re.I)


def get(url, timeout=30, sleep=time.sleep):
    """One answer; a 429 (too many requests) is waited out and asked again,
    up to RETRIES_429 times."""
    import urllib.error
    for k in range(RETRIES_429 + 1):
        req = urllib.request.Request(url, headers={"User-Agent": AGENT, "Accept": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            if err.code != 429 or k == RETRIES_429:
                raise
            sleep(5 * (k + 1))


def _url(path, **q):
    q = {k: v for k, v in q.items() if v is not None}
    return f"{BASE}{path}" + (f"?{urllib.parse.urlencode(q)}" if q else "")


def ufc_series(fetch=get):
    got = fetch(_url("/series", category="Sports"))
    return [s for s in got.get("series") or []
            if UFC.search(str(s.get("ticker", ""))) or UFC.search(str(s.get("title", "")))]


def markets(series, fetch=get, pause=PAUSE, sleep=time.sleep, path="/markets"):
    out, cursor = [], None
    for _ in range(MAX_PAGES):
        got = fetch(_url(path, series_ticker=series, limit=1000, cursor=cursor))
        out += got.get("markets") or []
        cursor = got.get("cursor")
        if not cursor:
            break
        sleep(pause)
    return out


def is_method(m):
    return bool(METHOD.search(" ".join(str(m.get(k) or "") for k in ("title", "subtitle", "yes_sub_title"))))


def _day(text):
    try:
        return datetime.fromisoformat(str(text).replace("Z", "+00:00")).date()
    except ValueError:
        return None


def _when(m):
    return _day(m.get("expected_expiration_time") or m.get("close_time") or m.get("expiration_time") or "")


def _surname(name):
    from name_resolution import norm_name
    parts = [p for p in norm_name(name).split() if p not in {"jr", "sr", "ii", "iii", "iv"}]
    return parts[-1] if parts else ""


def events_of(rows):
    """event_ticker -> {"text": every title and sub-title, lower-cased,
    "day": the earliest expiry, "markets": [...]}."""
    ev = {}
    for m in rows:
        e = ev.setdefault(m.get("event_ticker") or m.get("ticker"), {"text": "", "day": None, "markets": []})
        e["text"] += " " + " ".join(str(m.get(k) or "") for k in ("title", "subtitle", "yes_sub_title", "no_sub_title"))
        d = _when(m)
        if d and (e["day"] is None or d < e["day"]):
            e["day"] = d
        e["markets"].append(m)
    for e in ev.values():
        e["text"] = e["text"].lower()
    return ev


def match_bouts(bouts, events):
    """[(bout, event_ticker)] - an event naming both surnames, expiring
    within DATE_WINDOW days of the card; a bout two events fit is left out.
    `events`: events_of() of the winner markets (method markets left out)."""
    out = []
    for b in bouts:
        a, c = _surname(b["r_name"]), _surname(b["b_name"])
        if not a or not c or a == c:
            continue
        hits = [k for k, e in events.items()
                if e["day"] and abs((e["day"] - b["date"]).days) <= DATE_WINDOW
                and re.search(rf"\b{re.escape(a)}\b", e["text"]) and re.search(rf"\b{re.escape(c)}\b", e["text"])]
        if len(hits) == 1:
            out.append((b, hits[0]))
    return out


def _cents(side, key="close"):
    """A candle's price in cents. Kalshi gives whole cents as integers, and
    dollars as decimal strings or floats ("0.45", 0.45 - the historical
    candles of the third run); both are read."""
    if not isinstance(side, dict):
        return None
    v = side.get(key)
    if v is None:
        v = side.get(f"{key}_dollars")
        return None if v is None else round(float(v) * 100, 2)
    if isinstance(v, int) and not isinstance(v, bool):
        return float(v)
    return round(float(v) * 100, 2)


def spread(series, market, card_day, fetch=get):
    """A settled market past Kalshi's cutoff keeps its candles under
    /historical (the series path answers 404 for it)."""
    import urllib.error
    end = datetime(card_day.year, card_day.month, card_day.day, tzinfo=timezone.utc)
    start = end - timedelta(days=3)
    q = dict(start_ts=int(start.timestamp()), end_ts=int(end.timestamp()), period_interval=60)
    try:
        got = fetch(_url(f"/series/{series}/markets/{market}/candlesticks", **q))
    except urllib.error.HTTPError as err:
        if err.code != 404:
            raise
        got = fetch(_url(f"/historical/markets/{market}/candlesticks", **q))
    candles = [c for c in got.get("candlesticks") or [] if int(c.get("end_period_ts", 0)) <= end.timestamp()]
    if not candles:
        return {"market": market, "why": "no candle in the three days before the card"}
    last = max(candles, key=lambda c: int(c["end_period_ts"]))
    bid, ask = _cents(last.get("yes_bid")), _cents(last.get("yes_ask"))
    return {"market": market, "at": int(last["end_period_ts"]), "bid": bid, "ask": ask,
            "spread": None if bid is None or ask is None else round(ask - bid, 2),
            "volume": last.get("volume")}


def bouts_of(years=(2025, 2026), path=BOUTS):
    import pandas as pd
    d = pd.read_csv(path, usecols=["date", "r_name", "b_name"], low_memory=False)
    d["date"] = pd.to_datetime(d["date"], errors="coerce").dt.date
    d = d[d["date"].map(lambda x: x is not None and getattr(x, "year", None) in years)]
    return d.sort_values("date").to_dict("records")


def bouts_2025(path=BOUTS):
    return bouts_of((2025,), path)


def _median(xs):
    xs = sorted(xs)
    if not xs:
        return None
    k = len(xs) // 2
    return xs[k] if len(xs) % 2 else (xs[k - 1] + xs[k]) / 2


def probe(fetch=get, out_dir=OUT, bouts=None, sleep=time.sleep, log=print):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {"at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "errors": [],
              "thresholds": {"coverage": HARVEST_COVERAGE, "spread_cents": HARVEST_SPREAD_CENTS}}
    try:
        series = ufc_series(fetch)
    except Exception as err:                       # noqa: BLE001 - written into the report
        report["errors"].append(f"series: {err.__class__.__name__}: {str(err)[:200]}")
        series = []
    report["series"] = [{"ticker": s.get("ticker"), "title": s.get("title")} for s in series]
    rows_by_series = {}
    for s in series:
        t = s.get("ticker")
        try:
            rows = markets(t, fetch, sleep=sleep)
        except Exception as err:                   # noqa: BLE001
            report["errors"].append(f"markets {t}: {err.__class__.__name__}: {str(err)[:200]}")
            continue
        rows_by_series[t] = rows
        with gzip.open(out_dir / f"markets_{t}.json.gz", "wt", encoding="utf-8") as f:
            json.dump(rows, f)
        sleep(PAUSE)
    years = {}
    for t, rows in rows_by_series.items():
        for m in rows:
            d = _when(m)
            k = (t, d.year if d else None)
            years[k] = years.get(k, 0) + 1
    report["markets_by_series_year"] = [{"series": t, "year": y, "markets": n} for (t, y), n in sorted(years.items(), key=str)]
    method = [m for rows in rows_by_series.values() for m in rows
              if is_method(m) and (_when(m) or datetime.min.date()).isoformat() >= METHOD_FROM]
    report["method_markets_since"] = {"from": METHOD_FROM, "markets": len(method),
                                      "events": len({m.get("event_ticker") for m in method})}
    # Settled markets past Kalshi's historical cutoff are not in /markets
    # (the first run found fight markets only from 2026-03): ask the
    # historical endpoints too, and say what they answered.
    hist = {"cutoff": None, "answered": {}, "markets": 0}
    try:
        hist["cutoff"] = fetch(_url("/historical/cutoff"))
    except Exception as err:                       # noqa: BLE001
        hist["cutoff"] = f"{err.__class__.__name__}: {str(err)[:160]}"
    for t in list(rows_by_series):
        try:
            old = markets(t, fetch, sleep=sleep, path="/historical/markets")
        except Exception as err:                   # noqa: BLE001
            hist["answered"][t] = f"{err.__class__.__name__}: {str(err)[:120]}"
            continue
        have = {m.get("ticker") for m in rows_by_series[t]}
        new = [m for m in old if m.get("ticker") not in have]
        hist["answered"][t] = len(new)
        hist["markets"] += len(new)
        if new:
            rows_by_series[t] = rows_by_series[t] + new
            with gzip.open(out_dir / f"historical_{t}.json.gz", "wt", encoding="utf-8") as f:
                json.dump(new, f)
        sleep(PAUSE)
    report["historical"] = hist
    if hist["markets"]:
        years = {}
        for t, rows in rows_by_series.items():
            for m in rows:
                d = _when(m)
                k = (t, d.year if d else None)
                years[k] = years.get(k, 0) + 1
        report["markets_by_series_year"] = [{"series": t, "year": y, "markets": n}
                                            for (t, y), n in sorted(years.items(), key=str)]
    try:
        bouts = bouts_of() if bouts is None else bouts
    except Exception as err:                       # noqa: BLE001
        report["errors"].append(f"bouts: {err.__class__.__name__}: {str(err)[:200]}")
        bouts = []
    winners = [s.get("ticker") for s in series if WINNER_SERIES.match(str(s.get("title", "")).strip())]
    report["winner_series"] = winners
    matched, seen = [], set()
    for t in sorted(winners, key=lambda t: "MMA" in t):        # UFC's own series first
        events = events_of([m for m in rows_by_series.get(t, []) if not is_method(m)])
        for b, k in match_bouts([b for b in bouts if id(b) not in seen], events):
            seen.add(id(b))
            matched.append((b, k, t, events[k]))
    matched.sort(key=lambda x: x[0]["date"])
    by_year = {}
    for y in (2025, 2026):
        n = sum(1 for b in bouts if b["date"].year == y)
        got = [(b, k, t, e) for b, k, t, e in matched if b["date"].year == y]
        by_year[y] = (n, got)
        report[f"coverage_{y}"] = {"bouts": n, "matched": len(got), "share": round(len(got) / n, 4) if n else None}
        step = max(1, len(got) // SPREAD_SAMPLE) if got else 1
        spreads = []
        for b, k, t, e in got[::step][:SPREAD_SAMPLE]:
            mk = e["markets"][0].get("ticker")
            try:
                spreads.append(dict(spread(t, mk, b["date"], fetch), card=str(b["date"])))
            except Exception as err:               # noqa: BLE001
                spreads.append({"market": mk, "card": str(b["date"]),
                                "why": f"{err.__class__.__name__}: {str(err)[:120]}"})
            sleep(PAUSE)
        gaps = [x["spread"] for x in spreads if x.get("spread") is not None]
        report[f"spread_{y}"] = {"sampled": len(spreads), "with_quotes": len(gaps), "median_cents": _median(gaps),
                                 "samples": spreads}
    cov, med = report["coverage_2025"]["share"], report["spread_2025"]["median_cents"]
    report["harvest"] = {"ok": bool(cov is not None and med is not None and cov >= HARVEST_COVERAGE
                                    and med <= HARVEST_SPREAD_CENTS),
                         "why": ("no UFC series answered" if not series else
                                 "no 2025 bout matched" if not by_year[2025][1] else
                                 "no quote before a card" if med is None else
                                 f"coverage {cov:.0%} (needs {HARVEST_COVERAGE:.0%}), median spread {med} cents "
                                 f"(needs {HARVEST_SPREAD_CENTS} or less)")}
    (out_dir / "report.json").write_text(json.dumps(report, indent=1, default=str) + "\n")
    log(f"   kalshi: {len(series)} UFC series, {sum(map(len, rows_by_series.values()))} markets; 2025 coverage "
        f"{report['coverage_2025']}; median spread {med}; harvest {report['harvest']['ok']}")
    return report


if __name__ == "__main__":
    probe()
