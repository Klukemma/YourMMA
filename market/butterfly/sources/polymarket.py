"""Polymarket: events, markets, resolutions and daily price history.

Public read-only APIs, no key:
  gamma-api  /events/keyset   events with their markets (cursor paging, 100 a page)
  data-api   /v2/prices-history  a token's price series (interval=max). The clob
             endpoint used until Dec 2026 (fidelity=1440, daily) now answers
             410; v2 gives 12h snapshots for old markets, finer for recent
             ones. A stamp is the price as of that moment (checked: see
             studies/spec_a.py). The final point (resolution_seconds 0) is the
             current/final price, not a snapshot, and is dropped.

Storage under data/polymarket/ (gzipped JSON lines, append-only):
  markets_closed.jsonl.gz      one row per market of every closed event fetched
  history/batch-*.jsonl.gz     {"token": ..., "points": [[ts, p], ...]}
  history/index.txt            tokens already fetched (closed history never changes)
  open/YYYY-MM-DD.jsonl.gz     spread census of open markets: bid, ask, last

Everything about a market is reduced to its first token ("token 0"): for Yes/No
markets that is Yes, for team-vs-team markets the first team. The study works
with max(p, 1-p), so which side is called "yes" never matters.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .. import config
from ..http import FetchError, get

_LAST = [0.0]


def _pace():
    wait = 1.0 / config.POLY_RPS - (time.monotonic() - _LAST[0])
    if wait > 0:
        time.sleep(wait)
    _LAST[0] = time.monotonic()


# ---------- pure helpers (tested offline) ----------

def parse_time(s) -> datetime | None:
    """Gamma mixes '2025-12-31T00:00:00Z', '2026-02-04 12:01:44+00' and
    microsecond forms."""
    if not s:
        return None
    s = str(s).strip().replace(" ", "T").replace("Z", "+00:00")
    if re.search(r"[+-]\d\d$", s):
        s += ":00"
    try:
        t = datetime.fromisoformat(s)
    except ValueError:
        return None
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


def _jlist(v):
    if isinstance(v, list):
        return v
    try:
        return json.loads(v) if v else []
    except (TypeError, ValueError):
        return []


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def parse_event(e: dict) -> list[dict]:
    """One compact row per market of an event."""
    markets = e.get("markets") or []
    neg = bool(e.get("negRisk") or e.get("enableNegRisk"))
    tags = sorted({t.get("slug") for t in (e.get("tags") or []) if t.get("slug")})
    rows = []
    for m in markets:
        tokens = _jlist(m.get("clobTokenIds"))
        rows.append({
            "event_id": str(e.get("id")),
            "event_title": e.get("title"),
            "neg_risk": neg,
            "n_legs": len(markets),
            "tags": tags,
            "market_id": str(m.get("id")),
            "condition_id": m.get("conditionId"),
            "question": m.get("question"),
            "token": tokens[0] if tokens else None,
            "outcomes": _jlist(m.get("outcomes")),
            "outcome_prices": [_f(x) for x in _jlist(m.get("outcomePrices"))],
            "start": m.get("startDate") or e.get("startDate"),
            "end": m.get("endDate") or e.get("endDate"),
            "closed_time": m.get("closedTime") or e.get("closedTime"),
            "game_start": m.get("gameStartTime"),
            "closed": bool(m.get("closed")),
            "uma_status": m.get("umaResolutionStatus"),
            "uma_statuses": m.get("umaResolutionStatuses"),
            "fees": bool(m.get("feesEnabled")),
            "best_bid": _f(m.get("bestBid")),
            "best_ask": _f(m.get("bestAsk")),
            "last_trade": _f(m.get("lastTradePrice")),
            "volume": _f(m.get("volumeNum")),     # descriptive only: lifetime volume is look-ahead
        })
    return rows


def resolve(m: dict, rule: dict | None = None) -> tuple[str, dict]:
    """Outcome of token 0 from the final outcomePrices: 'yes', 'no', 'split' or
    'unresolved', plus flags."""
    from ..studies.spec import SPEC
    rule = rule or SPEC["resolution"]
    flags = {
        "disputed": "disputed" in str(m.get("uma_statuses") or "").lower()
                    or "disputed" in str(m.get("uma_status") or "").lower(),
        "extended": False,
    }
    end, closed = parse_time(m.get("end")), parse_time(m.get("closed_time"))
    if end and closed:
        flags["extended"] = closed > end + timedelta(days=SPEC["extended_if_closed_after_end_days"])
    prices = m.get("outcome_prices") or []
    if not m.get("closed") or len(prices) != 2 or prices[0] is None:
        return "unresolved", flags
    p, q = prices
    if q is None:
        return "unresolved", flags
    # both sides must agree: ["0", "0"] is an unsettled market, not a NO
    if p >= rule["yes_at_least"] and q <= rule["no_at_most"]:
        return "yes", flags
    if p <= rule["no_at_most"] and q >= rule["yes_at_least"]:
        return "no", flags
    lo, hi = rule["split_band"]
    if lo <= p <= hi and lo <= q <= hi:
        return "split", flags
    return "unresolved", flags


def price_at(points: list, t: datetime, stale_h: float = 72) -> float | None:
    """Last price at or before t, if it is no older than stale_h hours."""
    ts = t.timestamp()
    best = None
    for pt in points:                       # points ascending by time
        if pt[0] <= ts:
            best = pt
        else:
            break
    if best is None or ts - best[0] > stale_h * 3600:
        return None
    return float(best[1])


def life_days(m: dict) -> float | None:
    s, e = parse_time(m.get("start")), parse_time(m.get("end"))
    return (e - s).total_seconds() / 86400 if s and e else None


def in_sample(event_id: str, pct: int) -> bool:
    if pct >= 100:
        return True
    return int(hashlib.sha1(str(event_id).encode()).hexdigest(), 16) % 100 < pct


def candidate(m: dict, spec: dict) -> tuple[bool, str]:
    """Is this market worth fetching history for? (metadata only, no outcomes)"""
    if not m.get("token"):
        return False, "no token"
    if m["fees"] and spec["exclude_fees_enabled"]:
        return False, "fees enabled"
    if len(m.get("outcomes") or []) != 2:
        return False, "not binary"
    life = life_days(m)
    if life is None:
        return False, "no dates"
    if life < spec["min_life_days"]:
        return False, "shorter than min life"
    if m["neg_risk"] and m["n_legs"] > spec["max_negrisk_legs"]:
        return False, "too many negRisk legs"
    end = parse_time(m["end"])
    if end < parse_time(spec["end_date_min"] + "T00:00:00Z"):
        return False, "ended before window"
    return True, ""


# ---------- storage ----------

def _write_gz(path: Path, rows, mode="at"):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, mode, encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")


def read_gz(path: Path):
    if not path.exists():
        return
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def load_markets(path: Path | None = None) -> list[dict]:
    return list(read_gz(path or config.POLY_DIR / "markets_closed.jsonl.gz"))


def load_histories(directory: Path | None = None) -> dict[str, list]:
    d = directory or config.POLY_DIR / "history"
    out = {}
    for p in sorted(d.glob("batch-*.jsonl.gz")) if d.exists() else []:
        for r in read_gz(p):
            out[r["token"]] = r["points"]
    return out


# ---------- fetchers (network) ----------

def iter_events(params: dict, deadline: float):
    cursor = None
    while time.monotonic() < deadline:
        _pace()
        q = dict(params, limit=100)
        if cursor:
            q["after_cursor"] = cursor
        data = get(f"{config.GAMMA_URL}/events/keyset", params=q).json()
        if not isinstance(data, dict) or "events" not in data:
            raise FetchError(f"unexpected gamma response: {str(data)[:200]}")
        yield from data["events"]
        cursor = data.get("next_cursor")
        if not cursor or not data["events"]:
            return


def fetch_closed_events(spec: dict, deadline: float) -> list[dict]:
    """Every closed event under the spec's tags since end_date_min, deduplicated."""
    rows, seen = [], set()
    end_max = (datetime.now(timezone.utc) - timedelta(days=1)).strftime("%Y-%m-%dT00:00:00Z")
    for tag in spec["tags"]:
        n = 0
        for e in iter_events({"closed": "true", "tag_slug": tag, "order": "endDate", "ascending": "false",
                              "end_date_min": spec["end_date_min"] + "T00:00:00Z",
                              "end_date_max": end_max}, deadline):
            if str(e.get("id")) in seen:
                continue
            seen.add(str(e.get("id")))
            rows.extend(parse_event(e))
            n += 1
        print(f"  tag {tag}: {n} new events", flush=True)
    path = config.POLY_DIR / "markets_closed.jsonl.gz"
    _write_gz(path, rows, mode="wt")             # full rewrite: the event list is re-derivable
    return rows


def parse_history_v2(rows: list[dict]) -> list:
    """data-api v2 rows -> [[ts, price], ...] ascending, without the final
    non-snapshot point."""
    return sorted([int(x["timestamp"]), round(float(x["price"]), 4)] for x in rows
                  if x.get("resolution_seconds") and x.get("price") is not None)


def fetch_history(token: str) -> list:
    rows, cursor = [], None
    for _ in range(50):
        _pace()
        params = {"token_id": token, "interval": "max"}
        if cursor:
            params["cursor"] = cursor
        data = get(f"{config.DATA_API_URL}/v2/prices-history", params=params).json()
        if not isinstance(data, dict) or "data" not in data:
            raise FetchError(f"no data field: {str(data)[:120]}")
        rows += data["data"]
        page = data.get("pagination") or {}
        cursor = page.get("next_cursor")
        if not page.get("has_more") or not cursor:
            break
    return parse_history_v2(rows)


def fetch_histories(markets: list[dict], spec: dict, pct: int, deadline: float) -> dict:
    """History for every candidate market not fetched before, newest first.
    Saves every 200 tokens, so a run stopped by the deadline keeps its work."""
    hdir = config.POLY_DIR / "history"
    hdir.mkdir(parents=True, exist_ok=True)
    index_path = hdir / "index.txt"
    done = set(index_path.read_text().split()) if index_path.exists() else set()
    todo, reasons = [], {}
    for m in markets:
        ok, why = candidate(m, spec)
        if ok and not in_sample(m["event_id"], pct):
            ok, why = False, "outside sample"
        if not ok:
            reasons[why] = reasons.get(why, 0) + 1
            continue
        if m["token"] not in done:
            todo.append(m)
    todo.sort(key=lambda m: m["end"] or "", reverse=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    batch_path = hdir / f"batch-{stamp}.jsonl.gz"
    buf, fetched, failed, empty = [], 0, 0, 0
    for m in todo:
        if time.monotonic() >= deadline:
            break
        try:
            pts = fetch_history(m["token"])
        except FetchError:
            failed += 1
            continue
        empty += not pts
        buf.append({"token": m["token"], "points": pts})
        done.add(m["token"])
        fetched += 1
        if len(buf) >= 200:
            _write_gz(batch_path, buf)
            index_path.write_text("\n".join(sorted(done)) + "\n")
            buf = []
    if buf:
        _write_gz(batch_path, buf)
        index_path.write_text("\n".join(sorted(done)) + "\n")
    return {"candidates_left": len(todo) - fetched, "fetched": fetched, "failed": failed,
            "empty": empty, "skipped": reasons}


def fetch_open_census(spec: dict, deadline: float) -> int:
    """Today's bid/ask/last of open markets under the spec's tags: the only
    record of what trading at these prices would actually have cost."""
    rows, seen = [], set()
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for tag in spec["tags"]:
        for e in iter_events({"closed": "false", "active": "true", "tag_slug": tag}, deadline):
            if str(e.get("id")) in seen:
                continue
            seen.add(str(e.get("id")))
            for m in parse_event(e):
                rows.append({k: m[k] for k in ("event_id", "market_id", "neg_risk", "n_legs", "question",
                                               "end", "best_bid", "best_ask", "last_trade", "fees")}
                            | {"fetched": now})
    _write_gz(config.POLY_DIR / "open" / f"{now[:10]}.jsonl.gz", rows, mode="wt")
    return len(rows)


def coverage(markets: list[dict], histories: dict) -> dict:
    """Smoke test: how much history exists, by year the market ended."""
    by = {}
    for m in markets:
        if not m.get("token") or m["token"] not in histories:
            continue
        y = (m.get("end") or "????")[:4]
        pts = histories[m["token"]]
        b = by.setdefault(y, {"markets": 0, "with_points": 0, "points": 0})
        b["markets"] += 1
        b["with_points"] += bool(pts)
        b["points"] += len(pts)
    for b in by.values():
        b["share_with_points"] = round(b["with_points"] / b["markets"], 3) if b["markets"] else None
        b["mean_points"] = round(b["points"] / max(b["with_points"], 1), 1)
    return dict(sorted(by.items()))
