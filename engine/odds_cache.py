"""Remember every price we are ever given, and stop asking for it again.

THE UNIT OF SPENDING IS A CALL, NOT A FIGHT. The Odds API returns every
upcoming MMA event in one response, so there is no way to ask for three fights
and be charged for three - and no saving to be had from asking for fewer. The
only lever is whether to call at all.

So the rule is: if every fight on the card already has a price on file, make no
request. One call covers a whole card, a card is roughly weekly, and the free
tier is 500 credits a month at one credit a call. Used this way the quota is
not a constraint; used carelessly - a call per run, several runs a day - it is
gone in a fortnight.

ODDS MOVE, AND NOT RE-ASKING MEANS ACCEPTING A STALE PRICE. That is the trade
being made deliberately rather than by accident: a line taken ten days out is
not the line at the bell, and an edge computed against it is an edge against a
price nobody can still get. Every entry therefore carries when it was first
seen and when it was last confirmed, callers can read the age, and `refresh`
overrides the rule outright for the day of the card.

A SETTLED FIGHT'S PRICE IS FINAL AND BECOMES HISTORY. Once a bout has happened
its closing line can never change, so it is flushed to data/odds.csv, where the
backtest reads it. That is the part worth having beyond saving credits: the
odds file has no prices at all for 2025, and every card watched from here fills
that gap permanently instead of being thrown away with the runner.
"""

import json
from datetime import datetime, timedelta, timezone
from difflib import SequenceMatcher
from pathlib import Path

from roi import norm_name

ENGINE = Path(__file__).resolve().parent
CACHE = ENGINE / "data" / "odds_cache.json"
ODDS_CSV = ENGINE / "data" / "odds.csv"

SCHEMA = 1

# A price this old is reported as stale. Not enforced - the caller decides -
# but a line a fortnight out has usually moved by fight night.
STALE_AFTER_DAYS = 3


def fight_key(fighter_a, fighter_b, date):
    """Stable across corner order, so one bout is never stored twice.

    The API calls them home and away, which for MMA is arbitrary and does not
    match the dataset's red and blue. Sorting the normalised names removes the
    question entirely.
    """
    a, b = sorted((norm_name(fighter_a), norm_name(fighter_b)))
    return f"{str(date)[:10]}|{a}|{b}"


HISTORY = ENGINE / "data" / "odds_history"    # F1-04: every paid answer, one file a day


def keep_history(payload, seen=None, root=None, log=print):
    """F1-04: append one paid answer, one row per book and fighter
    (shared/odds_history.py), with the time it was seen. The cache keeps a
    fight's first and latest price; this keeps every price between. Never
    stops the run: returns the rows kept, 0 on any error (said in the log)."""
    import sys
    sys.path.insert(0, str(ENGINE.parent / "shared"))
    try:
        import odds_history as oh
        stamp = oh._stamp(seen)
        return oh.append(root or HISTORY, stamp[:4], "lines", oh.LINE_FIELDS, oh.line_rows(payload, stamp), stamp)
    except Exception as err:      # the history is kept beside the run, never in its way
        log(f"       [Odds] history not kept: {str(err)[:160]}")
        return 0


def _sharp(book):
    """D1-04: a book recorded beside the US books, never read by the headline."""
    import odds_provider
    return isinstance(book, dict) and odds_provider.is_sharp(book)


def _no_vig_home(book, home, away):
    """One book's no-margin chance of the home side, or None."""
    import market_blend
    price = {}
    for market in book.get("markets") or []:
        if market.get("key") != "h2h":
            continue
        for o in market.get("outcomes") or []:
            price[o.get("name")] = o.get("price")
    try:
        return market_blend.devig(float(price[home]), float(price[away]))
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return None


SPREAD_FIELDS = ("seen_at", "event_id", "commence_time", "home", "away", "us_books", "us_mean_home",
                 "us_sd_home", "all_books", "all_sd_home", "pinnacle_home", "betfair_home")


def spread_rows(payload, seen_at):
    """D1-04 / D1-07: per bout and fetch, how far the books disagree - the
    standard deviation of their no-margin chances of the home side, over the
    US books and over every book - and the sharp books' own chances. Read
    from the answer; nothing the headline reads."""
    import statistics
    out = []
    for ev in payload or []:
        if not isinstance(ev, dict) or not ev.get("home_team") or not ev.get("away_team"):
            continue
        home, away = ev["home_team"], ev["away_team"]
        us, every, sharp = [], [], {}
        for book in ev.get("bookmakers") or []:
            q = _no_vig_home(book, home, away)
            if q is None:
                continue
            every.append(q)
            if _sharp(book):
                sharp[str(book.get("key")).lower()] = q
            else:
                us.append(q)
        if not every:
            continue
        sd = lambda xs: statistics.pstdev(xs) if len(xs) > 1 else None   # noqa: E731
        out.append({"seen_at": seen_at, "event_id": ev.get("id"), "commence_time": ev.get("commence_time"),
                    "home": home, "away": away, "us_books": len(us),
                    "us_mean_home": statistics.fmean(us) if us else None, "us_sd_home": sd(us),
                    "all_books": len(every), "all_sd_home": sd(every),
                    "pinnacle_home": sharp.get("pinnacle"), "betfair_home": sharp.get("betfair_ex_eu")})
    return out


def keep_spread(payload, seen=None, root=None, log=print):
    """Append spread_rows to the ledger's day file of kind "spread". Never
    stops the run: returns the rows kept, 0 on any error (said in the log)."""
    import sys
    sys.path.insert(0, str(ENGINE.parent / "shared"))
    try:
        import odds_history as oh
        stamp = oh._stamp(seen)
        return oh.append(root or HISTORY, stamp[:4], "spread", SPREAD_FIELDS, spread_rows(payload, stamp), stamp)
    except Exception as err:      # the ledger is kept beside the run, never in its way
        log(f"       [Odds] spread not kept: {str(err)[:160]}")
        return 0


# D1-01: one row per card week and snapshot - the early-week price (Monday's
# run, engine/early_odds.py) and the fight-day price (the dispatcher's
# predict run) - fetched, or why not. The forward line-move test
# (experiments/line_move_test.py) counts its fights from the ledger; this
# says why a week has no pair.
SNAPSHOTS = ENGINE / "data" / "odds_snapshots.csv"
SNAPSHOT_FIELDS = ("run_at", "kind", "card_date", "event", "fetched", "status", "credits_used",
                   "credits_left", "card_bouts", "card_bouts_priced", "reason")


FIGHT_DAY_HOURS = 24


def fight_day(event_date, first_start=None, now=None):
    """Whether `now` is fight day for the card: within FIGHT_DAY_HOURS before
    its first bout (the feed's commence time), or - with none known - the
    card's own date or the day before it (UTC)."""
    now = now or datetime.now(timezone.utc)
    if isinstance(now, str):
        now = _utc(now)
    if first_start:
        try:
            gap = (_utc(first_start) - now).total_seconds() / 3600.0
            return 0 <= gap <= FIGHT_DAY_HOURS
        except (TypeError, ValueError):
            pass
    try:
        day = datetime.strptime(str(event_date)[:10], "%Y-%m-%d").date()
    except ValueError:
        return False
    return now.date() in (day, day - timedelta(days=1))


def log_snapshot(kind, card_date, event, fetched, reason, *, status=None, used=None, left=None,
                 bouts=None, priced=None, now=None, path=None, log=print):
    """Append one snapshot row; never raises."""
    import csv
    path = Path(path or SNAPSHOTS)
    try:
        new = not path.exists()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=SNAPSHOT_FIELDS, lineterminator="\n")
            if new:
                w.writeheader()
            w.writerow({"run_at": now or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "kind": kind, "card_date": card_date, "event": event, "fetched": int(bool(fetched)),
                        "status": status, "credits_used": used, "credits_left": left,
                        "card_bouts": bouts, "card_bouts_priced": priced, "reason": reason})
        return True
    except Exception as err:      # noqa: BLE001
        log(f"       [Odds] snapshot not logged: {str(err)[:160]}")
        return False


def empty():
    return {"schema": SCHEMA, "fights": {}, "fetches": []}


def load(path=CACHE):
    if not Path(path).exists():
        return empty()
    data = json.loads(Path(path).read_text())
    if data.get("schema") != SCHEMA:
        # An unreadable cache must not silently behave like an empty one; that
        # would spend a credit and look like normal operation.
        raise ValueError(
            f"{path} has schema {data.get('schema')}, expected {SCHEMA}")
    data.setdefault("fights", {})
    data.setdefault("fetches", [])
    return data


def save(cache, path=CACHE):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cache, indent=1, sort_keys=True,
                               allow_nan=False) + "\n")
    return path


def _best(outcomes):
    """The friendliest price on offer, and who is offering it."""
    best_price, best_book = None, None
    for book, price in outcomes:
        if price is None:
            continue
        if best_price is None or price > best_price:
            best_price, best_book = price, book
    return best_price, best_book


def _book_prices(outcomes):
    """{book: price} for one side, every book that quoted a finite number.

    WHY: the best price of each side, often from two different books, is a
    price no single book offers, and it flatters an underdog most (dog prices
    spread wider across books than favourites'). A parlay is bought at one
    book, so the card also exports the typical book's pair (predict_card's
    median_price), which needs every book's price, not only the best one. A
    dict because the cache file is indented JSON: one line a book. A book
    with no name cannot be told apart from another, so it is left out (and
    the side then falls back to its best price alone when served); a book
    named twice keeps its higher price, the one _best would pick.
    """
    prices = {}
    for book, price in outcomes:
        if not book or isinstance(price, bool) or not isinstance(price, (int, float)):
            continue
        if price != price or price in (float("inf"), float("-inf")):
            continue
        book = str(book)
        if book not in prices or price > prices[book]:
            prices[book] = price
    return prices


def parse_events(events):
    """Turn an API response into {key: entry}, keeping the best price a side
    (odds_a/odds_b, book_a/book_b) and every book's price beside it
    (prices_a/prices_b, see _book_prices). The best price is what every
    pick, edge, blend and parlay reads; the per-book prices only feed the
    card's median pair. Both come from the US books only: a book in
    odds_provider.SHARP_BOOKS (Pinnacle, the Betfair exchange; D1-04) is
    recorded in the odds ledger and never read here.

    An event with no usable h2h market is skipped rather than stored empty: a
    fight recorded with no price would satisfy the "already have it" test and
    stop us ever asking again.
    """
    out = {}
    for event in events or []:
        # A null or non-dict entry must skip its own fight, not abort the whole
        # response: one malformed event would otherwise discard a card's worth
        # of prices that had already been paid for.
        if not isinstance(event, dict):
            continue
        home = event.get("home_team")
        away = event.get("away_team")
        when = (event.get("commence_time") or "")[:10]
        if not (home and away and when):
            continue

        offers = {home: [], away: []}
        for book in event.get("bookmakers", []):
            if _sharp(book):
                continue
            title = book.get("title") or book.get("key")
            for market in book.get("markets", []):
                if market.get("key") != "h2h":
                    continue
                for outcome in market.get("outcomes", []):
                    name = outcome.get("name")
                    if name in offers:
                        offers[name].append((title, outcome.get("price")))

        home_price, home_book = _best(offers[home])
        away_price, away_book = _best(offers[away])
        if home_price is None or away_price is None:
            continue

        # Stored in the same sorted order fight_key uses, so a and b always
        # mean the same fighter however the API happened to label the corners.
        # Ordered on the first four fields alone, exactly as before the
        # per-book prices rode along (a dict cannot be compared).
        pairs = sorted(((norm_name(home), home, home_price, home_book,
                         _book_prices(offers[home])),
                        (norm_name(away), away, away_price, away_book,
                         _book_prices(offers[away]))),
                       key=lambda side: side[:4])
        ((_, name_a, odds_a, book_a, prices_a),
         (_, name_b, odds_b, book_b, prices_b)) = pairs
        out[fight_key(home, away, when)] = {
            "date": when,
            "commence_time": event.get("commence_time"),
            "fighter_a": name_a,
            "fighter_b": name_b,
            "odds_a": odds_a,
            "odds_b": odds_b,
            "book_a": book_a,
            "book_b": book_b,
            "prices_a": prices_a,
            "prices_b": prices_b,
        }
    return out


def merge(cache, parsed, now=None):
    """Fold a parsed response into the cache. Returns (added, refreshed).

    A fight already on file keeps its ORIGINAL price (odds_a/odds_b,
    first_seen) as history, and every later fetch records the line as of that
    fetch in latest_a/latest_b with latest_seen. Every run is priced at the
    latest line (as_current_odds), so each logged pick is judged against the
    price on offer when it was made; grading keeps the newest pick for a bout,
    and settlement uses the newest line (settled_rows), so the two agree. The
    first-seen price is never overwritten, so how far the line moved is kept.
    Each line keeps the per-book prices of the fetch it came from beside it:
    prices_a/prices_b with the first, latest_prices_a/latest_prices_b with
    the latest (_entry_odds serves whichever matches the served line).
    """
    now = now or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    added, refreshed = 0, 0
    for key, entry in parsed.items():
        # A fight that has started is priced in-play (a knockdown makes it
        # -2500); that is not a pre-fight line, so it is neither served nor
        # exported as the close. Both sides are ISO-8601 UTC ("...Z").
        if _started(entry.get("commence_time"), now):
            continue
        # The same bout re-dated across UTC midnight must refresh its entry,
        # not start a second one that a later load would serve stale.
        existing = (cache["fights"].get(key)
                    or find(cache, entry["fighter_a"], entry["fighter_b"],
                            entry["date"]))
        if existing is None:
            cache["fights"][key] = {**entry, "first_seen": now,
                                    "last_seen": now}
            added += 1
        else:
            existing["last_seen"] = now
            # Always, not only when it differs from the first price: a line
            # that moved and came back must not leave the moved price as
            # "latest".
            existing["latest_a"] = entry["odds_a"]
            existing["latest_b"] = entry["odds_b"]
            existing["latest_book_a"] = entry.get("book_a")
            existing["latest_book_b"] = entry.get("book_b")
            # Every book's price as of this fetch, beside the latest best -
            # or none at all: a list from an earlier fetch must never sit
            # beside a newer best price and be served as its books.
            for side in ("a", "b"):
                if entry.get(f"prices_{side}"):
                    existing[f"latest_prices_{side}"] = entry[f"prices_{side}"]
                else:
                    existing.pop(f"latest_prices_{side}", None)
            existing["latest_seen"] = now
            if entry.get("commence_time"):
                existing["commence_time"] = entry["commence_time"]
            refreshed += 1
    return added, refreshed


# A generational suffix is not part of how the feed names a fighter: the card
# says "Kai Kamaka III", the feed "Kai Kamaka".
_SUFFIXES = {"jr", "sr", "ii", "iii", "iv"}

# The feed dates a fight by its UTC start, so a US evening card is filed under
# the next day; the card is dated locally.
DATE_WINDOW_DAYS = 1


def _core(name):
    parts = norm_name(name).split()
    while len(parts) > 2 and parts[-1] in _SUFFIXES:
        parts.pop()
    return " ".join(parts)


def find(cache, fighter_a, fighter_b, date):
    """The cached entry for this bout, or None: the same two fighters (corner
    order and generational suffixes ignored), dated within DATE_WINDOW_DAYS of
    `date`. The exact key is tried first."""
    exact = cache["fights"].get(fight_key(fighter_a, fighter_b, date))
    if exact is not None:
        return exact
    pair = sorted((_core(fighter_a), _core(fighter_b)))
    try:
        day = datetime.strptime(str(date)[:10], "%Y-%m-%d")
    except ValueError:
        return None
    for entry in cache["fights"].values():
        if sorted((_core(entry.get("fighter_a", "")),
                   _core(entry.get("fighter_b", "")))) != pair:
            continue
        try:
            when = datetime.strptime(entry["date"], "%Y-%m-%d")
        except (KeyError, ValueError):
            continue
        if abs((when - day).days) <= DATE_WINDOW_DAYS:
            return entry
    return _respelled(cache, fighter_a, fighter_b, day)


def _initial_and_surname(name):
    parts = _core(name).split()
    return (parts[0][:1], parts[-1]) if parts else ("", "")


def _respelled(cache, fighter_a, fighter_b, day):
    """The one bout on file with the same two surnames and first initials.

    The feed respells first names: Alex for Alexander Volkanovski, Ramazonbek
    for Ramazan Temirov, Abdulrakhman for Abdul Rakhman Yakhyaev, Abusupyian
    for Abus Magomedov - four on UFC 333 alone, each unpriced (and a credit
    spent on every run) until someone typed an alias. Both fighters together
    anchor the match: a different fight would need two people with these two
    surnames and initials meeting within a day of the card. When two bouts on
    file qualify, or the two surnames are the same (brothers), it refuses
    rather than guess - a wrong price is worse than none.
    """
    want = sorted((_initial_and_surname(fighter_a), _initial_and_surname(fighter_b)))
    if not want[0][1] or not want[1][1] or want[0][1] == want[1][1]:
        return None
    hits = []
    for entry in cache["fights"].values():
        got = sorted((_initial_and_surname(entry.get("fighter_a", "")),
                      _initial_and_surname(entry.get("fighter_b", ""))))
        if got != want:
            continue
        try:
            when = datetime.strptime(entry["date"], "%Y-%m-%d")
        except (KeyError, ValueError):
            continue
        if abs((when - day).days) <= DATE_WINDOW_DAYS:
            hits.append(entry)
    return hits[0] if len(hits) == 1 else None


def _utc(stamp):
    """An ISO-8601 time as an aware UTC datetime ('Z' or an offset)."""
    when = datetime.fromisoformat(str(stamp).replace("Z", "+00:00"))
    return when if when.tzinfo else when.replace(tzinfo=timezone.utc)


def _started(commence, now):
    """Whether a fight's start time is at or before `now`. An unreadable time
    is treated as not started: one odd field must not crash a paid fetch."""
    if not commence:
        return False
    try:
        return _utc(commence) <= _utc(now)
    except (TypeError, ValueError):
        return False


def missing(fights, cache):
    """The card's fights that have no price on file.

    `fights` is [(fighter_a, fighter_b, date)].
    """
    return [f for f in fights if find(cache, *f) is None]


def age_days(entry, now=None):
    """How long ago the price a run would serve was seen, in days: the latest
    line if one was ever fetched, otherwise the first."""
    now = now or datetime.now(timezone.utc)
    if isinstance(now, str):
        now = datetime.strptime(now, "%Y-%m-%dT%H:%M:%SZ").replace(
            tzinfo=timezone.utc)
    seen = entry.get("latest_seen") or entry.get("first_seen")
    if not seen:
        return None
    first = datetime.strptime(seen, "%Y-%m-%dT%H:%M:%SZ").replace(
        tzinfo=timezone.utc)
    return (now - first).total_seconds() / 86400.0


def decide(fights, cache, refresh=False, now=None):
    """Whether to spend a credit, and why. The whole point of the module."""
    absent = missing(fights, cache)
    if refresh:
        return True, f"refresh requested; {len(fights)} fights on the card"
    if not fights:
        return False, "no fights to price"
    if absent:
        return True, (f"{len(absent)} of {len(fights)} fights have no price "
                      f"on file")
    stale = [f for f in fights
             if (age_days(find(cache, *f), now) or 0) > STALE_AFTER_DAYS]
    if stale:
        return False, (f"every fight is priced, {len(stale)} from more than "
                       f"{STALE_AFTER_DAYS} days ago - use refresh on the day "
                       f"of the card if a current line matters")
    return False, f"every fight on the card is already priced ({len(fights)})"


# F1-10: beside the best-price pair, the median book's pair, when that line
# was seen and how long before the card's first bout - so the 2026 record,
# whose best pair has almost no margin and was taken whenever a run last
# fetched, can be judged honestly. Rows written before these were kept have
# them empty: NEAR_CLOSE_SINCE.
NEAR_CLOSE_FIELDS = ("median_a", "median_b", "books_median", "seen_at", "first_bout", "minutes_before_first")
NEAR_CLOSE_SINCE = "2026-12-22"
NEAR_CLOSE_HOURS = 3


def _median_american(offers):
    """The median book's price of one side's offers, as predict_card's
    median_price takes it (the median of the decimal prices, the mean of the
    two middle ones for an even count, written back as American): (price,
    books), or (None, 0)."""
    decimals = []
    for offer in offers or []:
        try:
            a = float(offer.get("odds"))
        except (TypeError, ValueError, AttributeError):
            continue
        if a != a or a in (float("inf"), float("-inf")) or a == 0:
            continue
        decimals.append(1.0 + (a / 100.0 if a > 0 else 100.0 / -a))
    if not decimals:
        return None, 0
    decimals.sort()
    n, mid = len(decimals), len(decimals) // 2
    dec = decimals[mid] if n % 2 else (decimals[mid - 1] + decimals[mid]) / 2.0
    if dec <= 1.0:
        return None, 0
    return int(round((dec - 1.0) * 100.0) if dec >= 2.0 else round(-100.0 / (dec - 1.0))), n


def _first_bouts(cache):
    """{date: the earliest commence_time the cache holds for that day's
    bouts} - the card's first bout as far as the feed lists it."""
    out = {}
    for entry in cache["fights"].values():
        t = entry.get("commence_time")
        if t and entry.get("date") and (entry["date"] not in out or t < out[entry["date"]]):
            out[entry["date"]] = t
    return out


def _minutes(earlier, later):
    try:
        a = datetime.strptime(earlier, "%Y-%m-%dT%H:%M:%SZ")
        b = datetime.strptime(later, "%Y-%m-%dT%H:%M:%SZ")
    except (TypeError, ValueError):
        return None
    return round((b - a).total_seconds() / 60)


def near_close(csv_path=ODDS_CSV):
    """F1-10's report on the rows that carry it: how many bouts had a line
    seen within NEAR_CLOSE_HOURS of the card's first bout, and the margin of
    the median pair beside the best pair's (1/a + 1/b - 1, decimal)."""
    import pandas as pd
    try:
        t = pd.read_csv(csv_path)
    except (OSError, ValueError):
        return None
    if "minutes_before_first" not in t.columns:
        return {"rows": 0, "reason": f"no row carries it yet (kept from {NEAR_CLOSE_SINCE})"}
    t = t[t["seen_at"].notna()]
    if not len(t):
        return {"rows": 0, "reason": f"no row carries it yet (kept from {NEAR_CLOSE_SINCE})"}

    def margin(a, b):
        da = 1 + (a / 100 if a > 0 else 100 / -a)
        db = 1 + (b / 100 if b > 0 else 100 / -b)
        return 1 / da + 1 / db - 1
    m = t.dropna(subset=["median_a", "median_b"])
    near = t["minutes_before_first"].between(0, NEAR_CLOSE_HOURS * 60)
    return {"rows": int(len(t)), "cards": int(t["date"].nunique()),
            "within_hours": NEAR_CLOSE_HOURS, "near": int(near.sum()), "share_near": float(near.mean()),
            "after_first_bout": int((t["minutes_before_first"] < 0).sum()),
            "margin_median_pair": float(pd.Series([margin(a, b) for a, b in zip(m["median_a"], m["median_b"])]).median())
            if len(m) else None,
            "margin_best_pair": float(pd.Series([margin(a, b) for a, b in zip(t["odds_a"], t["odds_b"])]).median())}


def settled_rows(cache, before=None):
    """Cached fights that have already happened, as odds.csv rows.

    Final by definition, so they belong in the historical file where the
    backtest can reach them rather than only in a cache the backtest ignores.
    """
    before = before or datetime.now(timezone.utc)
    if isinstance(before, str):
        before = datetime.strptime(before[:10], "%Y-%m-%d").replace(
            tzinfo=timezone.utc)
    rows, first = [], _first_bouts(cache)
    for entry in cache["fights"].values():
        try:
            when = datetime.strptime(entry["date"], "%Y-%m-%d").replace(
                tzinfo=timezone.utc)
        except (KeyError, ValueError):
            continue
        # A day's grace: a card commencing today has not finished today.
        if when + timedelta(days=1) > before:
            continue
        # The last line seen before the fight: the nearest the cache has to
        # the close, and the price the graded (newest) pick was made against.
        a, b = _served(entry)
        served = _entry_odds(entry)
        side_a = served.get(entry["fighter_a"].lower()) or {}
        side_b = served.get(entry["fighter_b"].lower()) or {}
        median_a, books_a = _median_american(side_a.get("odds"))
        median_b, books_b = _median_american(side_b.get("odds"))
        both = median_a is not None and median_b is not None
        seen = side_a.get("cached_at") or side_b.get("cached_at")
        rows.append({"date": entry["date"],
                     "fighter_a": entry["fighter_a"],
                     "fighter_b": entry["fighter_b"],
                     "odds_a": a,
                     "odds_b": b,
                     # F1-10: the typical book's pair (both sides or
                     # neither) and when the served line was seen.
                     "median_a": median_a if both else None,
                     "median_b": median_b if both else None,
                     "books_median": min(books_a, books_b) if both else None,
                     "seen_at": seen,
                     "first_bout": first.get(entry["date"]),
                     "minutes_before_first": _minutes(seen, first.get(entry["date"]))})
    return sorted(rows, key=lambda r: (r["date"], r["fighter_a"]))


def record_fetch(cache, status, events, remaining, now=None, used=None):
    """Keep a log of every call, so the spend is visible rather than inferred:
    the credits left after it and, when the API says, what the call itself
    cost (`credits_used`, its x-requests-last header; F1-03)."""
    now = now or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    entry = {"at": now, "status": status, "events": events, "credits_remaining": remaining}
    if used is not None:
        entry["credits_used"] = used
    cache["fetches"].append(entry)
    cache["fetches"] = cache["fetches"][-200:]
    return cache


def _served(entry):
    """(price_a, price_b) a run is priced at: the latest line when one was
    fetched with both sides, otherwise the first one seen."""
    if entry.get("latest_a") is not None and entry.get("latest_b") is not None:
        return entry["latest_a"], entry["latest_b"]
    return entry["odds_a"], entry["odds_b"]


def as_current_odds(cache, existing=None):
    """The cache in the shape predict_card's matcher expects.

    Keyed by lowercased fighter name, both sides, so a fight priced on an
    earlier run is still priced on this one without another call. A live
    response already merged into the cache is served from here too, so there
    is one path rather than two that can disagree. Keyed by name alone, a
    fighter with two fights on file is priced from whichever loads last; a
    card is served through for_card, which settles that.
    """
    out = dict(existing or {})
    for entry in cache["fights"].values():
        out.update(_entry_odds(entry))
    return out


def for_card(cache, fights, existing=None):
    """as_current_odds, with each of the card's own bouts priced from that bout.

    `fights` is [(fighter_a, fighter_b, date)] under the feed's spelling. A
    speculative line on a bout years away (the feed lists them) would otherwise
    price a card fighter against the wrong opponent, and the card shows it as
    an ordinary price. A card fighter whose own bout is not on file gets no
    price at all rather than another fight's.
    """
    out = as_current_odds(cache, existing)
    own, missing = set(), []
    for fighter_a, fighter_b, date in fights:
        entry = find(cache, fighter_a, fighter_b, date)
        if entry is None:
            missing += [fighter_a, fighter_b]
            continue
        odds = _entry_odds(entry)
        out.update(odds)
        own.update(odds)
        # Served under the card's own spelling too, so the matcher finds this
        # bout's price by exact name rather than reaching it by a near one.
        for card_name in (fighter_a, fighter_b):
            side = [k for k in odds if _initial_and_surname(k) == _initial_and_surname(card_name)]
            if len(side) == 1:
                out[card_name.lower()] = odds[side[0]]
                own.add(card_name.lower())
    # A bout not on file leaves neither fighter reachable: every spelling the
    # matcher could take for theirs - the same name (suffix or not), the same
    # surname, or a near spelling of the whole name (its 0.90 bar) - unless
    # it is a price this card's own bouts served. A respelled SURNAME (Asu
    # Almabayev, the feed's Almabaev) left one side priced by a near name and
    # the other unpriced: a pick with a price and no market chance.
    for name in missing:
        core = _core(name)
        surname = core.split()[-1] if core else ""
        for key in [k for k in out if k not in own and _reachable(core, surname, k)]:
            del out[key]
    return out


def _reachable(core, surname, key):
    """Could predict_card's matcher reach `key` for the card name `core`?"""
    other = _core(key)
    if not core or not other:
        return False
    if other == core or (surname and other.split()[-1] == surname):
        return True
    return SequenceMatcher(None, core, other).ratio() > 0.90


def _offers(price, book, prices):
    """The matcher record's 'odds' list for one side: [{book, odds}].

    The served best price comes FIRST, under the book it has always been
    shown under, so predict_card's book_with_best (the first offer at the
    best price) names the same book as before. Every other book that quoted
    this side in the same fetch follows, which is what the card's median
    pair (predict_card.median_price) is taken over.

    The per-book prices are used only when they belong to this best price:
    the best book is among them at exactly this price and no book beats it.
    Anything else - an entry cached before per-book prices were kept, a
    nameless best book, a hand-edited file - is served as the best price
    alone, as it always was, so its median is the best price over 1 book
    and reads as such (books_median 1) rather than as a typical book.
    """
    first = {"book": book or "cached", "odds": price}
    if not isinstance(prices, dict) or not book or book not in prices:
        return [first]
    try:
        consistent = (prices[book] == price
                      and all(p <= price for p in prices.values()))
    except TypeError:
        consistent = False
    if not consistent:
        return [first]
    return [first] + [{"book": b, "odds": p}
                      for b, p in sorted(prices.items()) if b != book]


def _entry_odds(entry):
    """{lowercased name: matcher record} for both sides of one cached fight.

    Each side's 'odds' list carries every book's price from the fetch the
    served line came from (_offers), the best one first; best_odds is that
    best price, as before.
    """
    out = {}
    price_a, price_b = _served(entry)
    latest = (entry.get("latest_a") is not None
              and entry.get("latest_b") is not None)
    book_a = entry.get("latest_book_a") if latest else None
    book_b = entry.get("latest_book_b") if latest else None
    # The books of the line being served: the latest fetch's when the latest
    # line is served (never the first fetch's, which priced another line).
    prices_a = entry.get("latest_prices_a" if latest else "prices_a")
    prices_b = entry.get("latest_prices_b" if latest else "prices_b")
    seen = ((entry.get("latest_seen") or entry.get("last_seen"))
            if latest else entry.get("first_seen"))
    for name, price, book, prices, opponent in (
            (entry["fighter_a"], price_a, book_a or entry.get("book_a"),
             prices_a, entry["fighter_b"]),
            (entry["fighter_b"], price_b, book_b or entry.get("book_b"),
             prices_b, entry["fighter_a"])):
        if price is None:
            continue
        out[name.lower()] = {
            "name": name,
            "opponent": opponent,
            "odds": _offers(price, book, prices),
            "best_odds": price,
            "event": "",
            "time": entry["date"],
            "cached_at": seen,
        }
    return out


def flush_settled(cache, csv_path=ODDS_CSV, before=None):
    """Append newly settled fights to odds.csv. Returns how many were added.

    Appending rather than rewriting, and skipping anything already present, so
    running twice cannot duplicate a row and inflate the backtest's sample.
    """
    import pandas as pd

    rows = settled_rows(cache, before)
    if not rows:
        return 0

    csv_path = Path(csv_path)
    if csv_path.exists():
        existing = pd.read_csv(csv_path)
        seen = {fight_key(r.fighter_a, r.fighter_b, r.date)
                for r in existing.itertuples(index=False)}
    else:
        existing = pd.DataFrame(
            columns=["date", "fighter_a", "fighter_b", "odds_a", "odds_b"])
        seen = set()
    for c in NEAR_CLOSE_FIELDS:
        if c not in existing.columns:
            existing[c] = pd.Series([None] * len(existing), dtype=object)

    # F1-10: a row already written whose bout the cache still holds at the
    # SAME best pair gets the near-close fields beside it; its pair is never
    # touched, and a row the cache priced differently is left as it is.
    by_key = {fight_key(r["fighter_a"], r["fighter_b"], r["date"]): r for r in rows}
    filled = 0
    for i, r in enumerate(existing.itertuples(index=False)):
        k = fight_key(r.fighter_a, r.fighter_b, r.date)
        new = by_key.get(k)
        if (new is None or pd.notna(existing.at[i, "seen_at"]) or new["seen_at"] is None
                or new["odds_a"] != r.odds_a or new["odds_b"] != r.odds_b):
            continue
        for c in NEAR_CLOSE_FIELDS:
            existing.at[i, c] = new[c]
        filled += 1

    fresh = [r for r in rows
             if fight_key(r["fighter_a"], r["fighter_b"], r["date"]) not in seen]
    if not fresh and not filled:
        return 0

    combined = pd.concat([existing, pd.DataFrame(fresh)], ignore_index=True) if fresh else existing
    combined.to_csv(csv_path, index=False)
    return len(fresh)
