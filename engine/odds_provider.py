"""Which odds service to call, and how, as data rather than as code.

The engine was written against the-odds-api.com with its endpoint, its
parameter names and its response shape spread through fetch_mma_odds. When the
key turned out not to belong to that provider, switching meant editing the
fetch, the parser and the tests - so the natural move was to guess which
provider and rewrite for it, which is exactly the move that produced a matcher
pricing the wrong fighter.

A provider is a handful of facts: where to call, how the key travels, what the
sport is called, and where the fighters and prices sit in the reply. Holding
them as data means adding one is a dict, not a rewrite, and ODDS_PROVIDER picks
between them at run time.

WHAT IS DELIBERATELY NOT HERE. No provider is guessed at. Each entry below was
either read off a real response (the-odds-api.com, from the working
integration) or is marked unverified, and an unverified provider says so out
loud when it is used, because a field path taken from documentation nobody
could reach is a hypothesis, not a fact.
"""

import os

# Each provider names, in order:
#   base        the URL to call for upcoming events with prices
#   auth        ("query", <param>) | ("header", <name>) | ("bearer", <header>)
#   sport       what this service calls MMA, and the parameter that carries it
#   extras      any other query parameters the endpoint needs
#   paths       where to find the pieces in one event of the response
#   verified    True only when the shape was read off a real reply
PROVIDERS = {
    "the-odds-api": {
        "base": "https://api.the-odds-api.com/v4/sports/"
                "mma_mixed_martial_arts/odds",
        "auth": ("query", "apiKey"),
        "sport": None,
        "extras": {"regions": "us", "markets": "h2h",
                   "oddsFormat": "american"},
        "paths": {
            "home": "home_team", "away": "away_team",
            "start": "commence_time", "books": "bookmakers",
            "book_name": "title", "markets": "markets",
            "market_key": "key", "market_h2h": "h2h",
            "outcomes": "outcomes", "outcome_name": "name",
            "outcome_price": "price",
        },
        "quota_header": "x-requests-remaining",
        "verified": True,
    },
    "odds-api-io": {
        "base": "https://api.odds-api.io/v3/odds",
        "auth": ("query", "apiKey"),
        "sport": ("sport", "mma"),
        "extras": {},
        # UNVERIFIED. /v3/sports is public and answered 200, but every
        # authenticated endpoint refused the key, so no real reply was ever
        # seen and these paths are a guess until one is.
        "paths": {},
        "quota_header": None,
        "verified": False,
    },
}

DEFAULT = "the-odds-api"


def name():
    """The selected provider's name."""
    return os.environ.get("ODDS_PROVIDER", DEFAULT).strip() or DEFAULT


def selected():
    """The selected provider's settings, or a clear error naming the choices."""
    chosen = name()
    if chosen not in PROVIDERS:
        raise KeyError(
            f"ODDS_PROVIDER={chosen!r} is not one of: "
            + ", ".join(sorted(PROVIDERS)))
    return PROVIDERS[chosen]


def request_for(key, provider=None):
    """(url, params, headers) for one upcoming-odds call."""
    provider = provider or selected()
    params = dict(provider["extras"])
    headers = {}

    style, field = provider["auth"]
    if style == "query":
        params[field] = key
    elif style == "bearer":
        headers[field] = f"Bearer {key}"
    else:
        headers[field] = key

    if provider["sport"]:
        sport_param, sport_value = provider["sport"]
        params[sport_param] = sport_value

    return provider["base"], params, headers


def warn_if_unverified(provider=None, echo=print):
    """Say so when a provider's response shape has never been seen.

    An unverified provider will parse to nothing and show a card with no
    prices, which looks exactly like a quiet day at the bookmakers. Saying it
    out loud is the difference between a known gap and a mystery.
    """
    provider = provider or selected()
    if provider.get("verified"):
        return False
    echo(f"  [Odds] Provider {name()!r} has an UNVERIFIED response shape. "
         "No real reply from it has ever been read, so the field paths are a "
         "guess and prices may silently come back empty.")
    return True


# ---------------------------------------------------------------------------
# D1-04: Pinnacle and the Betfair exchange, RECORDED beside the US books.
#
# The headline (every pick, edge, blend and parlay) reads the US books only,
# exactly as it does with `regions: us`. Two sharper books are asked for by
# name beside them and go to the odds ledger (odds_history) only, so a later
# registered test can ask whether they beat the US median as the market
# input. Nothing shown changes: odds_cache.parse_events and predict_card's
# fetch leave SHARP_BOOKS out of the best price and the median.
#
# ON since the owner said yes (2026-12-24; a repository variable
# UFC_SHARP_BOOKS=off turns it off): the billing rule it relies on - a named list of up to
# ten books costs what one region does - is read from a mirror of the docs,
# not confirmed. The first call with it on checks the call's own cost
# (x-requests-last) and Pinnacle's coverage of the card, and if it billed
# more than one credit or Pinnacle priced under half the bouts, every later
# call goes back to `regions: us` (SHARP_CHECK records why).
# ---------------------------------------------------------------------------

from datetime import datetime, timedelta, timezone   # noqa: E402
import json                                          # noqa: E402
from pathlib import Path                             # noqa: E402

# The seven US books the odds cache has seen under `regions: us` (their
# the-odds-api keys). A new US book is caught by the quarterly re-check below.
US_BOOKS = ("betonlineag", "betmgm", "betrivers", "betus", "bovada", "draftkings", "fanduel")
SHARP_BOOKS = ("pinnacle", "betfair_ex_eu")
MAX_NAMED_BOOKS = 10            # a named list beyond this is billed as two regions
US_RECHECK_DAYS = 91            # check_odds: the US list, re-read once a quarter
SHARP_MIN_COVERAGE = 0.5        # Pinnacle must price at least half the bouts
SHARP_MAX_COST = 1              # credits a sharp call may cost (x-requests-last)
SHARP_CHECK = Path(__file__).resolve().parent / "data" / "sharp_books_check.json"


def is_sharp(book):
    """Whether a bookmaker entry (or its key) is one of SHARP_BOOKS - the
    books recorded but never read by the headline."""
    key = book.get("key") if isinstance(book, dict) else book
    return str(key or "").strip().lower() in SHARP_BOOKS


def sharp_switched_on(env=None):
    env = os.environ if env is None else env
    return str(env.get("UFC_SHARP_BOOKS", "")).strip().lower() in ("1", "on", "true", "yes")


def _now(now=None):
    if now is None:
        return datetime.now(timezone.utc)
    if isinstance(now, str):
        return datetime.strptime(now[:19], "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc)
    return now if now.tzinfo else now.replace(tzinfo=timezone.utc)


def _stamp(t):
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def load_sharp_check(path=None):
    try:
        return json.loads(Path(path or SHARP_CHECK).read_text())
    except (OSError, ValueError):
        return {}


def save_sharp_check(doc, path=None):
    path = Path(path or SHARP_CHECK)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")


def us_books_on_file(check):
    """The US books to name: US_BOOKS and any other book the last
    `regions: us` answer listed (its keys) - a book missing from one answer
    stays named, so the headline never loses a book it would have read."""
    seen = (check.get("us_books") or {}).get("books") or ()
    return tuple(sorted(set(US_BOOKS) | {str(b).lower() for b in seen}))


def ufc_plan(env=None, check=None, now=None, path=None):
    """How the next UFC moneyline call asks: {"kind": "us" | "sharp",
    "params": {...}, "why": ...}. "us" is today's `regions: us` call; "sharp"
    names the US books and SHARP_BOOKS (bookmakers=, which replaces regions).
    Sharp only while switched on, not reverted by the first-call check, the
    US list re-read within US_RECHECK_DAYS (else this call re-reads it) and
    the list within MAX_NAMED_BOOKS."""
    base = {"markets": "h2h", "oddsFormat": "american"}
    us = {"kind": "us", "params": {"regions": "us", **base}}
    if not sharp_switched_on(env):
        return {**us, "why": "sharp books switched off (UFC_SHARP_BOOKS)"}
    check = load_sharp_check(path) if check is None else check
    first = check.get("first_call") or {}
    if first.get("verdict") == "revert":
        return {**us, "why": f"reverted after the first sharp call: {first.get('reason')}"}
    seen = check.get("us_books") or {}
    try:
        age = (_now(now) - _now(seen["checked_at"])).days
    except (KeyError, TypeError, ValueError):
        age = None
    if age is None or age > US_RECHECK_DAYS:
        return {**us, "why": "re-reading the US book list (quarterly)", "recheck": True}
    books = us_books_on_file(check)
    if len(books) + len(SHARP_BOOKS) > MAX_NAMED_BOOKS:
        return {**us, "why": f"{len(books)} US books on file: with the sharp books past {MAX_NAMED_BOOKS}"}
    return {"kind": "sharp", "params": {"bookmakers": ",".join(books + SHARP_BOOKS), **base},
            "why": f"{len(books)} US books plus {', '.join(SHARP_BOOKS)} (recorded only)"}


def _coverage(payload, bouts):
    """Share of `bouts` ([(a, b)] feed names; the card order, main event
    first) that each sharp book priced, overall and split top five / rest."""
    import odds_cache
    priced = {k: set() for k in SHARP_BOOKS}
    for ev in payload or []:
        if not isinstance(ev, dict):
            continue
        pair = tuple(sorted((odds_cache._core(ev.get("home_team") or ""),
                             odds_cache._core(ev.get("away_team") or ""))))
        for book in ev.get("bookmakers") or []:
            if is_sharp(book) and any(m.get("key") == "h2h" for m in book.get("markets") or []):
                priced[str(book.get("key")).lower()].add(pair)
    out = {}
    for key, have in priced.items():
        flags = [tuple(sorted((odds_cache._core(a), odds_cache._core(b)))) in have for a, b in bouts]
        part = lambda xs: (sum(xs) / len(xs)) if xs else None   # noqa: E731
        out[key] = {"bouts": len(flags), "priced": int(sum(flags)), "share": part(flags),
                    "share_top_five": part(flags[:5]), "share_rest": part(flags[5:])}
    return out


def record_answer(plan, payload, credits_used, bouts=(), now=None, path=None, log=print):
    """After a 200 answer: a "us" call re-reads the US book list (its keys,
    and any not in US_BOOKS named in the log); the first "sharp" call checks
    its cost and Pinnacle's coverage of the card and writes keep or revert.
    Returns the check as saved; never raises (the record is kept beside the
    run, never in its way). A plain "us" call (switched off) writes nothing."""
    if plan.get("kind") != "sharp" and not plan.get("recheck"):
        return None
    try:
        check = load_sharp_check(path)
        stamp = _stamp(_now(now))
        if plan.get("kind") == "us" and plan.get("recheck"):
            keys = sorted({str(b.get("key")).lower() for ev in payload or [] if isinstance(ev, dict)
                           for b in ev.get("bookmakers") or [] if b.get("key")})
            if keys:
                new = sorted(set(keys) - set(US_BOOKS))
                check["us_books"] = {"checked_at": stamp, "books": keys, "not_in_list": new}
                if new:
                    log(f"       [Odds] US books not in odds_provider.US_BOOKS: {', '.join(new)} "
                        "- named in the next sharp call; add them to the list")
        elif plan.get("kind") == "sharp" and not check.get("first_call"):
            try:
                cost = float(credits_used)
            except (TypeError, ValueError):
                cost = None
            cov = _coverage(payload, list(bouts))
            share = (cov.get("pinnacle") or {}).get("share")
            if cost is None:
                verdict, reason = "revert", "the call's cost (x-requests-last) was not reported"
            elif cost > SHARP_MAX_COST:
                verdict, reason = "revert", f"the call cost {cost:g} credits, not {SHARP_MAX_COST}"
            elif share is None:
                verdict, reason = "revert", "no card bout to measure Pinnacle's coverage on"
            elif share < SHARP_MIN_COVERAGE:
                verdict, reason = "revert", f"Pinnacle priced {share:.0%} of the card's bouts"
            else:
                verdict, reason = "keep", f"cost {cost:g} credit; Pinnacle priced {share:.0%} of the card's bouts"
            check["first_call"] = {"at": stamp, "credits_used": cost, "coverage": cov,
                                   "verdict": verdict, "reason": reason}
            log(f"       [Odds] sharp books, first call: {verdict} - {reason}")
        save_sharp_check(check, path)
        return check
    except Exception as err:      # noqa: BLE001 - a record, never in the run's way
        log(f"       [Odds] sharp-book check not kept: {str(err)[:160]}")
        return {}
