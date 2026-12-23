"""D1-01: the early-week UFC price, bought once on Monday's run.

The fight-day run (the dispatcher's predict run, G1-12) prices the card a
little before the first bout. This buys one more answer for the same card
early in the week, so each card week has two prices from the same source:
the line-move test (experiments/line_move_test.py, registered before any of
these prices existed) asks whether the move between them goes the way the
model disagreed with the early one.

    python engine/early_odds.py            run by the Monday sync

Costs 1 credit (one call returns every upcoming MMA bout). It buys nothing,
and says why in engine/data/odds_snapshots.csv, when:
  - it is switched off: SWITCHED OFF until the owner turns it on (the
    repository variable UFC_EARLY_ODDS=on, which the workflow passes in);
  - no card on file (app/data/card.json) is 2 to 9 days away;
  - there is no API key;
  - the key's last counter reads under CREDIT_FLOOR credits left (the NFL
    engine shares the key);
  - the month's credit plan (scripts/dispatcher.credit_plan, F1-03) cannot
    be read or its surplus does not cover the call.
What it buys is kept like every other answer: the ledger (odds_history, with
the books' spread), the cache (merged, as any fetch is) and the cache's fetch
log, which the credit plan reads.
"""
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

ENGINE = Path(__file__).resolve().parent
ROOT = ENGINE.parent
sys.path.insert(0, str(ENGINE))

import odds_cache  # noqa: E402
import odds_provider  # noqa: E402

CARD = ROOT / "app" / "data" / "card.json"
NFL_CACHE = ROOT / "nfl" / "engine" / "data" / "odds_cache.json"
URL = "https://api.the-odds-api.com/v4/sports/mma_mixed_martial_arts/odds"
CREDIT_FLOOR = 100
COST = 1
DAYS_OUT = (2, 9)


def switched_on(env=None):
    env = os.environ if env is None else env
    return str(env.get("UFC_EARLY_ODDS", "")).strip().lower() in ("1", "on", "true", "yes")


def _credits(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def last_counter(*caches):
    """The newest credits-left counter any engine on the key logged, or None."""
    seen = sorted((f.get("at", ""), _credits(f.get("credits_remaining")))
                  for c in caches for f in (c or {}).get("fetches") or []
                  if _credits(f.get("credits_remaining")) is not None)
    return seen[-1][1] if seen else None


def card_bouts(card):
    """[(red, blue)] of the card on file, in its order."""
    return [(f.get("red"), f.get("blue")) for f in (card or {}).get("fights") or []
            if f.get("red") and f.get("blue")]


def days_out(card, now):
    try:
        day = datetime.strptime(((card or {}).get("event") or {})["date"], "%Y-%m-%d").date()
    except (KeyError, TypeError, ValueError):
        return None
    return (day - now.date()).days


def decide(card, cache, nfl_cache, plan, key, env=None, now=None):
    """(buy, reason). Every reason not to is one the log keeps."""
    now = now or datetime.now(timezone.utc)
    if not switched_on(env):
        return False, "switched off (UFC_EARLY_ODDS)"
    out = days_out(card, now)
    if out is None or not DAYS_OUT[0] <= out <= DAYS_OUT[1]:
        return False, (f"no card {DAYS_OUT[0]}-{DAYS_OUT[1]} days out"
                       + (f" (the card on file is {out} days out)" if out is not None else ""))
    if not key:
        return False, "no API key"
    left = last_counter(cache, nfl_cache)
    if left is not None and left < CREDIT_FLOOR:
        return False, f"{left:g} credits left, under the floor of {CREDIT_FLOOR}"
    if plan is None:
        return False, "the month's credit plan cannot be read - nothing paid is bought"
    if plan.get("surplus", 0) < COST:
        return False, f"the month's surplus ({plan.get('surplus', 0):.0f}) does not cover {COST} credit"
    return True, f"the card is {out} days out; {left if left is not None else 'unknown'} credits left"


def _credit_plan(now):
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import dispatcher
        return dispatcher.credit_plan(now)
    except Exception as err:      # noqa: BLE001 - unreadable means nothing paid
        print(f"credit plan: {err}", file=sys.stderr)
        return None


def _load(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def fetch(key, get=None):
    """(status, payload, credits_left, credits_used, plan) of one call."""
    plan = odds_provider.ufc_plan()
    if get is None:
        import requests
        get = requests.get
    try:
        r = get(URL, params={"apiKey": key, **plan["params"]}, timeout=20)
    except Exception as err:      # noqa: BLE001
        print(f"  [Odds] network error: {str(err).replace(key, '<redacted>')}")
        return None, [], None, None, plan
    payload = r.json() if r.status_code == 200 else []
    return (r.status_code, payload, r.headers.get("x-requests-remaining"),
            r.headers.get("x-requests-last"), plan)


def run(env=None, now=None, get=None, card_path=CARD, cache_path=odds_cache.CACHE,
        nfl_cache_path=NFL_CACHE, snapshots=None, plan=None, history=None):
    env = os.environ if env is None else env
    now = now or datetime.now(timezone.utc)
    card = _load(card_path) or {}
    cache = odds_cache.load(cache_path)
    nfl = _load(nfl_cache_path) or {}
    key = env.get("ODDS_API_KEY", "")
    if plan is None and switched_on(env):
        plan = _credit_plan(now)
    buy, why = decide(card, cache, nfl, plan, key, env, now)
    event = (card.get("event") or {})
    bouts = card_bouts(card)
    stamp = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    if not buy:
        print(f"[Odds] early-week price not bought: {why}")
        odds_cache.log_snapshot("early", event.get("date"), event.get("name"), False, why,
                                bouts=len(bouts), now=stamp, path=snapshots)
        return {"bought": False, "reason": why}
    status, payload, left, used, ask = fetch(key, get)
    print(f"[Odds] early-week price: {ask['why']}; answered {status}; credits left {left}")
    if status == 200:
        odds_cache.keep_history(payload, now, root=history)
        odds_cache.keep_spread(payload, now, root=history)
        odds_provider.record_answer(ask, payload, used, bouts=bouts, now=now)
    parsed = odds_cache.parse_events(payload)
    odds_cache.merge(cache, parsed, now=stamp)
    odds_cache.record_fetch(cache, status, len(parsed), left, now=stamp, used=used)
    odds_cache.save(cache, cache_path)
    priced = sum(1 for a, b in bouts if odds_cache.find(cache, a, b, event.get("date")) is not None)
    odds_cache.log_snapshot("early", event.get("date"), event.get("name"), status == 200,
                            "bought" if status == 200 else f"the call answered {status}",
                            status=status, used=used, left=left, bouts=len(bouts), priced=priced,
                            now=stamp, path=snapshots)
    return {"bought": status == 200, "status": status, "priced": priced, "bouts": len(bouts)}


if __name__ == "__main__":
    run()
