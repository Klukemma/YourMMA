"""UFC fight-week check (F1-11): has the card changed since the prediction?

The card the app predicts is typed by hand. A bout can be cancelled or a
fighter replaced after that, and the app would keep showing the old bout.
Once a day in fight week (the dispatcher's check-card run, 0 credits) this
compares the card on file (app/data/card.json) with two outside lists:

  the odds list   the-odds-api's event list for MMA (free: no credit)
  Wikipedia       the event's page, its scheduled bouts ("vs.")

and flags only two things:

  new_opponent    one of our fighters is listed against someone else, in
                  either list, while our bout is not
  missing         our bout is absent from the odds list on this check and
                  on an earlier one at least MISSING_APART before it, with
                  no check between them finding it (the list answered each
                  time). One absent check is not a flag: books post late

Names are matched as the odds code matches them (odds_cache: the core name,
generational suffixes ignored, or the same first initial and surname).
Each flagged bout gets "changed_since_prediction" in card.json, which the
app shows as a note; the flags and every check are kept in
engine/data/card_check.json (per event; CHECKS_KEPT checks), and the
workflow posts new flags to the issue "UFC card changed since the
prediction". A source that fails is said, never read as "no bouts".

How well it works is measured after four cards, against the post-event
record of changes (fetch_fight_changes): the share of real changes flagged
before fight day, with at most one false alarm a card.

    python engine/check_card.py           (needs ODDS_API_KEY for the odds list)
"""
import json
import os
import re
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

ENGINE = Path(__file__).resolve().parent
ROOT = ENGINE.parent
sys.path.insert(0, str(ENGINE))

CARD = ROOT / "app" / "data" / "card.json"
STATE = ENGINE / "data" / "card_check.json"
WEEK_BEFORE, DAY_AFTER = 7, 1          # fight week: the card's date within these days
MISSING_APART = timedelta(hours=12)
CHECKS_KEPT = 20
DATE_WINDOW = 1                        # the odds list dates a US evening bout by its UTC start
FIELD = "changed_since_prediction"


def stamp(t):
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def parse(text):
    return datetime.strptime(str(text)[:19], "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc)


# ---------------------------------------------------------------- names

def _core(name):
    from odds_cache import _core as core
    return core(name)


def _initial(name):
    from odds_cache import _initial_and_surname as ias
    return ias(name)


def same(a, b):
    if not a or not b:
        return False
    if _core(a) == _core(b):
        return True
    x, y = _initial(a), _initial(b)
    return bool(x[1]) and x == y


def find_pair(red, blue, pairs):
    return next((p for p in pairs if (same(red, p[0]) and same(blue, p[1])) or (same(red, p[1]) and same(blue, p[0]))), None)


def opponent_of(fighter, pairs):
    for a, b in pairs:
        if same(fighter, a):
            return b
        if same(fighter, b):
            return a
    return None


# ---------------------------------------------------------------- the lists

def odds_pairs(events, card_day):
    """[(a, b)] from the-odds-api's event list, dated within DATE_WINDOW
    days of the card."""
    out = []
    for e in events or []:
        try:
            d = parse(e["commence_time"]).date()
        except (KeyError, ValueError, TypeError):
            continue
        if abs((d - card_day).days) <= DATE_WINDOW and e.get("home_team") and e.get("away_team"):
            out.append((e["home_team"], e["away_team"]))
    return out


def scheduled_bouts(wikitext):
    """[(a, b)] of the page's bouts not yet fought ({{MMAevent bout|weight|A|vs.|B|...}})."""
    from sync_wiki import plain, split_params, templates
    out = []
    for _, inner in templates(wikitext or "", "MMAevent bout"):
        params = [p.strip() for p in split_params(inner)[1:]]
        if len(params) >= 4 and re.fullmatch(r"vs\.?", plain(params[2]).strip(), re.I):
            a, b = plain(params[1]), plain(params[3])
            if a and b:
                out.append((a, b))
    return out


def fetch_odds(key, get=None):
    """(events, None) or (None, why)."""
    if not key:
        return None, "ODDS_API_KEY is not set"
    if get is None:
        from check_markets import SPORT, call
        status, body, _ = call(f"/sports/{SPORT}/events", {"dateFormat": "iso"}, key)
    else:
        status, body = get()
    if status != 200 or not isinstance(body, list):
        return None, f"the odds list answered {status}: {str(body)[:120]}"
    return body, None


def fetch_wiki(event_name, text_of=None):
    """(bouts, title, None) or (None, None, why)."""
    from check_fight_changes import title_candidates, wikitext
    text_of = text_of or wikitext
    for title in title_candidates(event_name):
        try:
            text = text_of(title)
        except Exception as err:                   # noqa: BLE001 - said, never read as "no bouts"
            return None, None, f"Wikipedia: {err.__class__.__name__}: {str(err)[:120]}"
        if text:
            bouts = scheduled_bouts(text)
            if bouts:
                return bouts, title, None
    return None, None, "no Wikipedia page with scheduled bouts for this event"


# ---------------------------------------------------------------- the check

def fight_week(card, now):
    try:
        d = date.fromisoformat(card["event"]["date"])
    except (KeyError, TypeError, ValueError):
        return False
    return now.date() - timedelta(days=DAY_AFTER) <= d <= now.date() + timedelta(days=WEEK_BEFORE)


def key_of(red, blue):
    return " v ".join(sorted((_core(red), _core(blue))))


def check(card, now, odds, wiki, state):
    """One check. `odds` / `wiki`: [(a, b)] or None (that source failed).
    Returns (state, flags): the state with this check appended, and the
    flags it raises [{red, blue, what, fighter, opponent, source, since}]."""
    event = card["event"]
    ev = state.setdefault("events", {}).setdefault(f"{event['date']} {event['name']}", {"checks": []})
    bouts = [(f["red"], f["blue"]) for f in card.get("fights") or []]
    this = {"at": stamp(now), "odds": None if odds is None else {}, "wiki": None if wiki is None else {},
            "odds_bouts": None if odds is None else len(odds), "wiki_bouts": None if wiki is None else len(wiki)}
    flags = []
    for red, blue in bouts:
        k = key_of(red, blue)
        for src, pairs in (("odds", odds), ("wiki", wiki)):
            if pairs is None:
                continue
            found = find_pair(red, blue, pairs) is not None
            this[src][k] = found
            if found:
                continue
            for fighter in (red, blue):
                opp = opponent_of(fighter, pairs)
                if opp is not None:
                    flags.append({"red": red, "blue": blue, "what": "new_opponent", "fighter": fighter,
                                  "opponent": opp, "source": "odds list" if src == "odds" else "Wikipedia",
                                  "since": this["at"]})
        if odds is not None and not this["odds"][k] and not any(f["red"] == red and f["blue"] == blue for f in flags):
            earlier = None
            for c in reversed(ev["checks"]):
                seen = (c.get("odds") or {}).get(k) if c.get("odds") is not None else None
                if seen is None:
                    continue                      # the list failed then, or the bout was not on the card
                if seen:
                    break                         # found in between: the absence starts after it
                if now - parse(c["at"]) >= MISSING_APART:
                    earlier = c["at"]
                    break
            if earlier:
                flags.append({"red": red, "blue": blue, "what": "missing", "fighter": None, "opponent": None,
                              "source": "odds list", "since": earlier})
    this["flags"] = flags
    ev["checks"] = (ev["checks"] + [this])[-CHECKS_KEPT:]
    return state, flags


def mark(card, flags):
    """card.json with each flagged bout's note set and every other cleared."""
    by = {}
    for f in flags:
        by.setdefault((f["red"], f["blue"]), []).append({k: f[k] for k in ("what", "fighter", "opponent", "source", "since")})
    for fight in card.get("fights") or []:
        notes = by.get((fight["red"], fight["blue"]))
        if notes:
            fight[FIELD] = notes
        else:
            fight.pop(FIELD, None)
    return card


def issue_text(card, flags):
    if not flags:
        return None
    lines = [f"The fight-week check of **{card['event']['name']}** ({card['event']['date']}) found changes since the prediction:", ""]
    for f in flags:
        if f["what"] == "new_opponent":
            lines.append(f"- {f['red']} vs {f['blue']}: {f['fighter']} is listed against **{f['opponent']}** ({f['source']}).")
        else:
            lines.append(f"- {f['red']} vs {f['blue']}: missing from the odds list since {f['since']}.")
    lines += ["", "The card is typed by hand: retype it and rerun predict if the change is real."]
    return "\n".join(lines)


def run(now=None, card_path=CARD, state_path=STATE, key=None, odds_get=None, wiki_text=None, log=print):
    now = now or datetime.now(timezone.utc)
    card = json.loads(Path(card_path).read_text())
    if not fight_week(card, now):
        log(f"   check-card: {card['event'].get('name')} ({card['event'].get('date')}) is not in fight week; nothing checked")
        return {"checked": False, "flags": [], "issue": None}
    day = date.fromisoformat(card["event"]["date"])
    events, why_odds = fetch_odds(key if key is not None else os.environ.get("ODDS_API_KEY", "").strip(), odds_get)
    odds = None if events is None else odds_pairs(events, day)
    wiki, title, why_wiki = fetch_wiki(card["event"]["name"], wiki_text)
    try:
        state = json.loads(Path(state_path).read_text())
    except (OSError, ValueError):
        state = {}
    state, flags = check(card, now, odds, wiki, state)
    ev = state["events"][f"{card['event']['date']} {card['event']['name']}"]
    ev["checks"][-1].update(odds_why=why_odds, wiki_why=why_wiki, wiki_title=title)
    Path(state_path).write_text(json.dumps(state, indent=1, sort_keys=True) + "\n")
    # app_export's own format, so a check that changes nothing changes no byte.
    Path(card_path).write_text(json.dumps(mark(card, flags), indent=1, sort_keys=True, allow_nan=False) + "\n")
    log(f"   check-card: odds list {why_odds or f'{len(odds)} bouts'}; Wikipedia {why_wiki or f'{len(wiki)} bouts ({title})'}; "
        f"{len(flags)} flag(s)")
    for f in flags:
        log(f"     {f['what']}: {f['red']} vs {f['blue']} {f.get('fighter') or ''} {f.get('opponent') or ''} ({f['source']})")
    return {"checked": True, "flags": flags, "issue": issue_text(card, flags)}


if __name__ == "__main__":
    out = run()
    if out["issue"]:
        Path(os.environ.get("RUNNER_TEMP", "/tmp")).joinpath("card_changes.md").write_text(out["issue"] + "\n")
