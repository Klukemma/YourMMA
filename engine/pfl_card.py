"""The PFL card (P1-02): the next PFL event's bouts from Wikipedia, each
predicted by the results model (world_model.py), for the MMA app's PFL
view (app/data/pfl.json).

Why the results model. The UFC model reads UFCStats, which has no PFL
fights. What exists for PFL fighters is their results in every promotion
(engine/data/world_bouts.csv.gz). The registered test P1-01
(experiments/pfl_results_test.py, run once) scored the results model on
969 PFL bouts from 2021 to 2026; the app shows chances and picks only if
it passed, with its record beside them, and builds every sentence about
it from that file.

Each run:
  1. reads "List of PFL events" and this year's and next year's season
     pages ("<year> in Professional Fighters League"): every event with a
     date, the next ones still to come;
  2. adds the PFL bouts of events since the last PFL bout on file to
     world_bouts.csv.gz (event pages, or the season page's section for an
     event without its own article). It only adds: a row already on file
     (same date, same two fighters) is never touched, nothing is deleted;
  3. predicts each bout of the next event with a card (fights not yet
     fought: {{MMAevent bout|weight|A|vs.|B}}), from every bout on file
     before today - the model fitted on all of them, both fighters' states
     as of today;
  4. writes app/data/pfl.json, saying why when there is no card.

    python engine/pfl_card.py
"""
import json
import math
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ENGINE = Path(__file__).resolve().parent
sys.path.insert(0, str(ENGINE))

APP_DATA = ENGINE.parent / "app" / "data"
OUT = APP_DATA / "pfl.json"
TEST = ENGINE / "experiments" / "pfl_results_test.json"
LIST = "List of PFL events"
SEASON = "{} in Professional Fighters League"
PFL = "Professional Fighters League"
MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}
SHOW_UPCOMING = 4
PICKS_AT = 0.65          # P1-01's picks_65 band: the test's own threshold
OVER_MIN_BOUTS = 30      # a calibration band named as too sure needs this many bouts
OVER_GAP = 0.08          # and favourites winning this far below the chance given
SCHEMA = 1


# ---------------------------------------------------------------- the pages

def _date(y, m, d):
    try:
        month = int(m) if str(m).isdigit() else MONTHS[str(m)[:3].lower()]
        return datetime(int(y), month, int(d)).date()
    except (KeyError, ValueError):
        return None


DTS = re.compile(r"\{\{\s*dts\s*\|\s*(\d{4})\s*\|\s*([A-Za-z]+|\d{1,2})\s*\|\s*(\d{1,2})", re.I)
LINK = re.compile(r"\[\[([^\]|]+)(?:\|([^\]]+))?\]\]")


def event_rows(text, page=""):
    """[{title, name, date, page}] from a page's event tables: each table
    row's first wikilink and its {{dts|Y|M|D}}. A link to a section of the
    same page ([[#Event]]) names an event without its own article: its
    bouts are in that section of `page`."""
    from sync_wiki import plain
    out = []
    for chunk in re.split(r"\n\|-", text or ""):
        d, m = DTS.search(chunk), LINK.search(chunk)
        if not d or not m:
            continue
        when = _date(*d.groups())
        target = m.group(1).strip()
        name = plain(m.group(2) or target.lstrip("#")).strip()
        if not when or not re.search(r"PFL|Professional Fighters", target + " " + name, re.I):
            continue
        section = target.startswith("#")
        out.append({"title": page if section else target.split("#")[0].strip(), "name": name,
                    "date": when, "page": page, "section": target.lstrip("#").strip() if section else None})
    return out


def all_events(pages):
    """Every dated PFL event the pages name, once each, oldest first. Pages
    name one event differently ("PFL MENA 12" and "PFL MENA 12: MMA's Most
    Wanted"), so an event is its date and its name before any colon; the
    first page in `pages` that names it wins (the season pages go first:
    their sections hold events with no article of their own)."""
    seen, out = {}, []
    for page, text in pages.items():
        for r in event_rows(text, page):
            # Pages can disagree on a date by a day (time zones): same name
            # within two days is the same event.
            name = r["name"].split(":")[0].strip().lower()
            if any(abs((r["date"] - d).days) <= 2 for d in seen.get(name, ())):
                continue
            seen.setdefault(name, []).append(r["date"])
            out.append(r)
    return sorted(out, key=lambda r: (r["date"], r["name"]))


def section_text(text, name):
    import probe_pfl
    return probe_pfl.section(text, name)


def card_bouts(text):
    """[{weight, a, b}] of the bouts not yet fought ({{MMAevent bout|weight|A|vs.|B|...}})."""
    from sync_wiki import plain, split_params, templates
    out = []
    for _, inner in templates(text or "", "MMAevent bout"):
        params = [p.strip() for p in split_params(inner)[1:]]
        if len(params) >= 4 and re.fullmatch(r"vs\.?", plain(params[2]).strip(), re.I):
            a, b = plain(params[1]).strip(), plain(params[3]).strip()
            if a and b:
                out.append({"weight": plain(params[0]).strip(), "a": a, "b": b})
    return out


def event_text(ev, pages, fetch_many):
    """The wikitext holding an event's bouts: its section of the season
    page, or its own article (fetched once and kept in `pages`)."""
    if ev["section"]:
        return section_text(pages.get(ev["page"], ""), ev["section"])
    if ev["title"] not in pages:
        pages.update(fetch_many([ev["title"]]))
    return pages.get(ev["title"], "")


# ---------------------------------------------------------------- results on file

def bout_keys(frame):
    from harvest_world import bout_key
    return {bout_key({"date": str(d)[:10], "winner": w, "loser": l})
            for d, w, l in zip(frame["date"], frame["winner"].astype(str), frame["loser"].astype(str))}


def new_results(events, pages, fetch_many, frame, today):
    """Rows for world_bouts.csv.gz: the bouts of PFL events dated after the
    last PFL bout on file and before today that the file does not hold."""
    from harvest_world import bout_key, dedupe
    from world_bouts import event_bouts
    pfl = frame[frame["promotion"].astype(str) == PFL]
    since = pd.to_datetime(pfl["date"]).max().date() if len(pfl) else None
    have, rows, read = bout_keys(frame), [], []
    for ev in events:
        if ev["date"] >= today or (since and ev["date"] < since):
            continue
        text = event_text(ev, pages, fetch_many)
        found = event_bouts(text, ev["name"]) if text else []
        for b in found:
            b["date"] = b.get("date") or ev["date"].isoformat()
            b["event"] = b.get("event") or ev["name"]
            b["promotion"] = b.get("promotion") or PFL
        read.append({"event": ev["name"], "date": ev["date"].isoformat(), "bouts": len(found)})
        rows += found
    add = [b for b in dedupe(rows) if bout_key(b) not in have]
    return add, read


def add_results(rows, path):
    """Append rows to world_bouts.csv.gz, sorted as the harvest sorts it.
    Nothing on file is changed or dropped."""
    if not rows:
        return 0
    old = pd.read_csv(path, low_memory=False)
    new = pd.DataFrame(rows, columns=list(old.columns))
    both = pd.concat([old, new], ignore_index=True).sort_values(["date", "event"], kind="stable")
    both.to_csv(path, index=False, compression="gzip")
    assert len(both) == len(old) + len(new)
    return len(new)


# ---------------------------------------------------------------- predictions

def predictor(path=None):
    import world_model as wm
    frame = wm.results_only(wm.load(path or wm.BOUTS))
    rows, states = wm.build(frame)
    model = wm.fit_live(rows)
    return wm, model, states, frame


def fighter_line(state, name):
    if state is None or state.bouts == 0:
        return {"name": name, "bouts": 0, "new": True}
    return {"name": name, "bouts": int(state.bouts), "wins": int(state.wins),
            "elo": round(float(state.elo), 1), "streak": int(state.streak),
            "finishes": int(state.finishes), "ko_losses": int(state.ko_losses),
            "last": state.last.date().isoformat() if state.last is not None else None, "new": False}


def predict_card(bouts, when, model=None, states=None, wm=None):
    from name_resolution import norm_name
    when = pd.Timestamp(when)
    out = []
    for b in bouts:
        ka, kb = norm_name(b["a"]), norm_name(b["b"])
        p = wm.chance(model, states, ka, kb, when)
        if not math.isfinite(p):
            p = None
        out.append({"weight": b["weight"], "a": fighter_line(states.get(ka), b["a"]),
                    "b": fighter_line(states.get(kb), b["b"]), "p_a": p,
                    "pick": None if p is None or p == 0.5 else (b["a"] if p > 0.5 else b["b"]),
                    "pick_prob": None if p is None else max(p, 1 - p)})
    return out


# ---------------------------------------------------------------- the record's words

def record_of(path=TEST):
    """P1-01's numbers and the sentence built from them."""
    path = Path(path)
    if not path.exists():
        return {"missing_reason": "the PFL test (P1-01) has no result file"}
    r = json.loads(path.read_text())
    yr = lambda s: str(s)[:4]
    rec = {k: r.get(k) for k in ("verdict", "bouts", "events", "accuracy_model", "log_loss_model",
                                 "log_loss_coin", "mean_d", "lo", "hi", "plan_registered_at",
                                 "last_pfl_bout_on_file", "judged")}
    rec["picks_65"] = r.get("picks_65") and {**r["picks_65"], "at_least": PICKS_AT}
    rec["calibration"] = r.get("calibration")
    # A chance band whose favourites won clearly less often than the model
    # said, with enough bouts to say so: named under the app's table.
    rec["overconfident"] = [c for c in (r.get("calibration") or [])
                            if c["bouts"] >= OVER_MIN_BOUTS and c["mean_chance"] - c["favourite_won"] >= OVER_GAP]
    span = f"{yr(r['judged'][0])}-{yr(r['last_pfl_bout_on_file'])}"
    if r["verdict"] == "PASS":
        rec["sentence"] = (
            f"On {r['bouts']:,} PFL bouts from {span}, each predicted only from results before it, "
            f"the model picked {r['accuracy_model']:.0%} of winners; its log loss was "
            f"{r['log_loss_model']:.3f} against a coin's {r['log_loss_coin']:.3f} (registered test P1-01). "
            "It was never measured against betting prices: there is no PFL price history on file, "
            "so whether it beats the books is not known.")
    else:
        rec["sentence"] = (
            f"On {r['bouts']:,} PFL bouts from {span} the model did not beat a coin (registered test "
            "P1-01), so no chance or pick is shown: each bout shows both fighters' records only.")
    return rec


CAVEATS = {
    "results_only": ("Results only: who beat whom, how and when, in every promotion on Wikipedia. "
                     "No strikes, takedowns, reach or camp - the UFC model's statistics do not exist for PFL fights."),
    "new": ("A fighter with no bout on file starts as a newcomer at the base rating; the chance then "
            "says more about the other fighter than about him."),
    "pfl_only_refresh": ("Each run adds the PFL's own new results; other promotions' results are as of "
                         "the last full harvest."),
}


# ---------------------------------------------------------------- the run

def run(now=None, fetch_many=None, bouts_path=None, out=OUT, test=TEST, log=print):
    import world_model as wm_mod
    if fetch_many is None:
        from check_fight_changes import fetch_many
    bouts_path = Path(bouts_path or wm_mod.BOUTS)
    now = now or datetime.now(timezone.utc)
    today = now.date()
    payload = {"schema": SCHEMA, "generated": now.strftime("%Y-%m-%dT%H:%M:%SZ"), "event": None,
               "bouts": [], "upcoming": [], "record": record_of(test), "caveats": CAVEATS, "errors": []}
    titles = [SEASON.format(y) for y in (today.year, today.year + 1)] + [LIST]
    pages = {}
    try:
        pages.update(fetch_many(titles))
    except Exception as err:                       # noqa: BLE001
        payload["errors"].append(f"Wikipedia: {err.__class__.__name__}: {str(err)[:160]}")
    events = all_events({t: pages[t] for t in titles if t in pages})
    past = [e for e in events if e["date"] < today]
    payload["last_event"] = ({"name": past[-1]["name"], "date": past[-1]["date"].isoformat()} if past else None)
    try:
        frame = pd.read_csv(bouts_path, low_memory=False)
        add, read = new_results(events, pages, fetch_many, frame, today)
        payload["added"] = {"bouts": add_results(add, bouts_path), "events_read": read}
    except Exception as err:                       # noqa: BLE001
        payload["errors"].append(f"results: {err.__class__.__name__}: {str(err)[:160]}")
    coming = [e for e in events if e["date"] >= today]
    payload["upcoming"] = [{"name": e["name"], "date": e["date"].isoformat()} for e in coming[:SHOW_UPCOMING]]
    card = None
    for ev in coming:
        try:
            bouts = card_bouts(event_text(ev, pages, fetch_many))
        except Exception as err:                   # noqa: BLE001
            payload["errors"].append(f"{ev['name']}: {err.__class__.__name__}: {str(err)[:120]}")
            continue
        if bouts:
            card = (ev, bouts)
            break
    if pages and not coming:
        payload["missing_reason"] = "Wikipedia lists no PFL event still to come"
    elif pages and not card:
        payload["missing_reason"] = "no upcoming PFL event has bouts on Wikipedia yet"
    elif not pages:
        payload["missing_reason"] = "Wikipedia could not be read this run"
    wm, model, states, frame = predictor(bouts_path)
    payload["data_through"] = str(pd.to_datetime(frame.loc[frame["promotion"].astype(str) == PFL, "date"]).max().date())
    if card:
        ev, bouts = card
        payload["event"] = {"name": ev["name"], "date": ev["date"].isoformat(),
                            "source": ev["section"] and f"{ev['page']}#{ev['section']}" or ev["title"]}
        shown = payload["record"].get("verdict") == "PASS"
        payload["bouts"] = predict_card(bouts, ev["date"], model, states, wm)
        if not shown:
            for b in payload["bouts"]:
                b["p_a"] = b["pick"] = b["pick_prob"] = None
        payload["chances_shown"] = shown
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=1, sort_keys=True, allow_nan=False, default=str) + "\n")
    log(f"pfl: event {payload['event'] and payload['event']['name']}, {len(payload['bouts'])} bouts, "
        f"upcoming {[u['name'] for u in payload['upcoming']]}, added {payload.get('added', {}).get('bouts')}, "
        f"why {payload.get('missing_reason')}, errors {payload['errors'][:2]}")
    return payload


if __name__ == "__main__":
    run()
