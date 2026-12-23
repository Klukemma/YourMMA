"""Every past UFC card's full predictions, as the app showed them.

app/data/card.json holds one event. When the next card is predicted, the
last one - every bout's chances, prices, method and round charts, form,
news and tickets - would be gone, leaving only the track record's
summary. This keeps it: app/data/cards/<date>-<event>.json is the last
card.json written for that event, and the Card tab's "Past cards" draws
it with the same bout card as the live card. Results come from the track
record (performance.json's by_event), as they do for the live card once
it is over; nothing in an archive is ever changed.

    python engine/card_archive.py --backfill   # every event in git history
"""
import json
import re
import subprocess
import sys
from pathlib import Path

ENGINE = Path(__file__).resolve().parent
APP_DATA = ENGINE.parent / "app" / "data"
CARDS = APP_DATA / "cards"
INDEX = "index.json"


def key(card):
    """An event's archive name: its date and its name, as a file name."""
    ev = card.get("event") or {}
    date, name = ev.get("date"), ev.get("name") or "card"
    if not date:
        raise ValueError("a card with no event date")
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:60] or "card"
    return f"{date}-{slug}"


def _dump(card):
    return json.dumps(card, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"


def write(card, out_dir=CARDS):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{key(card)}.json"
    path.write_text(_dump(card))
    write_index(out_dir)
    return path


def roll(previous_path, new_card, out_dir=CARDS):
    """Before card.json is replaced: archive the card it held when the new
    one is another event. Returns the archive written, or None."""
    previous_path = Path(previous_path)
    if not previous_path.exists():
        return None
    try:
        old = json.loads(previous_path.read_text())
        if key(old) == key(new_card) or not (old.get("fights") or old.get("skipped")):
            return None
    except (ValueError, KeyError, TypeError):
        return None
    return write(old, out_dir)


def write_index(out_dir=CARDS):
    """index.json: every archived card, newest first."""
    out_dir = Path(out_dir)
    rows = []
    for path in out_dir.glob("*.json"):
        if path.name == INDEX:
            continue
        c = json.loads(path.read_text())
        ev = c.get("event") or {}
        rows.append({"key": path.stem, "file": f"cards/{path.name}", "date": ev.get("date"), "name": ev.get("name"),
                     "fights": len(c.get("fights") or []), "skipped": len(c.get("skipped") or []),
                     "generated": c.get("generated")})
    rows.sort(key=lambda r: (r["date"] or "", r["key"]), reverse=True)
    if out_dir.exists():
        (out_dir / INDEX).write_text(json.dumps({"cards": rows}, indent=1, sort_keys=True) + "\n")
    return rows


def _git(*args, cwd=ENGINE):
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True).stdout


def backfill(out_dir=CARDS, rel="app/data/card.json", skip=None):
    """Archive the last committed card.json of every event in git history
    (needs a full clone), except `skip` - the card on file now."""
    root = _git("rev-parse", "--show-toplevel").strip()
    last = {}
    for sha in _git("log", "--format=%H", "--", rel, cwd=root).split():    # newest first
        try:
            c = json.loads(_git("show", f"{sha}:{rel}", cwd=root))
            k = key(c)
        except (subprocess.CalledProcessError, ValueError, KeyError, TypeError):
            continue
        if k not in last and (c.get("fights") or c.get("skipped")):
            last[k] = (sha, c)
    done = {}
    for k, (sha, c) in last.items():
        if k == skip:
            continue
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{k}.json").write_text(_dump(c))
        done[k] = sha[:12]
    write_index(out_dir)
    return done


if __name__ == "__main__":
    if "--backfill" in sys.argv:
        current = json.loads((APP_DATA / "card.json").read_text())
        got = backfill(skip=key(current))
        print(f"archived {len(got)} cards: {', '.join(sorted(got))}")
    else:
        print(write_index())
