"""Every past week's full prediction cards, as the app showed them.

week.json holds one week. When the next week replaces it, that week's
cards - every chance, price, touchdown list, projection, ticket, injury
report and news line - would be gone, leaving only the pick log's
summary. This keeps them: nfl/app/data/weeks/<season>-<type>-<week>.json
is the last week.json the predict run wrote for that week, and the Week
tab's "Past weeks" draws it with the same game card as the live week.

Point in time. A game already under way or finished when that week.json
was written shows the pick logged before its kickoff (nfl_predict's
show_logged); a game still to come shows the last prediction made before
its kickoff, since no run predicted that week after it. The only thing
added later is what happened: each run fills in the final score of every
archived game the schedule has a result for (status "final" and
"score"). Nothing else in an archive is ever changed.

    python nfl/engine/nfl_archive.py --backfill   # every week in git history
"""
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

ENGINE = Path(__file__).resolve().parent
sys.path.insert(0, str(ENGINE))

import nfl_export as nx  # noqa: E402

WEEKS = nx.APP_DATA / "weeks"
INDEX = "index.json"


def key(payload):
    """A week's archive name: season, game type, week."""
    return f"{payload['season']}-{payload.get('game_type') or 'REG'}-{int(payload['week']):02d}"


def _dump(payload):
    # Compact: an archive is read whole by the app, never by a person.
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"


def fill_finals(payload, games):
    """Mark each game of `payload` the schedule has a result for as final,
    with its score. Returns how many games changed."""
    played = games[games["played"]].set_index("game_id")
    changed = 0
    for g in payload.get("games", []):
        gid = g.get("game_id")
        if gid not in played.index:
            continue
        row = played.loc[gid]
        score = {"home": int(row["home_score"]), "away": int(row["away_score"])}
        if g.get("status") != "final" or g.get("score") != score:
            g["status"], g["score"] = "final", score
            changed += 1
    return changed


def write(payload, games, out_dir=WEEKS):
    """Archive one week.json payload, its finals filled in."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = json.loads(json.dumps(payload))
    fill_finals(payload, games)
    path = out_dir / f"{key(payload)}.json"
    path.write_text(_dump(payload))
    return path


def roll(previous_path, new_payload, games, out_dir=WEEKS):
    """Before week.json is replaced: archive the week it held when the new
    payload is another week. Returns the archive written, or None."""
    previous_path = Path(previous_path)
    if not previous_path.exists():
        return None
    try:
        old = json.loads(previous_path.read_text())
        if key(old) == key(new_payload):
            return None
    except (ValueError, KeyError, TypeError):
        return None
    return write(old, games, out_dir)


def refresh(games, out_dir=WEEKS):
    """Fill in the finals that landed since each archive was written, and
    rewrite the index. Returns the archives changed."""
    out_dir = Path(out_dir)
    changed = []
    for path in sorted(out_dir.glob("*-*-*.json")):
        payload = json.loads(path.read_text())
        if fill_finals(payload, games):
            path.write_text(_dump(payload))
            changed.append(path.name)
    write_index(out_dir)
    return changed


def write_index(out_dir=WEEKS):
    """index.json: every archived week, newest first, with its label."""
    out_dir = Path(out_dir)
    rows = []
    for path in out_dir.glob("*-*-*.json"):
        p = json.loads(path.read_text())
        rows.append({"key": path.stem, "file": f"weeks/{path.name}", "season": p["season"], "week": p["week"],
                     "game_type": p.get("game_type") or "REG", "label": p.get("label"),
                     "games": len(p.get("games", [])), "generated": p.get("generated")})
    rows.sort(key=lambda r: (r["season"], r["game_type"] != "REG", r["week"]), reverse=True)
    if out_dir.exists():
        (out_dir / INDEX).write_text(json.dumps({"weeks": rows}, indent=1, sort_keys=True) + "\n")
    return rows


def archived(out_dir=WEEKS):
    """{key: "weeks/<file>"} for the weeks on file."""
    return {p.stem: f"weeks/{p.name}" for p in Path(out_dir).glob("*-*-*.json")}


# ---------------------------------------------------------------- backfill

def _git(*args, cwd=ENGINE):
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True).stdout


def backfill(games, out_dir=WEEKS, rel="nfl/app/data/week.json", skip=None):
    """Archive the last committed week.json of every week in git history
    (needs a full clone). The week week.json holds now is left to it.
    Returns {key: commit}."""
    root = _git("rev-parse", "--show-toplevel").strip()
    commits = _git("log", "--format=%H", "--", rel, cwd=root).split()
    last = {}
    for sha in commits:                       # newest first: the first seen per week is its last
        try:
            p = json.loads(_git("show", f"{sha}:{rel}", cwd=root))
            k = key(p)
        except (subprocess.CalledProcessError, ValueError, KeyError, TypeError):
            continue
        if k not in last:
            last[k] = (sha, p)
    done = {}
    for k, (sha, p) in last.items():
        if k == skip:
            continue
        write(p, games, out_dir)
        done[k] = sha[:12]
    write_index(out_dir)
    return done


if __name__ == "__main__":
    import nfl_data as nd
    if "--backfill" in sys.argv:
        current = json.loads((nx.APP_DATA / "week.json").read_text())
        got = backfill(nd.load_games(), skip=key(current))
        print(f"archived {len(got)} weeks: {', '.join(sorted(got))}")
    else:
        print(refresh(nd.load_games()))
