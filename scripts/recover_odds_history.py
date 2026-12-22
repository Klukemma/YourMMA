"""F1-04, one-off: recover the prices the committed odds caches held.

Before F1-04 each cache kept a game's first and latest consensus price and
overwrote everything between, but every committed version of the cache is
still in git. This walks those versions (GitHub's REST API, since a runner's
clone is shallow) and keeps each distinct price they held, with the time it
was seen and the commit it came from:

    nfl/data/odds_history/recovered/lines.csv.gz    consensus line per game
    nfl/data/odds_history/recovered/td.csv.gz       anytime-TD summary per player
    engine/data/odds_history/recovered/lines.csv.gz the best price per fighter

LABELLED AS RECOVERED: these are the caches' summaries (a consensus or a best
price), not each book's answer, and a price that came and went between two
commits is not here. From F1-04 on, the full answers are in the season
folders beside these.

    python scripts/recover_odds_history.py      (needs gh; run once)
"""
import csv
import gzip
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = "Klukemma/YourMMA"
LABEL = "recovered from a committed cache version: its summary, not each book's answer"
NFL_LINE = ("seen_at", "game", "home", "away", "commence_time", "home_prob", "home_ml", "away_ml", "spread", "total",
            "spread_price_home", "spread_price_away", "total_price_over", "total_price_under", "books", "commit",
            "source")
NFL_TD = ("seen_at", "game", "home", "away", "commence_time", "player", "price", "best_price", "best_book", "books",
          "commit", "source")
UFC_LINE = ("seen_at", "fight", "date", "fighter_a", "fighter_b", "odds_a", "odds_b", "book_a", "book_b", "commit",
            "source")


def _gh(*args):
    return subprocess.run(["gh", "api", *args], check=True, capture_output=True, text=True).stdout


def versions(path):
    """(sha, date) of every commit that changed `path`, oldest first."""
    out, page = [], 1
    while True:
        got = json.loads(_gh(f"repos/{REPO}/commits?path={path}&per_page=100&page={page}"))
        out += [(c["sha"], c["commit"]["committer"]["date"]) for c in got]
        if len(got) < 100:
            return out[::-1]
        page += 1


def at(path, sha):
    try:
        return json.loads(_gh("-H", "Accept: application/vnd.github.raw", f"repos/{REPO}/contents/{path}?ref={sha}"))
    except (subprocess.CalledProcessError, json.JSONDecodeError):
        return None


def nfl_rows(cache, sha):
    lines, td = [], []
    for game, entry in (cache.get("games") or {}).items():
        for which in ("opening", "latest"):
            e = entry.get(which)
            if e and e.get("seen"):
                lines.append(dict(e, seen_at=e["seen"], game=game, commit=sha[:12], source=LABEL))
    for game, e in (cache.get("td") or {}).items():
        for who, q in (e.get("players") or {}).items():
            td.append(dict(q, seen_at=e.get("seen"), game=game, home=e.get("home"), away=e.get("away"),
                           commence_time=e.get("commence_time"), player=who, commit=sha[:12], source=LABEL))
    return lines, td


def ufc_rows(cache, sha):
    out = []
    for fight, e in (cache.get("fights") or {}).items():
        for when in sorted({e.get("first_seen"), e.get("last_seen")} - {None}):
            # The UFC cache keeps one price per fight (the latest), stamped
            # last_seen; first_seen only says when the fight was first priced.
            if when == e.get("last_seen"):
                out.append(dict(e, seen_at=when, fight=fight, commit=sha[:12], source=LABEL))
    return out


def dedupe(rows, key):
    """Keep the first commit that held each distinct price."""
    seen, out = set(), []
    for r in rows:
        k = tuple(r.get(f) for f in key)
        if k not in seen:
            seen.add(k)
            out.append(r)
    return out


def write(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (str(r.get("seen_at")), str(r.get("game") or r.get("fight")),
                                                 str(r.get("player", "")))))
    print(f"{path.relative_to(ROOT)}: {len(rows)} rows")


def main():
    lines, td = [], []
    nfl_versions = versions("nfl/data/odds_cache.json")
    for sha, _ in nfl_versions:
        cache = at("nfl/data/odds_cache.json", sha)
        if cache:
            a, b = nfl_rows(cache, sha)
            lines += a
            td += b
    lines = dedupe(lines, ("game", "seen_at", "home_ml", "away_ml", "spread", "total"))
    td = dedupe(td, ("game", "seen_at", "player", "price", "best_price"))
    write(ROOT / "nfl/data/odds_history/recovered/lines.csv.gz", NFL_LINE, lines)
    write(ROOT / "nfl/data/odds_history/recovered/td.csv.gz", NFL_TD, td)
    ufc = []
    ufc_versions = versions("engine/data/odds_cache.json")
    for sha, _ in ufc_versions:
        cache = at("engine/data/odds_cache.json", sha)
        if cache:
            ufc += ufc_rows(cache, sha)
    ufc = dedupe(ufc, ("fight", "seen_at", "odds_a", "odds_b"))
    write(ROOT / "engine/data/odds_history/recovered/lines.csv.gz", UFC_LINE, ufc)
    print(f"from {len(nfl_versions)} NFL and {len(ufc_versions)} UFC cache versions")
    return 0


if __name__ == "__main__":
    sys.exit(main())
