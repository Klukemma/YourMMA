"""F1-04: every paid odds answer, kept.

The caches keep a game's first and latest consensus price and overwrite
everything between; the answers themselves - each book's price at each
fetch - were bought and thrown away. Here each answer is appended as it
arrives, one row per book, market and side (and per player for the anytime
touchdown summary), with the time it was seen, to a small compressed file
per day and kind:

    <sport>/data/odds_history/<season>/<YYYY-MM-DD>-<kind>.csv.gz

One file a day, not one a season: a season file rewritten on every run
would put a new copy of the whole file into git each time; a day's file is
rewritten only by that day's runs. Read a season with season_frame().
Appending never raises - the history is kept beside the run, never in its
way.
"""
import csv
import gzip
import io
from datetime import datetime, timezone
from pathlib import Path

LINE_FIELDS = ("seen_at", "event_id", "commence_time", "home", "away", "book", "market", "side", "point", "price")
TD_FIELDS = ("seen_at", "event_id", "commence_time", "home", "away", "player", "price", "best_price", "best_book",
             "books")
# B1-19: each book's receiving-yards Over and Under, per player.
YARDS_FIELDS = ("seen_at", "event_id", "commence_time", "home", "away", "player", "book", "side", "point", "price")


def _stamp(t):
    if t is None:
        t = datetime.now(timezone.utc)
    if hasattr(t, "to_pydatetime"):
        t = t.to_pydatetime()
    if t.tzinfo is None:
        t = t.replace(tzinfo=timezone.utc)
    return t.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def path_for(root, season, kind, seen_at):
    return Path(root) / str(season) / f"{seen_at[:10]}-{kind}.csv.gz"


def append(root, season, kind, fields, rows, seen_at):
    """Append `rows` (dicts) to the day's file of `kind`; the header is
    written with a new file. Returns the number of rows kept (0 on any
    error, said by the caller's log)."""
    rows = list(rows)
    if not rows:
        return 0
    path = path_for(root, season, kind, seen_at)
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
    if not path.exists():
        w.writeheader()
    w.writerows(rows)
    # Each append is a gzip member of its own: a valid .gz that gzip and
    # pandas read as one stream.
    with gzip.open(path, "at", encoding="utf-8", newline="") as f:
        f.write(buf.getvalue())
    return len(rows)


def line_rows(events, seen_at, code=lambda name: name):
    """One row per book, market and side of a the-odds-api /odds answer.
    `code` maps a team name to the app's code (unknown names kept as given)."""
    out = []
    for ev in events or []:
        home_name, away_name = ev.get("home_team"), ev.get("away_team")
        home, away = code(home_name) or home_name, code(away_name) or away_name
        for book in ev.get("bookmakers") or []:
            title = book.get("title") or book.get("key")
            for market in book.get("markets") or []:
                for o in market.get("outcomes") or []:
                    name = o.get("name")
                    side = ("home" if name == home_name else "away" if name == away_name
                            else str(name or "").strip().lower())
                    out.append({"seen_at": seen_at, "event_id": ev.get("id"), "commence_time": ev.get("commence_time"),
                                "home": home, "away": away, "book": title, "market": market.get("key"),
                                "side": side, "point": o.get("point"), "price": o.get("price")})
    return out


def season_frame(root, season, kind):
    """Every row kept for a season and kind, oldest first."""
    import pandas as pd
    files = sorted((Path(root) / str(season)).glob(f"*-{kind}.csv.gz"))
    if not files:
        return pd.DataFrame(columns=LINE_FIELDS if kind != "td" else TD_FIELDS)
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
