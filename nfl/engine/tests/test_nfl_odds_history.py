"""F1-04: every paid odds answer is kept, one row per book, market and side
(shared/odds_history.py), not just the cache's first and latest price."""
from datetime import datetime, timezone

import pandas as pd
import pytest

import nfl_odds as no
import odds_history as oh
from test_nfl_odds import _event


class _Reply:
    headers, text = {"x-requests-remaining": "400"}, ""

    def __init__(self, body, status=200):
        self.body, self.status_code = body, status

    def json(self):
        return self.body


def _events_from(rows):
    """Rebuild the API's answer from history rows."""
    out = {}
    for r in rows.itertuples():
        ev = out.setdefault(r.event_id, {"id": r.event_id, "commence_time": r.commence_time, "books": {}})
        ev["home_team"], ev["away_team"] = r.home, r.away
        book = ev["books"].setdefault(r.book, {})
        name = {"home": r.home, "away": r.away}.get(r.side, r.side.capitalize())
        o = {"name": name, "price": r.price}
        if pd.notna(r.point):
            o["point"] = r.point
        book.setdefault(r.market, []).append(o)
    return [{"id": e["id"], "commence_time": e["commence_time"], "home_team": e["home_team"],
             "away_team": e["away_team"],
             "bookmakers": [{"key": b, "title": b, "markets": [{"key": m, "outcomes": os} for m, os in ms.items()]}
                            for b, ms in e["books"].items()]} for e in out.values()]


def test_every_answer_is_kept_and_the_newest_rows_give_the_caches_latest(monkeypatch, tmp_path):
    import requests
    first = [dict(_event(), id="e1")]
    moved = _event(books=[{"key": "dk", "title": "DraftKings", "markets": [
        {"key": "h2h", "outcomes": [{"name": "Kansas City Chiefs", "price": -450},
                                    {"name": "Las Vegas Raiders", "price": 350}]},
        {"key": "totals", "outcomes": [{"name": "Over", "price": -105, "point": 43.5},
                                       {"name": "Under", "price": -115, "point": 43.5}]}]}])
    answers = iter([first, [dict(moved, id="e1")]])
    monkeypatch.setattr(requests, "get", lambda *a, **k: _Reply(next(answers)))
    upcoming = pd.DataFrame({"away": ["LV"], "home": ["KC"], "kickoff": [pd.Timestamp("2026-10-25 20:25")]})
    cache = no.empty()
    for hour in (12, 18):
        t = datetime(2026, 10, 20, hour, tzinfo=timezone.utc)
        no.refresh(cache, upcoming, api_key="K", refresh_asked=True, log=lambda *_: None, now=t, clock=lambda t=t: t)
    kept = oh.season_frame(no.HISTORY, 2026, "lines")
    assert sorted(kept["seen_at"].unique()) == ["2026-10-20T12:00:00Z", "2026-10-20T18:00:00Z"]
    assert len(kept) == (6 + 4) + 4 and set(kept["home"]) == {"KC"} and str(no.HISTORY).startswith(str(tmp_path))
    newest = kept[kept["seen_at"] == kept["seen_at"].max()]
    rebuilt = _events_from(newest.assign(home="Kansas City Chiefs", away="Las Vegas Raiders"))
    parsed, _ = no.parse_events(rebuilt)
    latest = next(iter(cache["games"].values()))["latest"]
    again = next(iter(parsed.values()))
    for k in ("home_prob", "home_ml", "away_ml", "total", "total_price_over", "books"):
        assert again[k] == latest[k], k


def test_a_failed_answer_keeps_nothing_and_a_broken_history_never_stops_the_run(monkeypatch, tmp_path):
    import requests
    monkeypatch.setattr(requests, "get", lambda *a, **k: _Reply({"message": "quota"}, status=429))
    upcoming = pd.DataFrame({"away": ["LV"], "home": ["KC"], "kickoff": [pd.Timestamp("2026-10-25 20:25")]})
    t = datetime(2026, 10, 20, 12, tzinfo=timezone.utc)
    no.refresh(no.empty(), upcoming, api_key="K", refresh_asked=True, log=lambda *_: None, now=t, clock=lambda: t)
    assert not no.HISTORY.exists()
    blocked = tmp_path / "a_file"
    blocked.write_text("")
    said = []
    assert no.keep_history("lines", [{"seen_at": "x"}], t, log=said.append, root=blocked / "under") == 0
    assert "history not kept" in said[0]


def test_the_touchdown_summary_is_kept_per_player(monkeypatch):
    import json
    from pathlib import Path
    event = json.loads((Path(__file__).parent / "fixtures" / "odds" / "td_event.json").read_text())
    key, entry = no.parse_td_event(event)
    seen = datetime(2026, 10, 20, 12, tzinfo=timezone.utc)
    rows = [dict(q, seen_at="s", event_id=entry["event_id"], commence_time=entry["commence_time"],
                 home=entry["home"], away=entry["away"], player=who) for who, q in entry["players"].items()]
    assert no.keep_history("td", rows, seen) == len(entry["players"]) > 0
    kept = oh.season_frame(no.HISTORY, 2026, "td")
    one = kept.iloc[0]
    assert entry["players"][one["player"]]["best_book"] == one["best_book"]


@pytest.mark.snapshot
def test_two_weeks_of_kept_answers_stay_under_three_megabytes():
    """F1-04's size check: the newest 14 day files of each kind, together,
    under 3 MB - else the TD rows are to be thinned."""
    from pathlib import Path
    root = Path(__file__).resolve().parents[2] / "data" / "odds_history"
    for kind in ("lines", "td"):
        files = sorted(root.glob(f"[0-9]*/*-{kind}.csv.gz"))[-14:]
        assert sum(f.stat().st_size for f in files) < 3_000_000, kind
