"""F1-06: the one book's home/draw/away price on ESPN's boards is kept, with
when it was seen, never once the match has started - stored, used by no pick."""
import gzip
import json
from pathlib import Path

import pandas as pd

import soccer_feed as sf

FEEDS = Path(__file__).resolve().parent / "fixtures" / "feeds"


def _board(day):
    return json.loads(gzip.open(FEEDS / f"espn_D1_board_{day}.json.gz").read())


def _prices(day, seen_at):
    got = []
    sf.parse_espn(_board(day), "D1", request=f"espn:D1:{day}", seen_at=seen_at, log=lambda *_: None, prices=got)
    return got


def test_both_of_espns_shapes_give_three_decimal_prices():
    dk = [q for q in _prices("20261030", "2026-10-29T10:00:00Z") if q["book"] == "DraftKings"]
    assert dk, "the recorded board carries DraftKings' moneyline"
    q = dk[0]
    assert all(q[f"{k}_dec"] > 1 for k in ("home", "draw", "away"))
    assert q["home_open"] is not None and q["time_confirmed"] in (True, False)
    # The board's own numbers: +200 home is 3.0, +265 draw 3.65, +105 away 2.05.
    match = [x for x in dk if (x["home_dec"], x["draw_dec"], x["away_dec"]) == (3.0, 3.65, 2.05)]
    assert len(match) == 1 and match[0]["home_open"] == 3.05 and match[0]["draw_open"] == 3.55
    b365 = [q for q in _prices("20261101", "2026-10-31T10:00:00Z") if q["book"] == "Bet 365"]
    assert b365 and all(q["home_dec"] > 1 and q["home_open"] is None for q in b365)
    assert any(q["away_dec"] == 2.6 for q in b365)                        # "value": 2.6, "8/5"


def test_nothing_seen_at_or_after_kickoff_is_kept():
    late = _prices("20261030", "2026-11-05T00:00:00Z")
    assert late == []


def test_each_run_adds_only_what_the_day_file_does_not_hold(tmp_path):
    got = _prices("20261030", "2026-10-29T10:00:00Z")
    first = sf.keep_prices(got, root=tmp_path, log=lambda *_: None)
    assert first == len(got) > 0
    assert sf.keep_prices(got, root=tmp_path, log=lambda *_: None) == 0
    t = pd.read_csv(next(tmp_path.rglob("*-espn.csv.gz")))
    assert list(t.columns) == list(sf.PRICE_FIELDS) and len(t) == first
    said = []
    assert sf.keep_prices([{"season": 2026}], root=tmp_path, log=said.append) == 0 and said     # never stops


def test_sync_keeps_them_beside_the_snapshot_not_in_it(tmp_path):
    day = "20261030"

    def get(url):
        if "scoreboard" in url and day in url and "ger.1" in url:
            return json.dumps(_board(day)).encode()
        raise OSError("not recorded")
    snap = sf.sync(now=pd.Timestamp("2026-10-29T10:00:00Z").to_pydatetime(), path=tmp_path / "feed.json", get=get,
                   leagues=("D1",), days_back=0, days_ahead=2, log=lambda *_: None)
    assert all("home_dec" not in r for r in snap["rows"])
    assert list(Path(sf.PRICES).rglob("*-espn.csv.gz"))
