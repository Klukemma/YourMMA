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


# ---------------------------------------------------------------- E1-04

def _eng3():
    return json.loads(gzip.open(FEEDS / "leagues" / "espn_eng.3_boards.json.gz").read())


def test_the_over_under_beside_the_price_is_read_from_the_block():
    """E1-04: DraftKings' block carries the over/under line with each side's
    current and opening price; read from the recorded League One boards."""
    rows = []
    for ev in _eng3():
        rows += sf.espn_prices((ev.get("competitions") or [{}])[0])
    ou = [q for q in rows if q["ou_line"] is not None]
    assert ou, "the recorded boards carry DraftKings' over/under"
    q = ou[0]
    assert q["ou_line"] in (1.5, 2.5, 3.5, 4.5) and q["over_dec"] > 1 and q["under_dec"] > 1
    # One block on the board: o3.5 +125 / u3.5 -175 now, +120 / -175 at the open.
    match = [x for x in ou if x["ou_line"] == 3.5 and x["over_dec"] == 2.25]
    assert match and match[0]["under_dec"] == round(1 + 100 / 175, 4) and match[0]["over_open"] == 2.2
    assert all("http" not in str(v) for x in rows for v in x.values())          # never a link


def test_a_block_without_a_total_has_none_and_mismatched_lines_are_not_a_pair():
    assert set(sf.espn_total({}).values()) == {None}
    t = {"total": {"over": {"close": {"line": "o2.5", "odds": "-120"}},
                   "under": {"close": {"line": "u3.5", "odds": "+100"}}}}
    assert sf.espn_total(t)["ou_line"] is None


def test_the_over_under_is_kept_in_its_own_file_and_only_once(tmp_path):
    rows = []
    for ev in _eng3():
        comp = (ev.get("competitions") or [{}])[0]
        for q in sf.espn_prices(comp):
            rows.append(dict(q, seen_at="2026-10-29T10:00:00Z", league="E2", season=2026, source_id=str(ev["id"]),
                             kickoff="2026-10-31T15:00:00Z", time_confirmed=True, home="A", away="B"))
    one_x_two = sf.keep_prices(rows, root=tmp_path, log=lambda *_: None)
    assert one_x_two == len(rows)
    ou = pd.read_csv(next(tmp_path.rglob("*-espn-ou.csv.gz")))
    assert list(ou.columns) == list(sf.OU_FIELDS) and len(ou) == sum(q["ou_line"] is not None for q in rows)
    t = pd.read_csv(next(tmp_path.rglob("*-espn.csv.gz")))
    assert list(t.columns) == list(sf.PRICE_FIELDS)                              # the 1X2 file is as it was
    sf.keep_prices(rows, root=tmp_path, log=lambda *_: None)
    assert len(pd.read_csv(next(tmp_path.rglob("*-espn-ou.csv.gz")))) == len(ou)


def test_football_data_fixture_prices_are_kept_each_time_they_move(tmp_path):
    """E1-04: the fixtures file is replaced whole on every sync; each new or
    moved price is appended to the day's "fd" file, with when it was seen."""
    import soccer_data as sd
    head = "Div,Date,Time,HomeTeam,AwayTeam,AvgH,AvgD,AvgA,MaxH,MaxD,MaxA,Avg>2.5,Avg<2.5\n"
    body = "E0,26/12/2026,15:00,Fulham,Brighton,{h},3.6,1.9,4.2,3.8,2.0,1.8,2.0\n"
    fixtures = tmp_path / "fixtures.csv"
    for h in ("3.9", "3.9", "4.1"):
        site = {sd.FIXTURES_URL: (head + body.format(h=h)).encode()}
        sd.sync_fixtures(["E0"], fetch=site.get, log=lambda *_: None, path=fixtures)
    kept = pd.read_csv(next(sd.PRICES.rglob("*-fd.csv.gz")))
    assert list(kept.columns) == list(sd.FD_PRICE_FIELDS)
    assert kept["avg_h"].tolist() == [3.9, 4.1]                                    # the repeat added nothing
    assert kept["match_id"].unique().tolist() == ["E0-20261226-fulham-brighton"]
