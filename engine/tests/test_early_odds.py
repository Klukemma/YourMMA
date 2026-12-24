"""D1-01: the early-week UFC price - bought once on Monday when switched on
and the credits allow, every reason not to logged, and every answer kept."""
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ENGINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENGINE))

import early_odds as eo  # noqa: E402
import odds_cache  # noqa: E402

NOW = datetime(2027, 1, 4, 6, 5, tzinfo=timezone.utc)          # a Monday
ON = {"UFC_EARLY_ODDS": "on", "ODDS_API_KEY": "EXAMPLE"}
PLAN = {"surplus": 50}


def card(tmp_path, date="2027-01-09"):
    path = tmp_path / "card.json"
    path.write_text(json.dumps({"event": {"date": date, "name": "UFC Test"},
                                "fights": [{"red": "Alpha One", "blue": "Beta Two"},
                                           {"red": "Gamma Three", "blue": "Delta Four"}]}))
    return path


class Answer:
    status_code = 200
    headers = {"x-requests-remaining": "300", "x-requests-last": "1"}

    def json(self):
        return [{"id": "e1", "home_team": "Alpha One", "away_team": "Beta Two",
                 "commence_time": "2027-01-10T03:00:00Z", "bookmakers": [
                     {"key": "draftkings", "title": "DraftKings", "markets": [{"key": "h2h", "outcomes": [
                         {"name": "Alpha One", "price": -150}, {"name": "Beta Two", "price": 130}]}]}]}]


def _rows(path):
    return list(csv.DictReader(path.open()))


def test_switched_off_buys_nothing_and_says_so(tmp_path):
    calls = []
    out = eo.run(env={"ODDS_API_KEY": "EXAMPLE"}, now=NOW, get=lambda *a, **k: calls.append(1),
                 card_path=card(tmp_path), cache_path=tmp_path / "cache.json",
                 nfl_cache_path=tmp_path / "none.json", snapshots=tmp_path / "snap.csv", plan=PLAN)
    assert not out["bought"] and not calls
    (row,) = _rows(tmp_path / "snap.csv")
    assert row["kind"] == "early" and row["fetched"] == "0" and "switched off" in row["reason"]


def test_every_reason_not_to_buy_is_logged():
    c = {"event": {"date": "2027-01-09"}}
    assert eo.decide(c, {}, {}, PLAN, "K", ON, NOW)[0]
    assert "days out" in eo.decide({"event": {"date": "2027-01-30"}}, {}, {}, PLAN, "K", ON, NOW)[1]
    assert eo.decide(c, {}, {}, PLAN, "", ON, NOW)[1] == "no API key"
    low = {"fetches": [{"at": "2027-01-03T10:00:00Z", "credits_remaining": "60"}]}
    assert "under the floor" in eo.decide(c, low, {}, PLAN, "K", ON, NOW)[1]
    assert "under the floor" in eo.decide(c, {}, low, PLAN, "K", ON, NOW)[1], "the NFL counter counts too"
    assert "cannot be read" in eo.decide(c, {}, {}, None, "K", ON, NOW)[1]
    assert "does not cover" in eo.decide(c, {}, {}, {"surplus": 0}, "K", ON, NOW)[1]


def test_a_bought_price_is_kept_in_the_ledger_the_cache_and_the_fetch_log(tmp_path):
    cache_path = tmp_path / "cache.json"
    out = eo.run(env=ON, now=NOW, get=lambda *a, **k: Answer(), card_path=card(tmp_path),
                 cache_path=cache_path, nfl_cache_path=tmp_path / "none.json",
                 snapshots=tmp_path / "snap.csv", plan=PLAN, history=tmp_path / "hist")
    assert out == {"bought": True, "status": 200, "priced": 1, "bouts": 2}
    cache = odds_cache.load(cache_path)
    assert len(cache["fights"]) == 1
    assert cache["fetches"][-1]["credits_remaining"] == "300" and cache["fetches"][-1]["credits_used"] == "1"
    assert list((tmp_path / "hist").rglob("*-lines.csv.gz")) and list((tmp_path / "hist").rglob("*-spread.csv.gz"))
    (row,) = _rows(tmp_path / "snap.csv")
    assert row["fetched"] == "1" and row["card_bouts_priced"] == "1" and row["credits_used"] == "1"


def test_the_ledger_only_grows_and_leaves_the_cache_file_alone(tmp_path):
    """The ledger is appended to; keeping it never writes odds_cache.json."""
    cache_path = tmp_path / "cache.json"
    odds_cache.save(odds_cache.empty(), cache_path)
    before = cache_path.read_bytes()
    payload = Answer().json()
    sizes = []
    for stamp in (datetime(2027, 1, 4, 6, tzinfo=timezone.utc), datetime(2027, 1, 4, 7, tzinfo=timezone.utc)):
        odds_cache.keep_history(payload, stamp, root=tmp_path / "hist")
        sizes.append(sum(1 for _ in __import__("gzip").open(next((tmp_path / "hist").rglob("*-lines.csv.gz")), "rt")))
    assert sizes[1] > sizes[0]
    assert cache_path.read_bytes() == before


def test_fight_day_is_the_day_before_the_first_bout():
    assert odds_cache.fight_day("2027-01-09", "2027-01-10T00:00:00Z", now="2027-01-09T22:40:00Z")
    assert not odds_cache.fight_day("2027-01-09", "2027-01-10T00:00:00Z", now="2027-01-07T22:40:00Z")
    assert not odds_cache.fight_day("2027-01-09", "2027-01-10T00:00:00Z", now="2027-01-10T01:00:00Z")
    assert odds_cache.fight_day("2027-01-09", None, now="2027-01-09T12:00:00Z")


def test_the_monday_sync_runs_it_and_commits_what_it_writes():
    wf = (ENGINE.parent / ".github" / "workflows" / "update-dataset.yml").read_text()
    sync = wf[wf.rindex("python engine/sync_kaggle.py sync"):]
    block = sync[:sync.index("Verify the dataset")]
    assert block.index("python engine/grade.py --write") < block.index("python engine/early_odds.py")
    # On since the owner's go-ahead (2026-12-24); a repository variable set to off still turns each off.
    assert "UFC_EARLY_ODDS: ${{ vars.UFC_EARLY_ODDS || 'on' }}" in wf
    assert "UFC_SHARP_BOOKS: ${{ vars.UFC_SHARP_BOOKS || 'on' }}" in wf
    paths = wf[wf.index('PATHS="'):]
    paths = paths[:paths.index('"\n')]
    assert "engine/data/odds_snapshots.csv" in paths and "engine/data/sharp_books_check.json" in paths
