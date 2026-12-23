"""F1-04: each paid UFC odds answer is kept, one row per book and fighter."""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "shared"))
import odds_cache  # noqa: E402
import odds_history as oh  # noqa: E402

ANSWER = [{"id": "ev1", "commence_time": "2026-12-27T03:00:00Z", "home_team": "Ana Lima", "away_team": "Bo Diaz",
           "bookmakers": [
               {"key": "dk", "title": "DraftKings", "markets": [{"key": "h2h", "outcomes": [
                   {"name": "Ana Lima", "price": -150}, {"name": "Bo Diaz", "price": 130}]}]},
               {"key": "fd", "title": "FanDuel", "markets": [{"key": "h2h", "outcomes": [
                   {"name": "Ana Lima", "price": -145}, {"name": "Bo Diaz", "price": 125}]}]}]}]


def test_each_answer_adds_its_rows_and_the_newest_give_the_caches_latest():
    first = datetime(2026, 12, 22, 9, tzinfo=timezone.utc)
    later = datetime(2026, 12, 22, 21, tzinfo=timezone.utc)
    assert odds_cache.keep_history(ANSWER, seen=first) == 4
    moved = json.loads(json.dumps(ANSWER))
    moved[0]["bookmakers"][0]["markets"][0]["outcomes"][0]["price"] = -170
    assert odds_cache.keep_history(moved, seen=later) == 4
    kept = oh.season_frame(odds_cache.HISTORY, 2026, "lines")
    assert len(kept) == 8 and kept["seen_at"].nunique() == 2
    newest = kept[kept["seen_at"] == kept["seen_at"].max()]
    dk = newest[(newest["book"] == "DraftKings") & (newest["side"] == "home")]
    assert dk["price"].tolist() == [-170]


def test_a_broken_history_never_stops_the_run(tmp_path):
    said = []
    (tmp_path / "f").write_text("")
    assert odds_cache.keep_history(ANSWER, root=tmp_path / "f" / "x", log=said.append) == 0
    assert "history not kept" in said[0]


def test_the_runs_commit_the_history():
    root = Path(__file__).resolve().parents[2]
    assert "engine/data/odds_history" in (root / ".github/workflows/update-dataset.yml").read_text()
    nfl = (root / ".github/workflows/nfl.yml").read_text()
    assert 'PATHS="nfl/data/odds_cache.json nfl/data/news.json nfl/data/odds_history"' in nfl


def test_the_markets_check_keeps_what_it_buys(tmp_path):
    # The owner: every live price we get is recorded. The manual markets
    # check's answers go to the ledger like the card's own.
    import gzip
    import check_markets
    body = {"id": "e1", "commence_time": "2026-12-27T01:00:00Z", "home_team": "A B", "away_team": "C D",
            "bookmakers": [{"key": "dk", "title": "DraftKings",
                            "markets": [{"key": "h2h_method", "outcomes": [{"name": "A B - KO", "price": 250}]}]}]}
    assert check_markets.keep_market(body, root=tmp_path) == 1
    (f,) = list(tmp_path.rglob("*-markets.csv.gz"))
    rows = gzip.open(f, "rt").read().strip().splitlines()
    assert rows[0].startswith("seen_at,event_id") and "DraftKings,h2h_method" in rows[1] and rows[1].endswith(",250")
