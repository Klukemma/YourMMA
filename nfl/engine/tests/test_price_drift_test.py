"""experiments/price_drift_test.py (C1-11): when to place the bet. The plan
is registered before any drift is computed; the run waits for 250 games;
the app's sentence is built from the result file."""
import gzip
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "experiments"))
import price_drift_test as pdt  # noqa: E402


def test_the_plan_is_registered_and_states_its_power_and_its_rule():
    text = " ".join(pdt.plan_text().split())
    assert "Smallest detectable effect" in text
    assert "at least MIN_GAMES = 250 rows" in text
    stored = json.loads(pdt.PLAN_FILE.read_text())
    assert stored["sha256"] == pdt.plan_sha256()


def _files(tmp_path, n_games=3, first_hours=100, close=(-200, 170)):
    """A tiny world: n_games of 2026 week 7, each with a recovered first
    price `first_hours` before kickoff and nflverse closing moneylines."""
    games, rec = [], []
    for i in range(n_games):
        home, away = f"H{i}", f"A{i}"
        games.append({"game_id": f"2026_07_{away}_{home}", "season": 2026, "week": 7, "gameday": "2026-10-25",
                      "gametime": "13:00", "home_team": home, "away_team": away,
                      "home_moneyline": close[0], "away_moneyline": close[1], "spread_line": 4.0})
        kick = pd.Timestamp("2026-10-25 17:00")
        seen = (kick - pd.Timedelta(hours=first_hours)).strftime("%Y-%m-%dT%H:%M:%SZ")
        rec.append({"seen_at": seen, "game": f"2026-10-25|{away}|{home}", "home": home, "away": away,
                    "commence_time": "2026-10-25T17:00:00Z", "home_prob": 0.6, "home_ml": -150, "away_ml": 130})
    g = tmp_path / "games.csv.gz"
    pd.DataFrame(games).to_csv(g, index=False)
    r = tmp_path / "recovered.csv.gz"
    pd.DataFrame(rec).to_csv(r, index=False)
    log = tmp_path / "log.json"
    log.write_text(json.dumps({"schema": 1, "picks": {}}))
    return dict(games_path=g, log_path=log, ledger_root=tmp_path / "ledger", recovered=r)


def test_drift_is_the_pick_sides_no_vig_chance_at_the_close_less_at_the_first_price(tmp_path):
    paths = _files(tmp_path)
    r, left = pdt.rows(**paths)
    assert len(r) == 3 and not left
    first = pdt.no_vig_home(pdt.american_to_decimal(-150), pdt.american_to_decimal(130))
    close = pdt.no_vig_home(pdt.american_to_decimal(-200), pdt.american_to_decimal(170))
    assert r["side_from"].eq("first price's favourite").all()          # no logged pick: the first favourite
    assert r["drift"].round(9).eq(round(close - first, 9)).all()        # shortened: positive
    count, _ = pdt.rows(with_close=False, **paths)
    assert "drift" not in count and len(count) == 3                     # the count computes no drift


def test_a_first_price_under_a_day_before_kickoff_is_left_out_and_counted(tmp_path):
    r, left = pdt.rows(**_files(tmp_path, first_hours=10))
    assert r.empty and left == {"first price under 24 h before kickoff": 3}


def test_the_logged_pick_is_the_side_and_the_ledger_counts(tmp_path):
    paths = _files(tmp_path, n_games=1)
    paths["log_path"].write_text(json.dumps({"schema": 1, "picks": {"2026_07_A0_H0": {"pick": "A0"}}}))
    led = tmp_path / "ledger" / "2026"
    led.mkdir(parents=True)
    rows = [{"seen_at": "2026-10-19T12:00:00Z", "event_id": "e", "commence_time": "2026-10-25T17:00:00Z",
             "home": "H0", "away": "A0", "book": b, "market": "h2h", "side": s, "point": "", "price": p}
            for b in ("x", "y") for s, p in (("home", -160), ("away", 140))]
    with gzip.open(led / "2026-10-19-lines.csv.gz", "wt") as f:
        pd.DataFrame(rows).to_csv(f, index=False)
    r, _ = pdt.rows(**paths)
    assert r["side"].iloc[0] == "A0" and r["side_from"].iloc[0] == "logged pick"
    assert r["source"].iloc[0] == "ledger"                                # earlier than the recovered price
    assert r["drift"].iloc[0] < 0                                         # the away dog drifted out


def test_the_word_needs_the_interval_to_clear_zero():
    assert pdt.word(0.001, 0.01) == "shortened"
    assert pdt.word(-0.01, -0.001) == "drifted out"
    assert pdt.word(-0.01, 0.01) == "no drift shown"


def test_before_the_run_the_app_is_told_how_many_games_wait_and_nothing_about_timing(tmp_path):
    s = pdt.status(out=tmp_path / "none.json", **_files(tmp_path))
    assert s["state"] == "waiting" and s["rows"] == 3 and s["needed"] == 250
    assert "3 of the 250 games" in s["text"] and "says nothing about betting early or late" in s["text"]


def test_after_the_run_the_sentence_is_the_result_files(tmp_path):
    out = tmp_path / "r.json"
    out.write_text(json.dumps({"result": {"word": "shortened", "rows": 260, "mean_drift": 0.012, "lo": 0.004,
                                          "hi": 0.02, "share_shortened": 0.61}}))
    s = pdt.status(out=out)
    assert s["state"] == "run" and s["text"].startswith(pdt.WORDS["shortened"])
    assert "+1.2 points" in s["text"] and "+0.4 to +2.0" in s["text"] and "260 games" in s["text"]
    assert "not Stake's price" in s["text"]


def test_the_run_refuses_with_fewer_games_than_the_plan_needs(monkeypatch, tmp_path):
    monkeypatch.setattr(pdt, "OUT", tmp_path / "out.json")
    monkeypatch.setattr(pdt, "rows", lambda with_close=True, **k: (pd.DataFrame([{"x": 1}] * 12), {}))
    with pytest.raises(SystemExit, match="12 rows of the 250"):
        pdt.main([])
