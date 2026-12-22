"""F1-14: each re-log keeps the quarterbacks it named, dated, and the record
counts how often the last one logged before kickoff did not start."""
from datetime import datetime

import pandas as pd

import nfl_export as nx
import nfl_predict as npred


def _game(home_qb, away_qb="Away Starter"):
    return {"home_qb": {"id": f"id-{home_qb}", "name": home_qb, "source": "projected"},
            "away_qb": {"id": f"id-{away_qb}", "name": away_qb, "source": "projected"}}


def test_a_re_log_adds_an_entry_only_when_a_quarterback_changes():
    t1, t2, t3 = datetime(2026, 12, 20, 10), datetime(2026, 12, 21, 10), datetime(2026, 12, 22, 10)
    log = npred.qb_log(None, _game("Starter"), t1)
    log = npred.qb_log(log, _game("Starter"), t2)
    assert len(log) == 1 and log[0]["home"]["name"] == "Starter" and log[0]["at"] == npred.stamp(t1)
    log = npred.qb_log(log, _game("Backup"), t3)
    assert [e["home"]["name"] for e in log] == ["Starter", "Backup"] and log[1]["at"] == npred.stamp(t3)


def test_the_record_counts_the_logged_quarterback_who_did_not_start():
    games = pd.DataFrame({"game_id": ["g1", "g2", "g3"], "played": [True, True, False],
                          "home_qb_id": ["id-Starter", "id-Starter", None], "home_qb": ["Starter"] * 3,
                          "away_qb_id": ["id-Away Starter"] * 3, "away_qb": ["Away Starter"] * 3})
    picks = [dict(_game("Backup"), game_id="g1", home="AAA", away="BBB", qb_log=[{}, {}]),
             dict(_game("Starter"), game_id="g2", home="CCC", away="DDD"),
             dict(_game("Starter"), game_id="g3", home="EEE", away="FFF")]            # not played yet
    picks[1]["away_qb"] = {"name": "Nobody", "id": None}
    r = nx.qb_check(picks, games)
    assert (r["team_games"], r["wrong"], r["no_logged_id"]) == (3, 1, 1)
    assert r["games"] == [{"game_id": "g1", "team": "AAA", "logged": "Backup", "started": "Starter",
                           "source": "projected", "qb_entries": 2}]
    assert nx.qb_check([dict(picks[0], qb_log=None)], games)["games"][0]["qb_entries"] is None
