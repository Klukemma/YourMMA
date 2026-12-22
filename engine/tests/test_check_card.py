"""F1-11: the fight-week check - what it flags, what it never flags, and
that a failed source is said rather than read as an empty card."""
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import check_card as cc  # noqa: E402

NOW = datetime(2027, 1, 20, 15, 0, tzinfo=timezone.utc)
CARD = {"event": {"date": "2027-01-24", "name": "UFC 336: Ankalaev vs. Pereira"},
        "fights": [{"red": "Magomed Ankalaev", "blue": "Alex Pereira", "pick": "x"},
                   {"red": "Kai Kamaka III", "blue": "Pat Sabatini"},
                   {"red": "Abus Magomedov", "blue": "Brendan Allen"}]}
WIKI = """{{MMAevent card|Main card}}
{{MMAevent bout|Light Heavyweight|Magomed Ankalaev (c)|vs.|Alex Pereira| | | |}}
{{MMAevent bout|Featherweight|[[Kai Kamaka III]]|vs.|Pat Sabatini| | | |}}
{{MMAevent bout|Middleweight|Abusupiyan Magomedov|vs.|Brendan Allen| | | |}}
"""


def _events(pairs, day="2027-01-25T03:00:00Z"):
    return [{"home_team": a, "away_team": b, "commence_time": day} for a, b in pairs]


def _run(tmp_path, odds_pairs, wiki=WIKI, now=NOW, status=200):
    card = tmp_path / "card.json"
    if not card.exists():
        card.write_text(json.dumps(CARD))
    return cc.run(now=now, card_path=card, state_path=tmp_path / "state.json", key="k",
                  odds_get=lambda: (status, _events(odds_pairs)), wiki_text=lambda t: wiki, log=lambda *_: None)


def test_respelled_and_suffixed_names_match_and_nothing_is_flagged(tmp_path):
    out = _run(tmp_path, [("Alex Pereira", "Magomed Ankalaev"), ("Kai Kamaka", "Pat Sabatini"),
                          ("Abusupyian Magomedov", "Brendan Allen")])
    assert out["checked"] and out["flags"] == [] and out["issue"] is None
    assert all(cc.FIELD not in f for f in json.loads((tmp_path / "card.json").read_text())["fights"])


def test_a_new_opponent_is_flagged_at_once_and_noted_on_the_bout(tmp_path):
    out = _run(tmp_path, [("Alex Pereira", "Jiri Prochazka"), ("Kai Kamaka", "Pat Sabatini"),
                          ("Abus Magomedov", "Brendan Allen")])
    assert [(f["what"], f["fighter"], f["opponent"], f["source"]) for f in out["flags"]] == \
        [("new_opponent", "Alex Pereira", "Jiri Prochazka", "odds list")]
    fights = json.loads((tmp_path / "card.json").read_text())["fights"]
    assert fights[0][cc.FIELD][0]["opponent"] == "Jiri Prochazka" and cc.FIELD not in fights[1]
    assert "Jiri Prochazka" in out["issue"]


def test_missing_needs_two_absent_checks_twelve_hours_apart_with_none_between(tmp_path):
    rest = [("Alex Pereira", "Magomed Ankalaev"), ("Kai Kamaka", "Pat Sabatini")]
    assert _run(tmp_path, rest)["flags"] == []                                   # absent once
    assert _run(tmp_path, rest, now=NOW + timedelta(hours=2))["flags"] == []     # too soon after
    flags = _run(tmp_path, rest, now=NOW + timedelta(hours=13))["flags"]
    assert [(f["what"], f["red"], f["since"]) for f in flags] == [("missing", "Abus Magomedov", cc.stamp(NOW))]
    # Found again: the next absence starts over.
    full = rest + [("Abus Magomedov", "Brendan Allen")]
    assert _run(tmp_path, full, now=NOW + timedelta(hours=26))["flags"] == []
    assert _run(tmp_path, rest, now=NOW + timedelta(hours=40))["flags"] == []


def test_a_failed_source_is_said_and_never_flags_and_outside_fight_week_nothing_runs(tmp_path):
    out = _run(tmp_path, [], status=401)
    assert out["flags"] == []
    state = json.loads((tmp_path / "state.json").read_text())
    last = next(iter(state["events"].values()))["checks"][-1]
    assert last["odds"] is None and "answered 401" in last["odds_why"]
    out = _run(tmp_path, [], wiki="no bouts here", status=401)
    assert next(iter(json.loads((tmp_path / "state.json").read_text())["events"].values()))["checks"][-1]["wiki_why"]
    assert cc.run(now=NOW - timedelta(days=20), card_path=tmp_path / "card.json", state_path=tmp_path / "s2.json",
                  key="k", log=lambda *_: None)["checked"] is False
