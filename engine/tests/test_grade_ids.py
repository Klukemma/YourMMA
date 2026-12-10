"""Grading by fighter id, void rows with their reasons, the record per engine
version beside the market, and what a logged pick records (plan item 1 and
the MMA part of item 9, 2026-12-08)."""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ENGINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENGINE))

import grade  # noqa: E402
from grade import (deduplicate, deduplicate_graded, engine_record,  # noqa: E402
                   engine_version, find_result, load_results, not_graded,
                   pick_record, write_back)

ARCHIVE = ENGINE / "data" / "UFC_with_mmr_rebuilt_dedup.csv"
HISTORY = ENGINE / "data" / "prediction_history.json"


def _pred(red, blue, winner, date, prob=0.6, stamp='2026-01-01T00:00:00', **extra):
    return {'red_corner': red, 'blue_corner': blue, 'predicted_winner': winner,
            'event_date': date, 'win_probability': prob, 'method_predicted': 'Decision',
            'event_name': 'Test', 'timestamp': stamp, **extra}


@pytest.fixture
def archive(tmp_path):
    """A small archive with ids: one fighter under two spellings (the
    placeholder 'new_' id on the older row), a replaced bout, a near-name
    opponent and a draw."""
    csv = tmp_path / "a.csv"
    pd.DataFrame({
        'date': ['2025-11-08', '2026-10-31', '2026-02-21', '2026-01-24', '2026-03-07', '2026-04-04', '2015-05-02'],
        'r_name': ['Zachary Reese', 'Mickey Gall', 'Zach Reese', 'Adam Fugitt', 'Gianni Vazquez', 'Carl Three', 'Cole Miller'],
        'b_name': ['Jackson McVey', 'Zach Reese', 'Michel Pereira', 'Ty Miller', 'Javid Basharat', 'Dan Four', 'Old Foe'],
        'r_id': ['new_aaa', 'ggg', 'aaa', 'fff', 'vvv', 'ccc', 'cml'],
        'b_id': ['jjj', 'aaa', 'ppp', 'tyy', 'bbb', 'ddd', 'ofo'],
        'winner': ['Zachary Reese', 'Zach Reese', 'Michel Pereira', 'Adam Fugitt', 'Gianni Vazquez', '', 'Cole Miller'],
        'method': ['KO/TKO', 'Submission', 'Decision - Unanimous', 'Submission', 'KO/TKO', 'Draw', 'Decision - Unanimous'],
        'fight_id': ['f1', 'f2', 'f3', 'f4', 'f5', 'f6', 'f7'],
    }).to_csv(csv, index=False)
    aliases = tmp_path / "aliases.json"
    aliases.write_text(json.dumps({"_comment": "x"}))
    return load_results(csv, aliases_path=aliases)


# --- matching on who fought ---------------------------------------------------

def test_a_bout_logged_under_another_spelling_is_found_by_fighter_id(archive):
    """Logged "Zachary Reese vs Mickey Gall"; the archive holds "Mickey Gall
    vs Zach Reese" under the same id. Name matching never graded it."""
    pick = _pred('Zachary Reese', 'Mickey Gall', 'Zachary Reese', '2026-10-31')
    assert find_result(pick, dict(archive)) is None          # names alone: missed
    graded, ungraded = grade.grade([pick], archive)
    assert ungraded == []
    row = graded[0]
    assert row['correct'] is True
    # Spelled as the log spells him, so everything that compares names -
    # the pick's grade, a parlay leg's corner - reads it right.
    assert row['actual_winner'] == 'Zachary Reese'
    assert row['actual_fight_id'] == 'f2'


def test_a_loss_under_another_spelling_is_graded_a_loss(archive):
    pick = _pred('Zachary Reese', 'Michel Pereira', 'Zachary Reese', '2026-02-21')
    graded, _ = grade.grade([pick], archive)
    assert graded[0]['correct'] is False
    assert graded[0]['actual_winner'] == 'Michel Pereira'


def test_the_placeholder_id_is_the_same_fighter(archive):
    """'new_aaa' is the sync's placeholder for 'aaa'."""
    assert grade.fighter_id('new_aaa') == 'aaa'
    assert archive.ids_of('Zachary Reese') == {'aaa'} == archive.ids_of('Zach Reese')
    pick = _pred('Zach Reese', 'Jackson McVey', 'Zach Reese', '2025-11-08')
    assert grade.grade([pick], archive)[0][0]['correct'] is True


def test_an_archive_without_ids_grades_by_name_as_before(tmp_path):
    csv = tmp_path / "n.csv"
    pd.DataFrame({'date': ['2026-01-24'], 'r_name': ['A One'], 'b_name': ['B Two'],
                  'winner': ['B Two'], 'method': ['KO/TKO']}).to_csv(csv, index=False)
    index = load_results(csv)
    graded, _ = grade.grade([_pred('B Two', 'A One', 'A One', '2026-01-24')], index)
    assert graded[0]['correct'] is False


def test_one_bout_logged_under_two_spellings_counts_once(archive):
    rows = grade.grade([_pred('Zachary Reese', 'Mickey Gall', 'Zachary Reese', '2026-10-31',
                              stamp='2026-10-27T00:00:00'),
                        _pred('Zach Reese', 'Mickey Gall', 'Mickey Gall', '2026-10-31',
                              stamp='2026-10-28T00:00:00')], archive)[0]
    kept = deduplicate_graded(rows)
    assert len(kept) == 1 and kept[0]['predicted_winner'] == 'Mickey Gall'


def test_the_alias_block_keeps_a_spelling_the_archive_dropped(tmp_path):
    """After a re-sync the archive may hold only "Zach Reese"; the id block
    in fighter_aliases.json keeps "Zachary Reese" linked to his id."""
    csv = tmp_path / "a.csv"
    pd.DataFrame({'date': ['2026-10-31'], 'r_name': ['Mickey Gall'], 'b_name': ['Zach Reese'],
                  'r_id': ['ggg'], 'b_id': ['aaa'], 'winner': ['Zach Reese'],
                  'method': ['Submission'], 'fight_id': ['f2']}).to_csv(csv, index=False)
    aliases = tmp_path / "aliases.json"
    pick = _pred('Zachary Reese', 'Mickey Gall', 'Zachary Reese', '2026-10-31')
    aliases.write_text(json.dumps({}))
    assert find_result(pick, load_results(csv, aliases_path=aliases)) is None
    aliases.write_text(json.dumps({"_fighter_ids": {"aaa": ["Zach Reese", "Zachary Reese"]}}))
    assert find_result(pick, load_results(csv, aliases_path=aliases))[1] == 'Zachary Reese'


def test_the_id_block_never_reaches_the_name_resolver():
    """fighter_aliases.json also feeds predict_card's NameResolver; an alias
    there would change which fighter a card name resolves to, and so a
    prediction. The id block sits under a key load_aliases skips."""
    from name_resolution import load_aliases, norm_name
    raw = json.loads((ENGINE / "data" / "fighter_aliases.json").read_text())
    resolver = load_aliases(ENGINE / "data" / "fighter_aliases.json")
    names = {norm_name(n) for names in raw["_fighter_ids"].values() for n in names}
    assert names and not names & set(resolver)


def test_every_id_in_the_block_is_an_archive_id():
    """Copied from the archive, not typed. Only the id is checked: the block
    exists for the day the archive drops one of the spellings."""
    df = pd.read_csv(ARCHIVE, low_memory=False, usecols=['r_id', 'b_id'])
    held = {grade.fighter_id(i) for c in 'rb' for i in df[f'{c}_id']}
    raw = json.loads((ENGINE / "data" / "fighter_aliases.json").read_text())
    assert set(raw["_fighter_ids"]) <= held


# --- the ship rule on the real log -------------------------------------------

THE_THREE = [  # (red, blue, logged date, pick won)
    ('Zachary Reese', 'Michel Pereira', '2026-02-21', False),
    ('Luke Riley', 'Michael Aswell', '2026-03-21', False),
    ('Zachary Reese', 'Mickey Gall', '2026-10-31', True),
]


@pytest.fixture(scope="module")
def real():
    history = json.loads(HISTORY.read_text())
    return history, load_results(ARCHIVE)


def test_the_three_bouts_name_matching_never_graded(real):
    """Zachary/Zach Reese twice (id 23dec7c47cb418f8) and Michael Aswell /
    Michael Aswell Jr. (01c9e4013afce141): logged, fought, and - matched on
    names alone, as of 2026-12-08 - never graded. By id, each is graded with
    its real result. (Whether names alone still miss them depends on how a
    later sync spells them, so that is pinned on the fixture above, not here.)"""
    history, index = real
    unique = deduplicate(history['predictions'])
    for red, blue, day, won in THE_THREE:
        picks = [p for p in unique if (p['red_corner'], p['blue_corner'], p['event_date'])
                 == (red, blue, day)]
        assert len(picks) == 1, (red, blue)
        graded, _ = grade.grade(picks, index)
        assert len(graded) == 1 and graded[0]['correct'] is won, (red, blue)


def test_grading_by_id_never_disagrees_with_grading_by_name(real):
    """The report-only regrade: every bout graded by name alone is graded the
    same way by id; matching by id only adds bouts."""
    history, index = real
    unique = deduplicate(history['predictions'])
    by_name = deduplicate_graded(grade.grade(unique, dict(index))[0])
    by_id = deduplicate_graded(grade.grade(unique, index)[0])
    key = lambda r: (r['timestamp'], r['red_corner'], r['blue_corner'])
    old, new = {key(r): r for r in by_name}, {key(r): r for r in by_id}
    assert set(old) <= set(new)
    assert all(old[k]['correct'] == new[k]['correct'] for k in old)


def test_every_void_row_says_why_and_is_never_graded():
    history = json.loads(HISTORY.read_text())
    for p in history['predictions']:
        if p.get('status') == 'void':
            assert re.match(r'(logged after the card|misresolved fighter): \S', p['void_reason']), p
            assert 'correct' not in p, p


# --- rows that will never be graded ------------------------------------------

def test_a_pick_made_for_the_wrong_fighter_is_void(archive):
    """The early-2026 resolver read "Ty Miller" as "Cole Miller": Fugitt
    fought Ty Miller, and the pick was made against somebody else."""
    pick = _pred('Adam Fugitt', 'Cole Miller', 'Adam Fugitt', '2026-01-24')
    status, kind, reason = not_graded(pick, archive)
    assert (status, kind) == ('void', 'misresolved fighter')
    assert 'Ty Miller' in reason and 'Cole Miller' in reason


def test_an_opponent_the_archive_does_not_know_is_a_changed_bout_not_a_void(archive):
    """Misresolved needs the logged opponent to be a fighter the archive
    knows: one it does not know may be the real opponent under a spelling it
    later dropped (review, 2026-12-10), so the row stays for a person."""
    pick = _pred('Adam Fugitt', 'Tyrone Millers', 'Adam Fugitt', '2026-01-24')
    status, kind, _ = not_graded(pick, archive)
    assert (status, kind) == ('pending', 'bout changed')


def test_a_shared_first_name_alone_is_not_a_misreading():
    """A replacement who shares only a first name is not a near namesake."""
    assert not grade._near_name('Chris Johnson', 'Chris Padilla')
    assert grade._near_name('Ty Miller', 'Cole Miller')
    assert grade._near_name('Leon Shahbazyan', 'Leon Shahbazian')


def test_a_replaced_opponent_stays_pending_with_its_reason(archive):
    pick = _pred('Javid Basharat', 'Said Nurmagomedov', 'Javid Basharat', '2026-03-07')
    status, kind, reason = not_graded(pick, archive)
    assert (status, kind) == ('pending', 'bout changed')
    assert 'Gianni Vazquez' in reason


def test_no_result_on_file_stays_pending(archive):
    status, kind, _ = not_graded(_pred('Ghost One', 'Ghost Two', 'Ghost One', '2026-01-24'), archive)
    assert (status, kind) == ('pending', 'no result on file')


def test_a_draw_stays_pending(archive):
    status, kind, _ = not_graded(_pred('Carl Three', 'Dan Four', 'Carl Three', '2026-04-04'), archive)
    assert (status, kind) == ('pending', 'draw or no contest')


def test_a_pick_logged_after_its_card_is_void(archive):
    pick = _pred('Ghost One', 'Ghost Two', 'Ghost One', '2025-12-14',
                 stamp='2026-01-22T17:55:14')
    status, kind, reason = not_graded(pick, archive)
    assert (status, kind) == ('void', 'logged after the card')
    assert '2026-01-22T17:55:14' in reason


def test_a_graded_pick_is_not_classified(archive):
    pick = _pred('Zachary Reese', 'Mickey Gall', 'Zachary Reese', '2026-10-31')
    assert not_graded(pick, archive) == (None, None, None)


def test_write_back_voids_with_a_reason_and_counts_it(archive, tmp_path):
    preds = [dict(_pred('Adam Fugitt', 'Cole Miller', 'Adam Fugitt', '2026-01-24'), status='pending'),
             dict(_pred('Zachary Reese', 'Mickey Gall', 'Zachary Reese', '2026-10-31'), status='pending'),
             dict(_pred('Ghost One', 'Ghost Two', 'Ghost One', '2026-01-24'), status='pending'),
             # void on an earlier run, settled since: graded, the reason gone
             dict(_pred('Zach Reese', 'Michel Pereira', 'Zach Reese', '2026-02-21'),
                  status='void', void_reason='misresolved fighter: x')]
    path = tmp_path / "h.json"
    path.write_text(json.dumps({"predictions": preds, "summary": {}}))
    graded = deduplicate_graded(grade.grade(deduplicate(preds), archive)[0])
    write_back(graded, [], path, archive)
    out = json.loads(path.read_text())
    rows = out["predictions"]
    assert rows[0]["status"] == "void" and rows[0]["void_reason"].startswith("misresolved fighter: ")
    assert rows[1]["status"] == "correct"
    assert rows[2]["status"] == "pending" and "void_reason" not in rows[2]
    assert rows[3]["status"] == "incorrect" and "void_reason" not in rows[3]
    s = out["summary"]
    assert (s["graded"], s["void"], s["pending"]) == (2, 1, 1)
    assert s["void_reasons"] == {"misresolved fighter": 1}
    assert s["total"] == s["graded"] + s["void"] + s["pending"]
    assert [v["key"] for v in s["by_engine"]["versions"]][:3] == ["leak", "model", "blend"]


# --- the record per engine version, beside the market -------------------------

def test_engine_version_follows_the_logged_time():
    assert engine_version({'timestamp': '2026-06-20T11:48:43'}) == 'leak'
    assert engine_version({'timestamp': '2026-09-26T20:39:03'}) == 'model'
    assert engine_version({'timestamp': '2026-10-09T20:40:09'}) == 'blend'
    assert engine_version({'timestamp': 'garbled'}) is None


def _row(prob, correct, stamp, day, red='A', blue='B', **extra):
    return {'red_corner': red, 'blue_corner': blue, 'predicted_winner': red,
            'win_probability': prob, 'correct': correct, 'timestamp': stamp,
            'actual_date': pd.Timestamp(day), 'event_date': day, **extra}


def _book(prices):
    """{(a, b, day): (american_a, american_b)} as load_market's close book."""
    from collections import defaultdict
    close = defaultdict(list)
    for (a, b, day), (pa, pb) in prices.items():
        close[(a.lower(), b.lower())].append((pd.Timestamp(day), pa, pb))
        close[(b.lower(), a.lower())].append((pd.Timestamp(day), pb, pa))
    return {'close': close, 'cache': defaultdict(list)}


def test_the_market_sits_beside_each_version_on_the_same_bouts():
    rows = [_row(0.70, True, '2026-10-09T10:00:00', '2026-10-10', 'A', 'B'),
            _row(0.60, False, '2026-10-16T10:00:00', '2026-10-17', 'C', 'D'),
            _row(0.55, True, '2026-10-23T10:00:00', '2026-10-24', 'E', 'F')]   # unpriced
    book = _book({('A', 'B', '2026-10-11'): (-200, 170), ('C', 'D', '2026-10-17'): (-150, 130)})
    record = engine_record(rows, None, book)
    blend = next(v for v in record['versions'] if v['key'] == 'blend')
    assert blend['bouts'] == 3 and blend['correct'] == 2 and blend['small_sample']
    m = blend['market']
    assert (m['bouts'], m['unpriced'], m['cards']) == (2, 1, 2)
    p_a = (200 / 300) / (200 / 300 + 100 / 270)
    p_c = (150 / 250) / (150 / 250 + 100 / 230)
    want = np.mean([-np.log(p_a), -np.log(1 - p_c)])
    assert m['market']['log_loss'] == pytest.approx(want)
    got = m['difference']['log_loss']
    assert got['mean'] == pytest.approx(m['shipped']['log_loss'] - m['market']['log_loss'])
    assert got['low'] <= got['mean'] <= got['high']
    # The blended version's model alone was never logged: missing, with why.
    assert blend['model_alone']['log_loss'] is None and blend['model_alone']['reason']
    # A version with nothing graded says so rather than showing zeros.
    leak = next(v for v in record['versions'] if v['key'] == 'leak')
    assert leak['bouts'] == 0 and leak['accuracy'] is None and leak['reason']


def test_a_single_card_has_no_interval_and_says_why():
    rows = [_row(0.70, True, '2026-09-26T20:00:00', '2026-09-26', 'A', 'B')]
    record = engine_record(rows, None, _book({('A', 'B', '2026-09-26'): (-200, 170)}))
    diff = next(v for v in record['versions'] if v['key'] == 'model')['market']['difference']
    assert diff['log_loss']['low'] is None and diff['log_loss']['reason']


def test_the_model_alone_is_read_from_the_log_where_it_was_logged():
    rows = [_row(0.70, True, '2026-12-12T10:00:00', '2026-12-12', win_prob_model=0.55),
            _row(0.60, False, '2026-12-12T10:00:00', '2026-12-12', 'C', 'D')]
    blend = next(v for v in engine_record(rows, None, _book({}))['versions'] if v['key'] == 'blend')
    alone = blend['model_alone']
    assert (alone['bouts'], alone['unknown']) == (1, 1)
    assert alone['log_loss'] == pytest.approx(-np.log(0.55)) and alone['reason']
    assert blend['market']['reason'] and blend['market']['difference'] is None


# --- what a logged pick records -------------------------------------------------

def _engine_pred(**kw):
    base = {'red': 'Red One', 'blue': 'Blue Two', 'winner': 'Blue Two', 'win_prob': 0.62,
            'confidence': 0.24, 'method': 'Decision', 'win_prob_model': 0.55,
            'market_prob': 0.35}
    return {**base, **kw}


def test_a_logged_pick_carries_the_model_the_market_and_the_code():
    rec = pick_record(_engine_pred(), 'UFC 335', '2026-12-12',
                      first_start='2026-12-12T22:15:00Z',
                      market_fetched_at='2026-12-12T17:00:00Z', code_hash='abc', commit='f00')
    assert rec['win_probability'] == 0.62 and rec['predicted_winner'] == 'Blue Two'
    assert rec['win_prob_model'] == 0.55
    # market_prob arrives as the red corner's; the pick is blue
    assert rec['market_prob'] == pytest.approx(0.65)
    assert rec['market_fetched_at'] == '2026-12-12T17:00:00Z'
    assert (rec['code_hash'], rec['commit']) == ('abc', 'f00')
    # The keys every earlier row has, unchanged, so grading reads both alike.
    for key in ('fight_id', 'event_name', 'event_date', 'first_start', 'red_corner',
                'blue_corner', 'confidence', 'method_predicted'):
        assert key in rec


def test_an_unpriced_pick_logs_no_market_and_no_fetch_time():
    rec = pick_record(_engine_pred(market_prob=None), 'E', '2026-12-12',
                      market_fetched_at='2026-12-06T18:38:38Z')
    assert rec['market_prob'] is None and rec['market_fetched_at'] is None


def test_the_code_hash_is_stable_and_follows_the_code(tmp_path):
    (tmp_path / "a.py").write_text("x = 1\n")
    first = grade.engine_code_hash(tmp_path)
    assert re.fullmatch(r'[0-9a-f]{16}', first) and grade.engine_code_hash(tmp_path) == first
    (tmp_path / "a.py").write_text("x = 2\n")
    assert grade.engine_code_hash(tmp_path) != first
    assert re.fullmatch(r'[0-9a-f]{16}', grade.engine_code_hash())


def test_the_engine_logs_through_pick_record():
    source = (ENGINE / "predict_card.py").read_text()
    body = source[source.index("def log_card_predictions("):source.index("def log_parlay_tickets(")]
    assert "_grade.pick_record(" in body
    assert "market_fetched_at=_market_fetched_at(pred)" in body
    assert "code_hash=" in body and "GITHUB_SHA" in body


# --- the app's record ---------------------------------------------------------

def test_the_app_record_carries_the_versions_and_the_voids():
    import app_export as ax
    summary = {"total": 10, "graded": 6, "correct": 4, "pending": 2, "void": 2,
               "void_reasons": {"misresolved fighter": 2}, "accuracy": 0.6,
               "unique_bouts_graded": 6,
               "by_engine": {"versions": [{"key": "blend", "bouts": 6,
                                           "log_loss": float("nan"), "brier": 0.21234567891}]}}
    payload = ax.performance_payload({"summary": summary})
    t = payload["track_record"]
    assert (t["void"], t["void_reasons"]) == (2, {"misresolved fighter": 2})
    version = t["by_engine"]["versions"][0]
    assert version["log_loss"] is None and version["brier"] == 0.212346   # read, cleaned
    assert "every engine version" in t["accuracy_scope"]
    # every caveat stays, and the market's has no typed number in it
    assert {"which_number_counts", "leak", "market"} <= set(payload["notes"])
    assert not re.search(r"\d", payload["notes"]["market"])
    json.dumps(payload, allow_nan=False)


def test_a_log_not_yet_split_by_version_says_so():
    import app_export as ax
    record = ax.performance_payload({"summary": {"accuracy": 0.6}})["track_record"]["by_engine"]
    assert record["versions"] == [] and record["reason"]
