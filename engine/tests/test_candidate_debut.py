"""Candidate A5: the professional record before a fight, from Sherdog.

Every test builds a small archive and small Sherdog records by hand, so each
rule is seen working on its own; the last one replays the real archive with
later bouts hidden.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ENGINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENGINE))

import candidate_debut as cd


def archive(rows):
    """rows: (date, red id, red name, blue id, blue name, winner corner or
    None, method, event)."""
    out = []
    for i, (date, rid, rname, bid, bname, won, method, event) in enumerate(rows):
        winner = {"r": rname, "b": bname}.get(won)
        winner_id = {"r": rid, "b": bid}.get(won)
        out.append({"date": date, "event_name": event, "location": "Las Vegas, Nevada, USA",
                    "fight_id": f"f{i}", "r_id": rid, "r_name": rname,
                    "b_id": bid, "b_name": bname, "winner": winner,
                    "winner_id": winner_id, "method": method})
    return pd.DataFrame(out)


def bout(date, result, opponent, event="LFA 1", method="Decision (Unanimous)"):
    return {"date": date, "result": result, "opponent": opponent,
            "opponent_id": abs(hash(opponent)) % 10 ** 6, "event": event,
            "method": method, "round": "3", "time": "5:00"}


def record(target, sid, bouts, looked_up="2030-01-01", first_ufc=None,
           verified=True):
    return {"target": target, "id": sid, "verified": verified,
            "looked_up": looked_up, "first_ufc": first_ufc, "name": target,
            "slug": target.replace(" ", "-"), "bio": {}, "record": bouts}


ANN_REGIONAL = [bout("2018-01-10", "win", "Pat Low", method="KO (Punch)"),
                bout("2018-06-02", "loss", "Dee Hart", method="TKO (Punches)"),
                bout("2019-03-15", "win", "Kim Ray")]
FIGHTS = archive([
    ("2020-01-18", "a1", "Ann Lee", "b1", "Bea Cruz", "r", "KO/TKO", "UFC 246"),
    ("2020-06-06", "c1", "Cat Diaz", "a1", "Ann Lee", "b", "Submission", "UFC 251"),
])
ANN = record("Ann Lee", 101, ANN_REGIONAL + [
    bout("2020-01-18", "win", "Bea Cruz", "UFC 246 - X vs. Y", "KO (Punch)"),
    bout("2020-06-06", "win", "Cat Diaz", "UFC 251 - X vs. Y", "Submission (Armbar)")],
    first_ufc="2020-01-18")
CAT = record("Cat Diaz", 103, [
    bout("2019-11-01", "draw", "Uma Fox"),
    bout("2020-06-06", "loss", "Ann Lee", "UFC 251 - X vs. Y", "Submission (Armbar)")],
    first_ufc="2020-06-06")


def test_the_numbers_are_the_bouts_before_the_fight():
    out = cd.columns(FIGHTS, [ANN, CAT], [])
    debut = out.iloc[0]
    assert debut["r_pre_known"] == 1
    assert debut["r_pre_bouts"] == 3
    assert debut["r_pre_winrate"] == pytest.approx((2 + 2.5) / (3 + 5))
    assert debut["r_pre_finish_rate"] == pytest.approx(0.5)     # KO of 2 wins
    assert debut["r_pre_ko_losses"] == 1                         # the TKO
    assert debut["r_pre_days_since"] == (pd.Timestamp("2020-01-18")
                                         - pd.Timestamp("2019-03-15")).days
    second = out.iloc[1]
    # The debut's win is in; the second UFC bout's own result is not.
    assert second["b_pre_bouts"] == 4
    assert second["b_pre_winrate"] == pytest.approx((3 + 2.5) / (4 + 5))
    assert second["b_pre_finish_rate"] == pytest.approx(2 / 3)
    assert second["b_pre_days_since"] == (pd.Timestamp("2020-06-06")
                                          - pd.Timestamp("2020-01-18")).days
    # Cat's only earlier bout is a draw: one bout, no win, no finish rate.
    assert second["r_pre_bouts"] == 1
    assert np.isnan(second["r_pre_finish_rate"]) and second["r_pre_known"] == 1


def test_the_fights_own_entry_dated_a_day_early_is_not_counted():
    early = record("Ann Lee", 101, ANN_REGIONAL + [
        bout("2020-01-17", "win", "Bea Cruz", "UFC 246 - X vs. Y", "KO (Punch)")],
        first_ufc="2020-01-18")
    out = cd.columns(FIGHTS.iloc[:1], [early], [])
    assert out.iloc[0]["r_pre_bouts"] == 3


def test_hiding_later_bouts_changes_nothing():
    # Ann is matched by her bouts; a second "Ann Lee" arrives in 2021, after
    # which the name is shared - that must not reach back to 2020.
    fights = pd.concat([FIGHTS, archive([
        ("2021-02-06", "a2", "Ann Lee", "d1", "Dot Park", "b", "Decision - Unanimous",
         "UFC 258"),
        ("2021-05-01", "a1", "Ann Lee", "e1", "Eve Moss", "r", "KO/TKO", "UFC 261")])],
        ignore_index=True)
    ann = dict(ANN, record=ANN["record"] + [
        bout("2021-05-01", "win", "Eve Moss", "UFC 261 - X vs. Y", "KO (Punch)")])
    full = cd.columns(fights, [ann, CAT], [])
    cut = "2020-12-31"
    hidden = [dict(r, record=[b for b in r["record"] if b["date"] < cut])
              for r in (ann, CAT)]
    early = fights[fights["date"] < cut]
    part = cd.columns(early, hidden, [])
    pd.testing.assert_frame_equal(full.loc[early.index], part)
    assert full.loc[early.index, "r_pre_known"].iloc[0] == 1


def test_an_unknown_fighter_is_nan_with_a_zero_flag():
    out = cd.columns(FIGHTS, [ANN], [])
    first = out.iloc[0]
    assert first["b_pre_known"] == 0
    for k in cd.CORNER:
        assert np.isnan(first[f"b_{k}"])
    assert first["r_pre_known"] == 1


def test_diffs_are_nan_when_either_side_is_unknown():
    out = cd.columns(FIGHTS, [ANN, CAT], [])
    assert out.iloc[0]["pre_known_both"] == 0              # Bea has no record
    for k in cd.DIFFS:
        assert np.isnan(out.iloc[0][k])
    second = out.iloc[1]
    assert second["pre_known_both"] == 1
    assert second["pre_bouts_diff"] == second["r_pre_bouts"] - second["b_pre_bouts"]
    # Cat has no win, so the finish-rate difference is NaN even though both
    # records are known.
    assert np.isnan(second["pre_finish_rate_diff"])


def test_a_record_the_harvest_could_not_verify_is_never_used():
    out = cd.columns(FIGHTS, [dict(ANN, verified=False)], [])
    assert (out["r_pre_known"].iloc[0], out["b_pre_known"].iloc[1]) == (0, 0)


def test_a_namesakes_record_is_refused():
    # Same name, but none of Ann's archive bouts is on this page.
    other = record("Ann Lee", 999, [bout("2019-05-01", "win", "Zed Quin"),
                                    bout("2020-03-01", "loss", "Yan Ode")])
    out = cd.columns(FIGHTS, [other], [])
    assert out["r_pre_known"].iloc[0] == 0 and out["b_pre_known"].iloc[1] == 0


def test_one_page_two_archive_fighters_is_refused_from_when_both_hold_it():
    # The archive files a bout of this Sherdog fighter under a second "Ann
    # Lee" in 2021 (a sync mistake): from then on the page is ambiguous.
    fights = pd.concat([FIGHTS, archive([
        ("2021-02-06", "a2", "Ann Lee", "d1", "Dot Park", "b", "Decision - Unanimous",
         "UFC 258"),
        ("2021-05-01", "a1", "Ann Lee", "e1", "Eve Moss", "r", "KO/TKO", "UFC 261")])],
        ignore_index=True)
    ann = dict(ANN, record=ANN["record"] + [
        bout("2021-02-06", "loss", "Dot Park", "UFC 258 - X vs. Y")])
    out = cd.columns(fights, [ann], [])
    assert out["r_pre_known"].tolist() == [1, 0, 0, 0]
    assert out["b_pre_known"].tolist() == [0, 1, 0, 0]


def test_two_sherdog_fighters_for_one_archive_fighter_is_refused():
    contender = dict(record("Ann Lee", 555, [
        bout("2020-01-18", "win", "Bea Cruz", "UFC 246")]),
        first_contender="2019-08-01")
    out = cd.columns(FIGHTS, [ANN], [contender])
    assert out["r_pre_known"].iloc[0] == 0


def test_a_contender_record_must_hold_an_archive_bout():
    # Looked up before Ann's UFC debut: nothing in the archive to check it by.
    early = dict(record("Ann Lee", 101, ANN_REGIONAL, looked_up="2019-12-01"),
                 first_contender="2019-03-15")
    out = cd.columns(FIGHTS.iloc[:1], [], [early])
    assert out["r_pre_known"].iloc[0] == 0
    # The same page from the UFC harvest (looked up for this card and
    # verified against her regional bouts) is taken.
    ufc = record("Ann Lee", 101, ANN_REGIONAL, looked_up="2019-12-01",
                 first_ufc="2020-01-18")
    out = cd.columns(FIGHTS.iloc[:1], [ufc], [])
    assert out["r_pre_known"].iloc[0] == 1 and out["r_pre_bouts"].iloc[0] == 3


def test_a_page_older_than_the_fight_is_completed_from_the_archive():
    # Looked up between Ann's two UFC bouts: her debut is not on the page.
    stale = record("Ann Lee", 101, ANN_REGIONAL, looked_up="2019-12-01",
                   first_ufc="2020-01-18")
    out = cd.columns(FIGHTS, [stale], [])
    assert out["b_pre_bouts"].iloc[1] == 4
    assert out["b_pre_finish_rate"].iloc[1] == pytest.approx(2 / 3)
    assert out["b_pre_days_since"].iloc[1] == (pd.Timestamp("2020-06-06")
                                               - pd.Timestamp("2020-01-18")).days


def test_columns_keep_the_archive_index():
    fights = FIGHTS.set_index(pd.Index([40, 7]))
    out = cd.columns(fights, [ANN, CAT], [])
    assert list(out.index) == [40, 7]
    assert set(cd.CORNER + ("pre_known",)) <= {c[2:] for c in out.columns
                                                if c[:2] in ("r_", "b_")}


REAL = cd.ARCHIVE.exists() and cd.UFC_RECORDS.exists()


@pytest.mark.skipif(not REAL, reason="needs the archive and the Sherdog harvest")
def test_real_archive_hiding_later_bouts_changes_nothing():
    real = cd.read_archive()
    ufc, contender = cd.load_records(cd.UFC_RECORDS), cd.load_records(cd.CONTENDER_RECORDS)
    full = cd.columns(real, ufc, contender)
    cut = "2023-06-01"

    def hide(records):
        return [dict(r, record=[b for b in r.get("record") or [] if b["date"] < cut])
                for r in records]

    early = real[real["date"] < cut]
    part = cd.columns(early, hide(ufc), hide(contender))
    pd.testing.assert_frame_equal(full.loc[early.index], part)
    assert part["pre_known_both"].sum() > 0


def test_a_record_with_an_undated_bout_is_not_used():
    undated = dict(ANN, record=ANN["record"] + [dict(bout("2017-01-01", "win", "Ola Fry"),
                                                     date="")])
    out = cd.columns(FIGHTS, [undated], [])
    assert out["r_pre_known"].iloc[0] == 0
