"""candidate_features_build.py: the A1-A4 columns of the pre-registered
candidate-features test (experiments/candidate_features.py).

Two kinds of test. Synthetic careers built by hand state exactly what each
column must be - an opponent-adjusted rate, an 18-month window, a late-round
ratio - and that a fighter with no evidence reads NaN, never 0. The real-data
tests prove point in time the blunt way: hide every bout on or after a
fight's date (keeping the fight itself, its result and statistics scrambled)
and its columns must not move.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ENGINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENGINE))

import candidate_features_build as cb  # noqa: E402

UFC_CSV = ENGINE / "data" / "UFC_with_mmr_rebuilt_dedup.csv"


# --- synthetic archive -----------------------------------------------------

def bout(fight_id, date, r, b, *, winner=None, method="Decision - Unanimous",
         finish_round=3, match_time=300, total_rounds=3,
         r_sig=0, b_sig=0, r_td=0, b_td=0, r_kd=0, b_kd=0):
    """One bout. Counts default to 0 because they are COUNTS of what happened
    in it; the columns under test are what must never be filled."""
    return {"fight_id": fight_id, "date": date, "r_id": r, "b_id": b,
            "r_name": r, "b_name": b, "winner_id": r if winner is None else winner,
            "method": method, "finish_round": finish_round,
            "match_time_sec": match_time, "total_rounds": total_rounds,
            "r_sig_str_landed": r_sig, "b_sig_str_landed": b_sig,
            "r_td_landed": r_td, "b_td_landed": b_td, "r_kd": r_kd, "b_kd": b_kd}


def archive(*bouts):
    return pd.DataFrame(list(bouts))


def row(cols, frame, fight_id):
    return cols.loc[frame.index[frame["fight_id"] == fight_id][0]]


# Opponent adjustment: F fights O twice; O's league rate comes from O's two
# bouts against X and Y only. Fifteen-minute decisions throughout.
A1_BOUTS = [
    bout("o1", "2020-01-01", "O", "X", r_sig=30, b_sig=45, r_td=1, b_td=2),
    bout("o2", "2020-02-01", "O", "Y", r_sig=60, b_sig=15, r_td=3, b_td=0),
    bout("f1", "2020-03-01", "F", "O", r_sig=50, b_sig=20, r_td=3, b_td=1),
    bout("f2", "2020-03-15", "O", "F", r_sig=10, b_sig=40, r_td=0, b_td=0),
    bout("t", "2020-05-01", "F", "Y"),
]


def test_a1_is_observed_minus_what_opponents_allowed_the_rest_of_the_league():
    a = archive(*A1_BOUTS)
    f = row(cb.columns(a, rounds=None), a, "t")
    # O allowed 45 + 15 = 60 strikes in 30 minutes to X and Y: 2.0 a minute.
    # F landed 50 + 40 in 30 minutes against O: expected 60, observed 90.
    assert f["r_a1_adj_slpm"] == pytest.approx((90 - 60) / 30)
    # O landed 30 + 60 = 90 in 30 minutes against the rest: 3.0 a minute.
    assert f["r_a1_adj_sapm"] == pytest.approx((30 - 90) / 30)
    # O conceded 2 takedowns in 30 minutes; F landed 3.
    assert f["r_a1_adj_td15"] == pytest.approx(15 * (3 - 2) / 30)


def test_a1_leaves_out_every_bout_the_opponent_had_against_the_fighter():
    # Were O's two bouts against F counted, O would have "allowed" 50 + 40
    # more strikes and the adjusted rate would be far lower than 1.0.
    a = archive(*A1_BOUTS)
    assert row(cb.columns(a, rounds=None), a, "t")["r_a1_adj_slpm"] == pytest.approx(1.0)


def test_a1_skips_an_opponent_with_too_little_league_history():
    a = archive(*[b for b in A1_BOUTS if b["fight_id"] != "o2"])
    assert cb.MIN_OPP_BOUTS == 2
    f = row(cb.columns(a, rounds=None), a, "t")
    for name in cb.A1_COLUMNS:
        assert np.isnan(f[f"r_{name}"]), name


def test_a1_reads_no_opponent_bout_on_the_same_date_or_after():
    later = bout("late", "2020-05-01", "O", "Z", r_sig=0, b_sig=900, r_td=0, b_td=50)
    after = bout("after", "2020-06-01", "O", "Q", r_sig=0, b_sig=900, r_td=0, b_td=50)
    base = row(cb.columns(archive(*A1_BOUTS), rounds=None), archive(*A1_BOUTS), "t")
    a = archive(*A1_BOUTS, later, after)
    moved = row(cb.columns(a, rounds=None), a, "t")
    for name in cb.A1_COLUMNS:
        assert moved[f"r_{name}"] == pytest.approx(base[f"r_{name}"]), name


# Recent damage: K is knocked out in January 2019, wins in June 2020, and is
# predicted in September 2020.
A2_BOUTS = [
    bout("k1", "2019-01-01", "Z", "K", winner="Z", method="KO/TKO", finish_round=1,
         match_time=100, r_kd=2),
    bout("k2", "2020-06-01", "K", "Z", winner="K", r_kd=0, b_kd=0),
    bout("k3", "2020-09-01", "K", "W"),
]


def test_a2_counts_only_the_last_18_months():
    a = archive(*A2_BOUTS)
    a.loc[a["fight_id"] == "k2", "b_kd"] = 1      # K is red in k2: Z dropped K once
    cols = cb.columns(a, rounds=None)
    sep = row(cols, a, "k3")
    assert sep["r_a2_ko_losses_18m"] == 0            # the KO was 20 months ago
    assert sep["r_a2_kd_suffered_18m"] == 1
    assert sep["r_a2_days_since_ko_loss"] == (pd.Timestamp("2020-09-01")
                                             - pd.Timestamp("2019-01-01")).days
    assert sep["r_a2_ko_loss_known"] == 1
    june = row(cols, a, "k2")                         # K red in June
    assert june["r_a2_ko_losses_18m"] == 1
    assert june["r_a2_kd_suffered_18m"] == 2
    assert june["r_a2_days_since_ko_loss"] == (pd.Timestamp("2020-06-01")
                                              - pd.Timestamp("2019-01-01")).days


def test_a2_knockdowns_are_unknown_when_a_bout_in_the_window_lacks_them():
    a = archive(*A2_BOUTS)
    a.loc[a["fight_id"] == "k2", "b_kd"] = np.nan
    sep = row(cb.columns(a, rounds=None), a, "k3")
    assert np.isnan(sep["r_a2_kd_suffered_18m"])
    assert sep["r_a2_ko_losses_18m"] == 0             # the count it can make stays


def test_a2_a_fighter_never_knocked_out_has_no_days_since_and_a_zero_flag():
    a = archive(*A2_BOUTS)
    w = row(cb.columns(a, rounds=None), a, "k2")      # Z, red in k1, blue in k2
    assert w["b_a2_ko_loss_known"] == 0
    assert np.isnan(w["b_a2_days_since_ko_loss"])
    assert w["b_a2_ko_losses_18m"] == 0


def test_a3_is_a_true_count_over_24_months():
    a = archive(*A2_BOUTS)
    cols = cb.columns(a, rounds=None)
    assert row(cols, a, "k3")["r_a3_ufc_bouts_24m"] == 2
    assert row(cols, a, "k3")["b_a3_ufc_bouts_24m"] == 0     # W's debut: zero UFC bouts
    late = archive(*A2_BOUTS, bout("k4", "2021-02-01", "K", "V"))
    # 2019-02-01 onward: the January 2019 knockout has left the window.
    assert row(cb.columns(late, rounds=None), late, "k4")["r_a3_ufc_bouts_24m"] == 2
    later = archive(*A2_BOUTS, bout("k4", "2020-12-31", "K", "V"))
    assert row(cb.columns(later, rounds=None), later, "k4")["r_a3_ufc_bouts_24m"] == 3


def test_a_debutant_reads_nan_never_zero():
    a = archive(*A2_BOUTS)
    w = row(cb.columns(a, rounds=None), a, "k3")      # W is blue and debuts
    for name in cb.A1_COLUMNS + ("a2_ko_losses_18m", "a2_kd_suffered_18m",
                                 "a2_days_since_ko_loss", "a2_ko_loss_known",
                                 "a4_late_ratio", "a4_late_bouts"):
        assert np.isnan(w[f"b_{name}"]), name


# Late-round output: P has two bouts that reached round 3.
A4_BOUTS = [
    bout("p1", "2021-01-01", "P", "Q", r_sig=25, b_sig=15),
    bout("p2", "2021-05-01", "S", "P", winner="P", method="KO/TKO", match_time=150,
         r_sig=3, b_sig=50),
    bout("p3", "2021-07-01", "P", "R", finish_round=2, match_time=200, r_sig=90, b_sig=1),
    bout("p4", "2021-09-01", "P", "T", total_rounds=5),
]
A4_ROUNDS = pd.DataFrame([
    {"fight_id": "p1", "round_no": 1, "r_sig_landed": 10, "b_sig_landed": 5},
    {"fight_id": "p1", "round_no": 2, "r_sig_landed": 10, "b_sig_landed": 5},
    {"fight_id": "p1", "round_no": 3, "r_sig_landed": 5, "b_sig_landed": 5},
    {"fight_id": "p2", "round_no": 1, "r_sig_landed": 1, "b_sig_landed": 20},
    {"fight_id": "p2", "round_no": 2, "r_sig_landed": 1, "b_sig_landed": 20},
    {"fight_id": "p2", "round_no": 3, "r_sig_landed": 1, "b_sig_landed": 10},
    {"fight_id": "p3", "round_no": 1, "r_sig_landed": 40, "b_sig_landed": 0},
    {"fight_id": "p3", "round_no": 2, "r_sig_landed": 50, "b_sig_landed": 1},
])


def test_a4_is_late_rate_over_early_rate_across_bouts_that_reached_round_3():
    a = archive(*A4_BOUTS)
    p = row(cb.columns(a, rounds=A4_ROUNDS), a, "p4")
    # early: 10+10 and 20+20 in 20 minutes = 3.0 a minute; late: 5 in five
    # minutes and 10 in 2:30 = 15 in 7.5 minutes = 2.0. The two-round bout
    # p3 does not count.
    assert p["r_a4_late_ratio"] == pytest.approx(2.0 / 3.0)
    assert p["r_a4_late_bouts"] == 2


def test_a4_skips_a_bout_whose_rounds_do_not_add_up_or_are_incomplete():
    a = archive(*A4_BOUTS)
    short = A4_ROUNDS[~((A4_ROUNDS["fight_id"] == "p2") & (A4_ROUNDS["round_no"] == 3))]
    p = row(cb.columns(a, rounds=short), a, "p4")
    assert p["r_a4_late_bouts"] == 1
    assert p["r_a4_late_ratio"] == pytest.approx((5 / 5) / (20 / 10))
    wrong = A4_ROUNDS.copy()
    wrong.loc[(wrong["fight_id"] == "p1") & (wrong["round_no"] == 3), "r_sig_landed"] = 6
    p = row(cb.columns(a, rounds=wrong), a, "p4")
    assert p["r_a4_late_bouts"] == 1
    assert p["r_a4_late_ratio"] == pytest.approx((10 / 2.5) / (40 / 10))


def test_a4_without_a_qualifying_bout_is_nan_not_zero():
    a = archive(*A4_BOUTS)
    p = row(cb.columns(a, rounds=None), a, "p4")
    assert p["r_a4_late_bouts"] == 0
    assert np.isnan(p["r_a4_late_ratio"])


def test_a4_ratio_is_clipped():
    a = archive(bout("c1", "2021-01-01", "C", "D", r_sig=61, b_sig=0),
                bout("c2", "2021-06-01", "C", "E"))
    rounds = pd.DataFrame([
        {"fight_id": "c1", "round_no": 1, "r_sig_landed": 1, "b_sig_landed": 0},
        {"fight_id": "c1", "round_no": 2, "r_sig_landed": 0, "b_sig_landed": 0},
        {"fight_id": "c1", "round_no": 3, "r_sig_landed": 60, "b_sig_landed": 0}])
    assert row(cb.columns(a, rounds=rounds), a, "c2")["r_a4_late_ratio"] == cb.LATE_RATIO_CLIP


# --- the model features ----------------------------------------------------

def test_matrix_keeps_nan_beside_a_zero_known_flag():
    a = archive(*A4_BOUTS)
    cols = cb.columns(a, rounds=A4_ROUNDS)
    X = cb.matrix(cols, (a["total_rounds"] == 5).astype(int))
    t = X.loc[a.index[a["fight_id"] == "p4"][0]]
    assert np.isnan(t["a4_late_ratio_diff"])          # T debuts
    assert t["a4_late_ratio_known"] == 0
    assert np.isnan(t["a4_late_ratio_diff_x5rnd"])
    assert list(X.columns) == [f for g in cb.GROUP_FEATURES.values() for f in g]


def test_the_five_round_interaction_is_the_diff_on_five_rounders_only():
    cols = pd.DataFrame({f"{c}_{n}": [np.nan] * 2 for c in cb.CORNERS for n in cb.CORNER_COLUMNS})
    cols["r_a4_late_ratio"] = [1.2, 1.2]
    cols["b_a4_late_ratio"] = [0.9, 0.9]
    X = cb.matrix(cols, [1, 0])
    assert X["a4_late_ratio_diff"].tolist() == pytest.approx([0.3, 0.3])
    assert X["a4_late_ratio_diff_x5rnd"].tolist() == pytest.approx([0.3, 0.0])


def test_exchanging_corners_negates_diffs_and_swaps_corner_columns():
    a = archive(*A1_BOUTS, *A2_BOUTS)
    cols = cb.columns(a, rounds=None)
    X = cb.matrix(cols, np.zeros(len(a)))
    S = cb.matrix(cb.exchange(cols), np.zeros(len(a)))
    for col in X.columns:
        if col.endswith("_diff") or col.endswith("_x5rnd"):
            assert np.allclose(S[col], -X[col], equal_nan=True), col
        elif col.startswith("r_"):
            assert np.allclose(S[col], X["b_" + col[2:]], equal_nan=True), col
        elif not col.startswith("b_"):
            assert np.allclose(S[col], X[col], equal_nan=True), col


def test_contract_frames_are_checked_and_turned_into_features():
    good = pd.DataFrame({"r_bouts": [3.0, np.nan], "b_bouts": [1.0, 2.0],
                         "r_pro_known": [1.0, 0.0], "b_pro_known": [1.0, 1.0]})
    X = cb.contract_matrix(good, "a5")
    # a pair whose name ends in _known is a flag: both corners, no diff
    assert list(X.columns) == ["a5_r_bouts", "a5_b_bouts", "a5_bouts_diff",
                               "a5_r_pro_known", "a5_b_pro_known"]
    assert X["a5_bouts_diff"].iloc[0] == 2.0 and np.isnan(X["a5_bouts_diff"].iloc[1])
    with pytest.raises(ValueError, match="twin"):
        cb.pairs(good.drop(columns=["b_bouts"]))
    with pytest.raises(ValueError, match="prefix"):
        cb.pairs(good.assign(home=1.0))
    with pytest.raises(ValueError, match="numeric"):
        cb.pairs(good.assign(r_tz=["x", "y"], b_tz=[1.0, 2.0]))


def test_nothing_in_the_shipped_path_reads_this_module():
    for name in ("feature_frame.py", "predict_card.py", "live_rows.py", "feature_inventory.py"):
        assert "candidate_features_build" not in (ENGINE / name).read_text(), name


# --- point in time, on the real archive -----------------------------------

@pytest.fixture(scope="module")
def real():
    raw = pd.read_csv(UFC_CSV, low_memory=False)
    rounds = cb.load_rounds()
    return raw, rounds, cb.columns(raw, rounds=rounds)


def _scrambled(rows, rng):
    """The fight's own rows with result and statistics changed beyond use."""
    out = rows.copy()
    out["winner_id"] = np.where(out["winner_id"] == out["r_id"], out["b_id"], out["r_id"])
    out["method"] = "KO/TKO"
    for col in ("r_sig_str_landed", "b_sig_str_landed", "r_td_landed", "b_td_landed",
                "r_kd", "b_kd"):
        out[col] = rng.integers(0, 200, len(out))
    return out


@pytest.mark.parametrize("target", ["2016-06-01", "2024-03-01", "2026-08-08", "last"])
def test_hiding_every_bout_on_or_after_the_date_leaves_the_fights_columns(real, target):
    raw, rounds, full = real
    dates = pd.to_datetime(raw["date"])
    day = dates.max() if target == "last" else dates[dates >= target].min()
    today = dates == day
    rng = np.random.default_rng(0)
    cut = pd.concat([raw[dates < day], _scrambled(raw[today], rng)])
    assert len(cut) < len(raw) or target == "last"
    seen = cb.columns(cut, rounds=rounds)
    idx = raw.index[today]
    a, b = full.loc[idx].to_numpy(float), seen.loc[idx].to_numpy(float)
    assert np.allclose(a, b, rtol=1e-12, atol=1e-12, equal_nan=True), \
        full.columns[~np.isclose(a, b, equal_nan=True).all(axis=0)].tolist()
    assert np.isfinite(a).any()
    # and the check can fail: hiding the year BEFORE the date moves them
    gap = pd.concat([raw[dates < day - pd.Timedelta(days=365)], raw[today]])
    shifted = cb.columns(gap, rounds=rounds).loc[idx].to_numpy(float)
    assert not np.allclose(a, shifted, equal_nan=True)


def test_the_real_columns_have_known_and_unknown_rows(real):
    raw, _, full = real
    debut = full["r_a2_ko_losses_18m"].isna()
    assert 0.05 < debut.mean() < 0.2
    for name in cb.A1_COLUMNS + ("a4_late_ratio", "a2_days_since_ko_loss"):
        assert full.loc[debut, f"r_{name}"].isna().all(), name
    assert (full["r_a3_ufc_bouts_24m"].notna()).all()
    assert (full.loc[debut, "r_a3_ufc_bouts_24m"] == 0).all()
    assert full["r_a1_adj_slpm"].notna().mean() > 0.75
    assert full["r_a4_late_ratio"].between(0, cb.LATE_RATIO_CLIP).sum() == \
        full["r_a4_late_ratio"].notna().sum()
