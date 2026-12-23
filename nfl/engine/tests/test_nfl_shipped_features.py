"""The touchdown model's coach, who-is-out and last-game columns, the
yards models' who-is-out and last-game columns and the rushing model's
own-injury-tag and returning-teammate columns are the ones their
pre-registered tests measured (experiments/redzone_td_test.py,
vacated_usage_test.py, own_injury_test.py, returning_test.py,
last_game_test.py): computed by the experiments' own code on the snapshot,
they must equal the engine's on every row."""

import sys
from pathlib import Path

import numpy as np
import pytest

import nfl_coach as nc
import nfl_data as nd
import nfl_draft_prior as ndp
import nfl_injury_tag as nit
import nfl_last_game as nlg
import nfl_median_map as nmm
import nfl_props as npp
import nfl_returning as nret
import nfl_td as nt
import nfl_vacated as nv

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

import coach_td as ct  # noqa: E402
import draft_prior_test as dpt  # noqa: E402
import last_game_test as lg  # noqa: E402
import median_map_test as mm  # noqa: E402
import own_injury_test as ot  # noqa: E402
import returning_test as rt  # noqa: E402
import vacated_usage_test as vt  # noqa: E402

KEY = ["game_id", "gsis_id"]


@pytest.fixture(scope="module")
def inputs(games):
    lines = nt.load_lines()
    return games, lines, nt.build_with_state(games, lines)


@pytest.fixture(scope="module")
def experiments(inputs):
    games, lines, _ = inputs
    _, _, approach, players = ct.load_inputs()
    base = nt.build_base(games, lines)
    listed, _ = vt.vacated(games, lines, vt.out_lists(nd.load_injuries()))
    coach = ct.build(games, lines, approach, players, ct.CHOSEN, base=base)
    return vt.add_vacated(coach, listed, "td"), listed


def _equal(a, b, cols):
    m = a[KEY + cols].merge(b[KEY + cols], on=KEY, suffixes=("", "_x"), validate="one_to_one")
    assert len(m) == len(a) == len(b)
    for c in cols:
        gap = np.nanmax(np.abs(m[c].to_numpy(float) - m[c + "_x"].to_numpy(float)))
        assert gap <= 1e-12, (c, gap)


def test_the_parameters_and_columns_are_the_tested_ones():
    assert nc.CHOSEN.half_life == ct.CHOSEN.half_life
    assert nc.CHOSEN.offseason_keep == ct.CHOSEN.offseason_keep
    assert nc.CHOSEN.prior_games == ct.CHOSEN.prior_games
    assert nc.CHOSEN.league_half_life == ct.CHOSEN.league_half_life
    assert nc.COACH_FEATURES == ct.COACH_FEATURES
    assert nv.VAC_TD == vt.VAC_TD and nv.VAC_YARDS == vt.VAC_YARDS
    assert nv.OUT_STATUSES == vt.OUT_STATUSES and nv.TEAM_CODES == vt.TEAM_CODES
    assert nv.MIN_DENOM == vt.MIN_DENOM
    assert nt.FEATURES == ct.FEATURE_SETS["coach"] + vt.VAC_TD + lg.LAST + dpt.DRAFT
    assert ndp.DRAFT == dpt.DRAFT and ndp.UNDRAFTED == dpt.UNDRAFTED and ndp.MAX_YEARS == dpt.MAX_YEARS
    assert npp.ridge_columns("rush") == npp.RIDGE_FEATURES + vt.VAC_YARDS + ot.OWN + rt.RET_YARDS + lg.LAST
    assert nret.RET_YARDS == rt.RET_YARDS and nret.KEEP == rt.KEEP and nret.OUT_STATUSES == rt.OUT_STATUSES
    assert npp.ridge_columns("rec") == npp.RIDGE_FEATURES + vt.VAC_YARDS + lg.LAST
    assert nlg.LAST == lg.LAST and nlg.PARTIAL == lg.PARTIAL
    assert nit.OWN == ot.OWN and nit.SEVERITY == ot.SEVERITY and nit.DNP == ot.DNP and nit.LP == ot.LP
    assert npp.ridge_columns("pass") == npp.RIDGE_FEATURES


def test_the_touchdown_frame_is_the_tests_frame(inputs, experiments):
    frame, _ = inputs[2]
    _equal(frame, experiments[0], nc.COACH_FEATURES + nv.VAC_TD)


def test_the_out_lists_are_the_tests(inputs, experiments):
    _, state = inputs[2]
    a = state["listed"].sort_values(["game_id", "team", "gsis_id"]).reset_index(drop=True)
    b = experiments[1].sort_values(["game_id", "team", "gsis_id"]).reset_index(drop=True)
    assert len(a) == len(b) > 5000
    assert (a[["game_id", "team", "gsis_id", "position", "k"]].to_numpy()
            == b[["game_id", "team", "gsis_id", "position", "k"]].to_numpy()).all()
    assert np.array_equal(a[["car", "tgt"]].to_numpy(float), b[["car", "tgt"]].to_numpy(float))


def test_the_yards_frame_is_the_tests_frame(inputs, experiments):
    games, _, (_, state) = inputs
    pf = npp.build(games, npp.load_lines(), listed=state["listed"])
    bare = npp.build(games, npp.load_lines(), listed=state["listed"].iloc[0:0]).drop(columns=nv.VAC_YARDS)
    want = vt.add_vacated(bare, experiments[1], "yards")
    _equal(pf, want, nv.VAC_YARDS)


def test_the_rushing_models_own_tag_is_the_tests(inputs):
    """B1-08: the own-injury-tag columns the rushing ridge reads are
    own_injury_test's, row for row."""
    games, _, (_, state) = inputs
    pf = npp.build(games, npp.load_lines(), listed=state["listed"])
    want = ot.add_own(pf.drop(columns=nit.OWN), ot.report_lines(nd.load_injuries()))
    _equal(pf, want, nit.OWN)
    assert pf["inj_q"].sum() > 1000


def test_the_rushing_models_returning_teammates_are_the_tests(inputs):
    """B1-06: the returning-teammate columns the rushing ridge reads are
    returning_test's, row for row."""
    games, lines, (_, state) = inputs
    pf = npp.build(games, npp.load_lines(), listed=state["listed"])
    ret = rt.returning(games, lines, nd.load_injuries())
    want = rt.add_returning(pf.drop(columns=nret.RET_YARDS), ret, "yards")
    _equal(pf, want, nret.RET_YARDS)
    assert (pf["ret_car"] > 0).sum() > 1000


def test_the_last_game_columns_are_the_tests(inputs):
    """B1-09: the last-game columns the touchdown, rushing and receiving
    models read are last_game_test's, row for row."""
    games, lines, (frame, state) = inputs
    table = lg.last_games(games, lines, frame)
    _equal(frame, lg.add_last(frame.drop(columns=nlg.LAST), table), nlg.LAST)
    pf = npp.build(games, npp.load_lines(), listed=state["listed"], last=state["last_table"])
    _equal(pf, lg.add_last(pf.drop(columns=nlg.LAST), table), nlg.LAST)
    assert (frame["partial_last"] == 1).sum() > 5000


def test_the_receiving_median_map_is_the_tests(inputs):
    """B1-11: the receiving projections' walk-forward median map is
    median_map_test's, row for row; rushing and passing are not mapped."""
    assert nmm.MAPPED == ("rec",) and nmm.BINS == mm.BINS and nmm.FIRST == mm.FIRST and nmm.FROM == mm.SPAN[0]
    games, lines, (_, state) = inputs
    pf = npp.build(games, npp.load_lines(), listed=state["listed"], last=state["last_table"])
    p = npp.walk_forward(pf, kinds=("ridge",), stats=("rec", "rush"))
    want, _ = mm.mapped(pf, "rec", p["rec_ridge"])
    got = p["rec_median"]
    assert (got.notna() == want.notna()).all() and got.notna().sum() > 40000
    assert np.nanmax(np.abs(got - want)) <= 1e-9
    assert "rush_median" not in p


def test_the_draft_columns_are_the_tests(inputs):
    """B1-16: the touchdown model's draft columns are draft_prior_test's,
    row for row."""
    frame, _ = inputs[2]
    _equal(frame, dpt.add_draft(frame.drop(columns=ndp.DRAFT), nd.load_draft()), ndp.DRAFT)
    assert (frame["dp_fade"] == 1).sum() > 1000
