"""The touchdown model's coach and who-is-out columns, and the yards models'
who-is-out columns, are the ones their pre-registered tests measured
(experiments/redzone_td_test.py, vacated_usage_test.py): computed by the
experiments' own code on the snapshot, they must equal the engine's on
every row."""

import sys
from pathlib import Path

import numpy as np
import pytest

import nfl_coach as nc
import nfl_data as nd
import nfl_props as npp
import nfl_td as nt
import nfl_vacated as nv

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

import coach_td as ct  # noqa: E402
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
    assert nt.FEATURES == ct.FEATURE_SETS["coach"] + vt.VAC_TD
    assert npp.ridge_columns("rush") == npp.RIDGE_FEATURES + vt.VAC_YARDS
    assert npp.ridge_columns("rec") == npp.RIDGE_FEATURES + vt.VAC_YARDS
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
