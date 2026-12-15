"""experiments/stats_backfill.py: the pre-registered ship test for the
statistics backfill.

The plan is hashed and the hash registered before the first run, so these
check that the plan has not moved. The replay is run on the archive's first
six years with stand-in models, which shows what it compares without the
cost of fitting: only the blanked block moves, and within it only the bouts
that read an earlier bout of that block.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ENGINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENGINE))

from experiments import stats_backfill as sb  # noqa: E402

FIXTURE = ENGINE / "tests" / "fixtures" / "archive_through_2006.csv"


def test_the_registered_plan_is_the_plan_in_the_docstring():
    registered = json.loads(sb.PLAN_FILE.read_text())
    assert registered["sha256"] == sb.plan_sha256()
    text = " ".join(sb.plan_text().split())
    for rule in ("mean of d is <= 0 AND the upper 95% bound is <= +0.010",
                 "4,000 draws", "+0.0008 [-0.0138, +0.0152] on 119 fights",
                 "2023, 2024, 2025 and 2026", sb.ARCHIVE_SHA256):
        assert rule in text, rule
    assert (sb.DRAWS, sb.ALPHA, sb.MARGIN, sb.MIN_AFFECTED) == (4000, 0.05, 0.010, 500)
    assert sb.BLOCKS == (2023, 2024, 2025, 2026)


def test_check_plan_registers_once_and_refuses_a_changed_plan(tmp_path):
    sidecar = tmp_path / "plan.sha256"
    first = sb.check_plan(sidecar)
    assert first["sha256"] == sb.plan_sha256()
    assert sb.check_plan(sidecar)["sha256"] == first["sha256"]
    moved = sb.__doc__.replace("+0.010", "+0.020", 1)
    assert sb.plan_text(moved) != sb.plan_text()
    with pytest.raises(SystemExit):
        sb.check_plan(sidecar, doc=moved)
    annotated = sb.__doc__ + "\n  * a later note\n"
    assert sb.check_plan(sidecar, doc=annotated)["sha256"] == first["sha256"]


def test_the_blanked_columns_are_the_72_a_provisional_row_lacks():
    cols = sb.blanked_columns()
    assert len(cols) == len(set(cols)) == 72
    for c in "rb":
        for name in ("kd", "sig_str_landed", "total_str_atmpted", "td_atmpted", "ctrl",
                     "ground_landed", "dist_atmpted", "td_acc", "landed_head_per"):
            assert f"{c}_{name}" in cols
    for keep in ("r_mu_pre", "winner", "method", "r_wins", "r_reach", "r_splm", "referee"):
        assert keep not in cols


def test_the_archive_check_refuses_other_bytes(tmp_path):
    other = tmp_path / "archive.csv"
    other.write_text("fight_id,date\nx,2020-01-01\n")
    with pytest.raises(SystemExit):
        sb.load_archive(other)


def test_the_verdict_is_the_registered_rule():
    def primary(mean, high):
        return {"delta": {"log_loss": {"mean": mean, "event_high": high}}}
    assert sb.verdict(primary(-0.002, 0.004), 900) == "SHIP"
    assert sb.verdict(primary(0.0, 0.010), 900) == "SHIP"
    assert sb.verdict(primary(0.0001, 0.004), 900) == "DO NOT SHIP"
    assert sb.verdict(primary(-0.002, 0.0101), 900) == "DO NOT SHIP"
    assert sb.verdict(primary(-0.002, 0.004), 499) == "INCONCLUSIVE"


def test_the_replay_moves_only_the_blanked_blocks_later_bouts():
    raw = pd.read_csv(FIXTURE, low_memory=False)
    seen = {}

    def fit(X, y, dates):
        seen.setdefault("train_last", []).append(pd.to_datetime(pd.Series(dates)).max())
        return {"w": np.linspace(-1, 1, X.shape[1])}

    def predict(models, X):
        z = np.nan_to_num(np.asarray(X, float)) @ models["w"] / X.shape[1]
        p = 1 / (1 + np.exp(-z))
        return p, p

    rows, blocks = sb.replay(raw, blocks=(2006,), verbose=False, fit=fit, predict=predict)
    assert seen["train_last"][0] < pd.Timestamp("2006-01-01")
    assert (rows["block"] == 2006).all() and len(rows) == blocks[2006]["fights"]
    assert blocks[2006]["moved_outside_block"] == 0
    hit = rows[rows["affected"]]
    assert 0 < len(hit) < len(rows)
    # a bout moves only if one of its fighters had an earlier bout that year
    assert hit["structural"].all()
    assert not np.allclose(hit["p_intact"], hit["p_blanked"])
    still = rows[~rows["affected"]]
    np.testing.assert_allclose(still["p_intact"], still["p_blanked"])


def test_the_reported_verdict_follows_from_its_own_numbers():
    if not sb.OUT.exists():
        pytest.skip("the replay has not been run")
    r = json.loads(sb.OUT.read_text())
    assert r["plan_sha256"] == json.loads(sb.PLAN_FILE.read_text())["sha256"]
    assert r["archive_sha256"] == sb.ARCHIVE_SHA256
    assert r["draws"] == 4000 and r["margin"] == 0.010
    ll = r["primary"]["delta"]["log_loss"]
    assert r["affected"] == r["primary"]["n"] == sum(b["affected"] for b in r["blocks"].values())
    assert r["verdict"] == sb.verdict(r["primary"], r["affected"])
