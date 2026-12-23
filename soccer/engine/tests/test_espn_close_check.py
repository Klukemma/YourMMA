"""E1-02's registered check, on made-up snapshots (its real result is its own
file): which reads qualify and the rule."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import espn_close_check as ecc  # noqa: E402


def _row(**kw):
    r = {"source": "espn", "league": "E2", "season": 2026, "home": "A", "away": "B", "status": "scheduled",
         "time_confirmed": True, "kickoff_utc": "2027-01-09T15:00:00Z", "uk_date": "2027-01-09",
         "request": "espn:E2:20270109", "seen_at": "2027-01-08T09:00:00Z"}
    r.update(kw)
    return r


def _snap(rows, answered="2027-01-09T08:00:00Z"):
    return {"rows": rows, "requests": {"espn:E2:20270109": answered}}


def test_a_read_qualifies_only_on_the_day_unchanged_before_the_close_and_espn_only():
    key = ("E2", "A", "B", "2027-01-09")
    assert [r[0] for r in ecc.qualifying_reads(_snap([_row()]))] == [key]
    assert ecc.qualifying_reads(_snap([_row()], answered="2027-01-08T20:00:00Z")) == []        # the day before
    assert ecc.qualifying_reads(_snap([_row(seen_at="2027-01-09T08:00:00Z")])) == []           # first read so
    assert ecc.qualifying_reads(_snap([_row()], answered="2027-01-09T14:30:00Z")) == []        # after K - 60
    assert ecc.qualifying_reads(_snap([_row(time_confirmed=False)])) == []
    assert ecc.qualifying_reads(_snap([_row(status="postponed")])) == []
    fd = dict(_row(), source="fixturedownload")
    assert ecc.qualifying_reads(_snap([_row(), fd])) == []                                    # not ESPN-only


def test_the_rule_needs_300_none_early_and_under_half_a_percent_changed():
    k = pd.Timestamp("2027-01-09T15:00:00Z")
    a = pd.Timestamp("2027-01-09T08:00:00Z")
    reads = {("E2", f"H{i}", "B", "2027-01-09"): [(a, k)] for i in range(400)}
    real = {key: k for key in reads}
    assert ecc.judge(reads, real)["verdict"] == "PASS"
    assert ecc.judge(dict(list(reads.items())[:299]), real)["verdict"] == "FAIL"              # too few
    early = dict(real, **{("E2", "H0", "B", "2027-01-09"): k - pd.Timedelta(hours=2)})
    out = ecc.judge(reads, early)
    assert out["verdict"] == "FAIL" and out["early"] == 1 and out["changed"] == 1
    later = dict(real, **{("E2", f"H{i}", "B", "2027-01-09"): k + pd.Timedelta(hours=1) for i in range(2)})
    out = ecc.judge(reads, later)
    assert out["early"] == 0 and out["changed"] == 2 and out["verdict"] == "FAIL"             # 0.5%: not under
    gone = {key: v for key, v in real.items() if key[1] != "H5"}
    assert ecc.judge(reads, gone)["no_real_kickoff"] == 1


def test_the_plan_says_what_it_can_detect():
    assert "Smallest detectable effect" in ecc.plan_text()
