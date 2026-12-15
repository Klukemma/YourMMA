"""sync_greco: per-fight statistics from Greco1899/scrape_ufc_stats.

The source tables here are written out by hand in the source's own layout
(EVENT, BOUT, 'Round 1', '7 of 13', '1:05'), so every rule is checked on
rows whose answer is known: a renamed event's copies are dropped, a full row
keeps the provisional row's ratings and result and takes the real corners,
a fighter who does not resolve or a row that breaks an invariant stays
provisional with its reason, gate (a) writes nothing when the source does
not reproduce the archive, and the Wikipedia and Kaggle syncs around it
neither duplicate a full row nor lose one.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ENGINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENGINE))

import pending_rows  # noqa: E402
import sync_greco as sg  # noqa: E402
import sync_kaggle  # noqa: E402
import sync_wiki as sw  # noqa: E402

ARCHIVE = ENGINE / "data" / "UFC_with_mmr_rebuilt_dedup.csv"
WORKFLOW = ENGINE.parent / ".github" / "workflows" / "update-dataset.yml"
COLUMNS = list(pd.read_csv(ARCHIVE, nrows=0).columns)
SHA = "0" * 40


# --- a source in the source's own layout --------------------------------------

def _of(pair):
    return f"{pair[0]} of {pair[1]}"


def round_row(event, bout, rnd, fighter, *, head=(5, 10), body=(2, 3), leg=(1, 2),
              dist=(6, 11), clinch=(1, 2), ground=(1, 2), total=(12, 20), td=(1, 2),
              kd=0, sub=0, ctrl="1:00"):
    sig = (head[0] + body[0] + leg[0], head[1] + body[1] + leg[1])
    return {"EVENT": event, "BOUT": bout, "ROUND": f"Round {rnd}", "FIGHTER": fighter,
            "KD": str(kd), "SIG.STR.": _of(sig), "SIG.STR. %": "50%", "TOTAL STR.": _of(total),
            "TD": _of(td), "TD %": "50%", "SUB.ATT": str(sub), "REV.": "0", "CTRL": ctrl,
            "HEAD": _of(head), "BODY": _of(body), "LEG": _of(leg), "DISTANCE": _of(dist),
            "CLINCH": _of(clinch), "GROUND": _of(ground)}


FIGHTERS = {  # name: UFCStats id (the archive's id for a veteran)
    "Alpha Vet": "a000000000000001", "Beta Vet": "b000000000000002",
    "Gamma Vet": "c000000000000003", "Delta Vet": "d000000000000004",
    "Epsilon Vet": "e000000000000005", "Zeta Debut": "f000000000000006",
    "Other Person": "f000000000000007", "Eta Vet": "a000000000000008",
    "Theta Vet": "a000000000000009",
}

EVENTS = [("UFC 899: Alpha vs. Beta", "8999999999999999", "August 01, 2026"),
          ("UFC 900: Beta vs. Alpha", "9000000000000000", "September 05, 2026"),
          ("UFC 777: Gamma vs. Delta", "7777777777777777", "October 15, 2025")]

# (event, red, blue, outcome, method, round, time, fight id)
BOUTS = [
    ("UFC 899: Alpha vs. Beta", "Alpha Vet", "Beta Vet", "W/L", "KO/TKO", "1", "1:30",
     "1000000000000001"),
    ("UFC 900: Beta vs. Alpha", "Alpha Vet", "Beta Vet", "W/L", "KO/TKO", "1", "1:30",
     "2000000000000001"),
    ("UFC 900: Beta vs. Alpha", "Gamma Vet", "Other Person", "W/L", "KO/TKO", "1", "2:00",
     "2000000000000002"),
    ("UFC 900: Beta vs. Alpha", "Epsilon Vet", "Zeta Debut", "L/W", "Submission", "2", "1:00",
     "2000000000000003"),
    ("UFC 900: Beta vs. Alpha", "Eta Vet", "Theta Vet", "W/L", "Decision - Split", "3", "5:00",
     "2000000000000004"),
    ("UFC 900: Beta vs. Alpha", "Delta Vet", "Zeta Debut", "W/L", "KO/TKO", "1", "0:30",
     "2000000000000005"),
    ("UFC 777: Gamma vs. Delta", "Gamma Vet", "Delta Vet", "W/L", "Decision - Unanimous", "3",
     "5:00", "3000000000000001"),
]


def write_source(directory, *, ctrl_overflow=None, renamed_copy=True):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"EVENT": e, "URL": f"http://ufcstats.com/event-details/{i}", "DATE": d,
                   "LOCATION": "Las Vegas, Nevada, USA"} for e, i, d in EVENTS]
                 ).to_csv(directory / sg.FILES["events"], index=False)
    results, stats = [], []
    for event, red, blue, outcome, method, rnd, time, fid in BOUTS:
        bout = f"{red} vs. {blue}"
        results.append({"EVENT": event, "BOUT": bout, "OUTCOME": outcome,
                        "WEIGHTCLASS": "Lightweight Bout", "METHOD": method, "ROUND": rnd,
                        "TIME": time, "TIME FORMAT": "3 Rnd (5-5-5)", "REFEREE": "Herb Dean",
                        "DETAILS": "", "URL": f"http://ufcstats.com/fight-details/{fid}"})
        for n in range(1, int(rnd) + 1):
            ctrl = "4:59" if (ctrl_overflow == fid and n == int(rnd)) else "0:10"
            stats.append(round_row(event, bout, n, red, ctrl=ctrl))
            stats.append(round_row(event, bout, n, blue, head=(3, 9), dist=(4, 10),
                                   ctrl="0:05"))
    if renamed_copy:
        # The scraper's copy of a card filed again under its old name.
        old = "UFC Fight Night: Old Name"
        results += [dict(r, EVENT=old) for r in results if r["EVENT"].startswith("UFC 900")]
        stats += [dict(s, EVENT=old) for s in stats if s["EVENT"].startswith("UFC 900")]
    pd.DataFrame(results).to_csv(directory / sg.FILES["results"], index=False)
    pd.DataFrame(stats).to_csv(directory / sg.FILES["stats"], index=False)
    pd.DataFrame([{"FIRST": n.split()[0], "LAST": n.split()[1], "NICKNAME": "",
                   "URL": f"http://ufcstats.com/fighter-details/{i}"} for n, i in FIGHTERS.items()]
                 ).to_csv(directory / sg.FILES["fighters"], index=False)
    return directory


def source(tmp_path, **kw):
    tables, _ = sg.clean(sg.load(write_source(tmp_path / "src", **kw)))
    return sg.source_bouts(tables)


# --- an archive around it ------------------------------------------------------

def row(**values):
    out = dict.fromkeys(COLUMNS, np.nan)
    out.update({"division": "lightweight", "title_fight": 0, "total_rounds": 3.0,
                "event_name": "event", "location": "somewhere"})
    for c in "rb":
        out.update({f"{c}_mu_pre": 25.0, f"{c}_sigma_pre": 5.0, f"{c}_mmr_pre": 10.0,
                    f"{c}_wins": 5.0, f"{c}_losses": 1.0, f"{c}_draws": 0.0})
    out.update(values)
    return out


def with_stats(values, src_row):
    for col in sg.STAT_COLUMNS:
        values[col] = src_row[col]
    return values


def archive(src):
    """Kaggle rows (one with statistics, one whose breakdown never arrived,
    a few veterans' earlier bouts) and the provisional rows of UFC 900."""
    by_id = src.set_index("fight_id")
    k1 = with_stats(row(date="2026-08-01", fight_id="1000000000000001", event_id="8999999999999999",
                        r_name="Alpha Vet", r_id=FIGHTERS["Alpha Vet"], b_name="Beta Vet",
                        b_id=FIGHTERS["Beta Vet"], winner="Alpha Vet", winner_id=FIGHTERS["Alpha Vet"],
                        method="KO/TKO", finish_round=1, match_time_sec=90.0),
                    by_id.loc["1000000000000001"])
    k2 = row(date="2025-10-15", fight_id="3000000000000001", event_id="7777777777777777",
             r_name="Gamma Vet", r_id=FIGHTERS["Gamma Vet"], b_name="Delta Vet",
             b_id=FIGHTERS["Delta Vet"], winner="Gamma Vet", winner_id=FIGHTERS["Gamma Vet"],
             method="U-DEC", finish_round=3, match_time_sec=900.0)
    blank_source = by_id.loc["3000000000000001"]
    for c in "rb":   # what the 145 rows hold: some counts, an attempts figure off by a bit
        for col in ("kd", "sig_str_landed", "td_landed", "ctrl", "sub_att"):
            k2[f"{c}_{col}"] = blank_source[f"{c}_{col}"]
        k2[f"{c}_sig_str_atmpted"] = blank_source[f"{c}_sig_str_atmpted"] + 0.75
    earlier = [row(date="2024-01-01", fight_id=f"40000000000000{i:02d}", r_name=a, r_id=FIGHTERS[a],
                   b_name=b, b_id=FIGHTERS[b], winner=a, winner_id=FIGHTERS[a], method="KO/TKO",
                   finish_round=1, match_time_sec=60.0, r_total_str_landed=1.0)
               for i, (a, b) in enumerate([("Epsilon Vet", "Eta Vet"), ("Theta Vet", "Gamma Vet"),
                                           ("Delta Vet", "Alpha Vet")])]
    w = "wiki_"
    prov = [
        # corners by rating: the source's red is this row's blue
        row(date="2026-09-05", fight_id=w + "p1", event_id=w + "e", r_name="Beta Vet",
            r_id=FIGHTERS["Beta Vet"], b_name="Alpha Vet", b_id=FIGHTERS["Alpha Vet"],
            winner="Alpha Vet", winner_id=FIGHTERS["Alpha Vet"], method="KO/TKO",
            finish_round=1, match_time_sec=90.0, r_mu_pre=30.0, b_mu_pre=28.0),
        # Wikipedia's opponent is not the source's
        row(date="2026-09-05", fight_id=w + "p2", event_id=w + "e", r_name="Gamma Vet",
            r_id=FIGHTERS["Gamma Vet"], b_name="New Comer", b_id=sw.debut_id("New Comer"),
            winner="Gamma Vet", winner_id=FIGHTERS["Gamma Vet"], method="KO/TKO",
            finish_round=1, match_time_sec=120.0),
        # a local date, the day after the American one; a debutant by name
        row(date="2026-09-06", fight_id=w + "p3", event_id=w + "e", r_name="Zeta Debut",
            r_id=sw.debut_id("Zeta Debut"), b_name="Epsilon Vet", b_id=FIGHTERS["Epsilon Vet"],
            winner="Zeta Debut", winner_id=sw.debut_id("Zeta Debut"), method="Submission",
            finish_round=2, match_time_sec=60.0),
        # the result differs: Wikipedia says unanimous, the source split
        row(date="2026-09-05", fight_id=w + "p4", event_id=w + "e", r_name="Eta Vet",
            r_id=FIGHTERS["Eta Vet"], b_name="Theta Vet", b_id=FIGHTERS["Theta Vet"],
            winner="Eta Vet", winner_id=FIGHTERS["Eta Vet"], method="Decision - Unanimous",
            finish_round=3, match_time_sec=300.0),
        row(date="2026-09-05", fight_id=w + "p5", event_id=w + "e", r_name="Delta Vet",
            r_id=FIGHTERS["Delta Vet"], b_name="Zeta Debut", b_id=sw.debut_id("Zeta Debut"),
            winner="Delta Vet", winner_id=FIGHTERS["Delta Vet"], method="KO/TKO",
            finish_round=1, match_time_sec=30.0),
    ]
    frame = pd.DataFrame(earlier + [k2, k1] + prov, columns=COLUMNS)
    frame["title_fight"] = frame["title_fight"].astype(int)
    frame["finish_round"] = frame["finish_round"].astype(int)
    for col in pending_rows.TEXT_COLUMNS:
        frame[col] = frame[col].astype(str)
    return frame


@pytest.fixture
def world(tmp_path):
    src = source(tmp_path)
    return src, archive(src)


def run(src, arch, **kw):
    return sg.run(arch, src, sha=SHA, min_bouts=1, **kw)


# --- reading the source --------------------------------------------------------

def test_a_renamed_events_copies_are_dropped_not_summed(tmp_path):
    tables, report = sg.clean(sg.load(write_source(tmp_path / "src")))
    assert report["renamed_events"] == ["UFC Fight Night: Old Name"]
    assert report["round_rows_under_renamed_events"] == 2 + 2 + 4 + 6 + 2
    assert report["result_rows_under_renamed_events"] == 5
    bouts = sg.source_bouts(tables)
    assert bouts["fight_id"].is_unique and len(bouts) == len(BOUTS)
    one = bouts.set_index("fight_id").loc["2000000000000001"]
    # one round of 8 of 15 significant strikes: counted once, not twice
    assert (one["r_sig_str_landed"], one["r_sig_str_atmpted"]) == (8.0, 15.0)


def test_source_rows_in_the_archive_columns(world):
    src, _ = world
    b = src.set_index("fight_id").loc["2000000000000003"]
    assert (b["r_name"], b["b_name"]) == ("Epsilon Vet", "Zeta Debut")
    assert b["winner"] == "Zeta Debut"                      # L/W: the blue corner won
    assert b["event_id"] == "9000000000000000" and b["date"] == pd.Timestamp("2026-09-05")
    assert (b["finish_round"], b["match_time_sec"], b["total_rounds"]) == (2, 60.0, 3.0)
    assert b["r_ctrl"] == 20.0 and b["b_ctrl"] == 10.0       # two rounds of 0:10 / 0:05
    assert b["r_head_landed"] == 10.0 and b["b_head_landed"] == 6.0
    assert b["r_td_acc"] == 50.0 and b["r_landed_head_per"] == pytest.approx(62.5)
    assert b["_r_rounds"] == (1, 2) and b["_r_ufcstats"] == (FIGHTERS["Epsilon Vet"],)


def test_a_missing_round_count_is_missing_in_the_total(tmp_path):
    directory = write_source(tmp_path / "src")
    stats = pd.read_csv(directory / sg.FILES["stats"], dtype=str)
    first = stats.index[(stats["BOUT"] == "Eta Vet vs. Theta Vet") & (stats["ROUND"] == "Round 2")
                        & (stats["FIGHTER"] == "Eta Vet")][0]
    stats.loc[first, "TD"] = "--"
    stats.to_csv(directory / sg.FILES["stats"], index=False)
    b = sg.source_bouts(sg.clean(sg.load(directory))[0]).set_index("fight_id")
    assert np.isnan(b.loc["2000000000000004", "r_td_landed"])
    assert b.loc["2000000000000004", "b_td_landed"] == 3.0


# --- gate (b) -------------------------------------------------------------------

def test_the_invariants_pass_a_sound_row_and_name_each_fault(world):
    src, _ = world
    good = src.set_index("fight_id").loc["2000000000000004"].copy()
    assert sg.invariant_failures(good, {"r": good["_r_rounds"], "b": good["_b_rounds"]}) == []
    bad = good.copy()
    bad["r_ctrl"], bad["b_ctrl"] = 800.0, 200.0
    assert any("control" in f for f in sg.invariant_failures(bad))
    bad = good.copy()
    bad["r_leg_landed"] += 1
    assert any("head+body+leg" in f for f in sg.invariant_failures(bad))
    bad = good.copy()
    bad["b_td_landed"] = bad["b_td_atmpted"] + 1
    assert any("td landed" in f for f in sg.invariant_failures(bad))
    assert any("rounds" in f for f in sg.invariant_failures(good, {"r": (1, 2), "b": (1, 2, 3)}))
    bad = good.copy()
    bad["r_kd"] = np.nan
    assert any("no value" in f for f in sg.invariant_failures(bad))


def test_results_are_compared_by_fighter_not_by_corner(world):
    src, arch = world
    g = src.set_index("fight_id").loc["2000000000000001"]
    p1 = arch[arch["fight_id"] == "wiki_p1"].iloc[0]
    assert sg.result_mismatches(p1, g, swapped=True) == []
    assert sg.result_mismatches(p1, g, swapped=False)[0].startswith("winner")
    other = p1.copy()
    other["match_time_sec"] = 91.0
    assert sg.result_mismatches(other, g, swapped=True) == ["match_time_sec: 91.0 against 90.0"]


# --- one run -----------------------------------------------------------------------

def test_gate_a_passes_on_a_source_that_reproduces_the_archive(world):
    src, arch = world
    out, manifest, report = run(src, arch)
    assert report["gate_a"]["passed"] and report["gate_a"]["recent"]["rate"] == 1.0
    assert out is not None


def test_gate_a_failing_writes_nothing(world):
    src, arch = world
    src = src.copy()
    src.loc[src["fight_id"] == "1000000000000001", "r_total_str_landed"] += 1
    out, manifest, report = run(src, arch)
    assert out is None and not report["gate_a"]["passed"]
    assert report["gate_a"]["recent"]["mismatched_columns"] == {"r_total_str_landed": 1}
    assert manifest["full_rows"] == {}


def test_a_full_row_takes_the_provisional_rows_place(world):
    src, arch = world
    out, manifest, report = run(src, arch)
    assert len(out) == len(arch)
    p1 = arch.index[arch["fight_id"] == "wiki_p1"][0]
    full = out.loc[p1]
    # the archive's id scheme, the real corners, the provisional row's result
    assert full["fight_id"] == "2000000000000001" and full["event_id"] == "9000000000000000"
    assert (full["r_name"], full["b_name"]) == ("Alpha Vet", "Beta Vet")
    assert full["winner"] == "Alpha Vet" and full["winner_id"] == FIGHTERS["Alpha Vet"]
    # each fighter keeps the rating the bout was rated with
    assert (full["r_mu_pre"], full["b_mu_pre"]) == (28.0, 30.0)
    assert full["date"] == "2026-09-05" and full["referee"] == "Herb Dean"
    g = src.set_index("fight_id").loc["2000000000000001"]
    for col in sg.STAT_COLUMNS:
        assert full[col] == g[col] or (pd.isna(full[col]) and pd.isna(g[col])), col
    assert manifest["full_rows"]["2000000000000001"] == {"commit": SHA, "replaces": "wiki_p1"}
    # the debutant on a local date resolves by name, and keeps the id every
    # other row of theirs holds
    p3 = out.loc[arch.index[arch["fight_id"] == "wiki_p3"][0]]
    assert p3["fight_id"] == "2000000000000003"
    assert (p3["r_name"], p3["b_name"]) == ("Epsilon Vet", "Zeta Debut")
    assert p3["b_id"] == sw.debut_id("Zeta Debut") and p3["date"] == "2026-09-06"
    assert report["provisional"]["filled"] == 3 and report["provisional"]["corners_swapped"] == 2


def test_a_fighter_who_does_not_resolve_or_a_failed_check_stays_provisional(tmp_path):
    src = source(tmp_path, ctrl_overflow="2000000000000005")
    arch = archive(src)
    out, _, report = run(src, arch)
    left = {r["fight_id"]: r["reason"] for r in report["provisional"]["left_rows"]}
    assert set(left) == {"wiki_p2", "wiki_p4", "wiki_p5"}
    assert "New Comer does not resolve to its Other Person" in left["wiki_p2"]
    assert left["wiki_p4"].startswith("method: 'Decision - Unanimous' against 'Decision - Split'")
    assert "control" in left["wiki_p5"]
    for fid in left:
        i = arch.index[arch["fight_id"] == fid][0]
        pd.testing.assert_series_equal(out.loc[i], arch.loc[i])
    # paired and refused is not unclaimed: only the bout no row took
    assert report["provisional"]["source_bouts_unclaimed"] == [
        "2026-09-05 Gamma Vet vs. Other Person"]


def test_blank_kaggle_rows_are_filled_and_nothing_present_moves(world):
    src, arch = world
    out, manifest, report = run(src, arch)
    i = arch.index[arch["fight_id"] == "3000000000000001"][0]
    g = src.set_index("fight_id").loc["3000000000000001"]
    assert out.loc[i, "r_total_str_landed"] == g["r_total_str_landed"]
    assert out.loc[i, "b_ground_atmpted"] == g["b_ground_atmpted"]
    assert out.loc[i, "r_td_atmpted"] == g["r_td_atmpted"]
    # a value already there is never overwritten, even where the source differs
    assert out.loc[i, "r_sig_str_atmpted"] == arch.loc[i, "r_sig_str_atmpted"] != g["r_sig_str_atmpted"]
    for col in sync_kaggle.PROTECTED_FROM_REPAIR:
        if col in arch.columns:
            assert out.loc[i, col] == arch.loc[i, col] or pd.isna(arch.loc[i, col])
    assert report["repair"]["repaired"] == 1 and report["repair"]["sig_attempts_reconstructed"] == 2
    assert manifest["repaired_rows"] == {"3000000000000001": {"commit": SHA}}


def test_a_blank_row_the_source_records_differently_stays_blank(world):
    src, arch = world
    i = arch.index[arch["fight_id"] == "3000000000000001"][0]
    arch.loc[i, "r_sig_str_landed"] += 1
    out, _, report = run(src, arch)
    assert np.isnan(out.loc[i, "r_total_str_landed"])
    assert "r_sig_str_landed" in report["repair"]["reverted"][0]["reason"]


def test_a_second_run_changes_nothing(world):
    src, arch = world
    first, manifest, _ = run(src, arch)
    second, manifest2, report = run(src, first, manifest=manifest)
    pd.testing.assert_frame_equal(first, second)
    assert report["archive"]["full"] == 3 and report["provisional"]["filled"] == 0
    assert manifest2["full_rows"] == manifest["full_rows"]


def test_a_bout_the_archive_already_holds_is_never_written_again(world):
    src, arch = world
    first, manifest, _ = run(src, arch)
    # the same bout once more as a provisional row, a day later: what a card
    # Wikipedia moved would leave if nothing put the full row back in place
    again = arch[arch["fight_id"] == "wiki_p1"].iloc[0].copy()
    again["fight_id"], again["date"] = "wiki_p1_again", "2026-09-06"
    twice = pd.concat([first, again.to_frame().T], ignore_index=True)
    second, _, report = run(src, twice, manifest=manifest)
    assert second["fight_id"].is_unique
    left = {r["fight_id"] for r in report["provisional"]["left_rows"]}
    assert "wiki_p1_again" in left and report["provisional"]["filled"] == 0
    assert report["provisional"]["source_bouts_held"] >= 3


def test_the_newest_source_bouts_failing_gate_b_write_nothing(world, monkeypatch):
    src, arch = world
    monkeypatch.setattr(sg, "RECENT_MIN_RATE", 1.0)
    import sync_kaggle
    monkeypatch.setattr(sync_kaggle, "MIN_ROWS_FOR_SHIFT", 1)
    bad = src.copy()
    bad.loc[bad.index[-1], "r_ctrl"] = 10_000.0      # longer than the bout
    out, _, report = run(bad, arch)
    assert out is None and not report["recent"]["passed"]
    assert report["recent"]["gate_b_failing"]
    out, _, report = run(src, arch)
    assert out is not None and report["recent"]["passed"]


# --- the command line fails soft ------------------------------------------------------

def _cli(tmp_path, arch, *extra):
    path = tmp_path / "archive.csv"
    arch.to_csv(path, index=False)
    before = path.read_bytes()
    code = sg.main(["sync", "--archive", str(path), *extra])
    return code, path, before


def test_the_cli_writes_the_rows_and_the_manifest(world, tmp_path, monkeypatch):
    src, arch = world
    monkeypatch.setattr(sg, "OVERLAP_MIN_BOUTS", 1)
    monkeypatch.setattr(sg.run, "__kwdefaults__", {**sg.run.__kwdefaults__, "min_bouts": 1})
    code, path, before = _cli(tmp_path, arch, "--source", str(tmp_path / "src"), "--ref", SHA)
    assert code == 0 and path.read_bytes() != before
    manifest = json.loads(sg.manifest_path(path).read_text())
    assert manifest["licence"] == "GPL-3.0" and manifest["commit"] == SHA
    assert set(manifest["full_rows"]) == {"2000000000000001", "2000000000000003",
                                          "2000000000000005"}


def test_an_unreachable_source_keeps_every_row(world, tmp_path, monkeypatch):
    _, arch = world
    monkeypatch.setattr(sg, "resolve_ref", lambda ref: SHA)

    def down(sha, dest, **kw):
        raise RuntimeError("raw.githubusercontent.com: 503")
    monkeypatch.setattr(sg, "fetch", down)
    code, path, before = _cli(tmp_path, arch)
    assert code == sg.EXIT_SOURCE and path.read_bytes() == before
    assert not sg.manifest_path(path).exists()


def test_a_failed_gate_keeps_every_row(world, tmp_path):
    _, arch = world   # 1 bout overlaps; the real gate needs 300
    code, path, before = _cli(tmp_path, arch, "--source", str(tmp_path / "src"))
    assert code == sg.EXIT_GATE and path.read_bytes() == before


def test_a_dry_run_writes_nothing(world, tmp_path, monkeypatch):
    _, arch = world
    monkeypatch.setattr(sg.run, "__kwdefaults__", {**sg.run.__kwdefaults__, "min_bouts": 1})
    code, path, before = _cli(tmp_path, arch, "--source", str(tmp_path / "src"), "--dry-run")
    assert code == 0 and path.read_bytes() == before


def test_the_ref_is_always_a_commit():
    assert sg.resolve_ref("pinned") == sg.PINNED_SHA
    assert sg.resolve_ref("a" * 40) == "a" * 40
    with pytest.raises(ValueError):
        sg.resolve_ref("main")


# --- sync_wiki around full rows --------------------------------------------------------

UFC_300 = ENGINE / "tests" / "fixtures" / "wiki" / "UFC_300.wiki"


@pytest.fixture(scope="module")
def wiki_world():
    a = pd.read_csv(ARCHIVE, low_memory=False, dtype=pending_rows.TEXT_COLUMNS)
    a["date"] = pd.to_datetime(a["date"])
    a = a[~sw.is_provisional(a)].reset_index(drop=True)
    before = a[a["date"] < "2024-04-13"].reset_index(drop=True)
    ufc300 = sw.parse_event(UFC_300.read_text(), "UFC 300")
    names = sw.NameBridge(before)
    first, rows, _ = sw.merge(before, [ufc300], names, manifest=sg.empty_manifest())
    return before, ufc300, names, first


def _fill_one(first, swapped=True):
    """first with one provisional bout replaced by a full row, as sync_greco
    writes it, and the manifest that says so."""
    prov = first.index[sw.is_provisional(first)]
    i = prov[0]
    p = first.loc[i]
    fake = p.copy() if not swapped else sg._swap_corners(p)
    fake["fight_id"], fake["event_id"], fake["referee"] = "f" * 16, "e" * 16, "Marc Goddard"
    for col in sg.STAT_COLUMNS:
        fake[col] = 7.0
    full = first.copy()
    new = sg.full_row(p, fake, swapped)
    for col in new.index:
        full.at[i, col] = new[col]
    manifest = sg.empty_manifest()
    manifest["full_rows"]["f" * 16] = {"commit": SHA, "replaces": p["fight_id"]}
    return full, manifest, i


def test_sync_wiki_never_adds_a_bout_a_full_row_holds(wiki_world):
    before, ufc300, names, first = wiki_world
    full, manifest, i = _fill_one(first)
    again, rows, report = sw.merge(full, [ufc300], names, manifest=manifest)
    assert len(again) == len(first)
    assert len(rows) == 12 and sw.is_provisional(again).sum() == 12
    assert (again["fight_id"] == "f" * 16).sum() == 1
    kept = again[again["fight_id"] == "f" * 16].iloc[0]
    pd.testing.assert_series_equal(kept.drop("date"), full.loc[i].drop("date"),
                                   check_names=False, check_dtype=False)
    assert report["full_rows"]["covered"] == 1 and report["full_rows"]["refreshed"] == 0
    # and once more: the same archive
    third, _, _ = sw.merge(again, [ufc300], names, manifest=manifest)
    pd.testing.assert_frame_equal(third, again)


def test_sync_wiki_keeps_a_full_row_its_pages_did_not_cover(wiki_world):
    before, ufc300, names, first = wiki_world
    full, manifest, i = _fill_one(first)
    again, rows, report = sw.merge(full, [], names, manifest=manifest)
    assert (again["fight_id"] == "f" * 16).sum() == 1 and len(rows) == 0
    assert report["full_rows"]["kept_uncovered"] == 1


def test_a_full_row_whose_result_no_longer_agrees_goes_back_to_provisional(wiki_world):
    before, ufc300, names, first = wiki_world
    full, manifest, i = _fill_one(first)
    full.at[i, "method"] = "Decision - Split"
    again, rows, report = sw.merge(full, [ufc300], names, manifest=manifest)
    assert (again["fight_id"] == "f" * 16).sum() == 0 and len(rows) == 13
    assert len(report["full_rows"]["demoted"]) == 1
    assert "f" * 16 not in report["manifest"]["full_rows"]


def test_a_card_wikipedia_moves_a_day_keeps_its_full_rows_once(wiki_world):
    before, ufc300, names, first = wiki_world
    full, manifest, i = _fill_one(first)
    event, bouts = ufc300
    day = (pd.Timestamp(event["date"]) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    moved = (dict(event, date=day), bouts)
    again, rows, report = sw.merge(full, [moved], names, manifest=manifest)
    assert len(again) == len(first)
    assert (again["fight_id"] == "f" * 16).sum() == 1 and sw.is_provisional(again).sum() == 12
    assert report["full_rows"]["covered"] == 1
    kept = again[again["fight_id"] == "f" * 16].iloc[0]
    assert pd.Timestamp(kept["date"]).normalize() == pd.Timestamp(moved[0]["date"]).normalize()


def test_a_rebuilt_bout_sharing_a_fighter_with_a_full_row_is_left_out(wiki_world):
    before, ufc300, names, first = wiki_world
    full, manifest, i = _fill_one(first)
    manifest["full_rows"]["f" * 16]["replaces"] = "wiki_elsewhere"
    full.at[i, "b_name"], full.at[i, "b_id"] = "Somebody Else", "0123456789abcdef"
    again, rows, report = sw.merge(full, [ufc300], names, manifest=manifest)
    assert len(rows) == 12 and len(report["full_rows"]["overlaps"]) == 1
    assert (again["fight_id"] == "f" * 16).sum() == 1


# --- a Kaggle catch-up replaces or agrees --------------------------------------------------

def test_a_kaggle_catch_up_replaces_the_full_rows_it_has_and_keeps_the_rest(tmp_path, monkeypatch):
    a = pd.read_csv(ARCHIVE, low_memory=False, dtype=pending_rows.TEXT_COLUMNS)
    a = a[~sw.is_provisional(a)].reset_index(drop=True)
    when = pd.to_datetime(a["date"])
    base = a[when < "2024-04-13"]
    ufc300 = a[when == "2024-04-13"]
    later = a[when == "2024-04-20"].head(1)
    local = pd.concat([base, ufc300, later], ignore_index=True)
    path = tmp_path / "archive.csv"
    local.to_csv(path, index=False)
    manifest = sg.empty_manifest()
    for fid in list(ufc300["fight_id"]) + list(later["fight_id"]):
        manifest["full_rows"][fid] = {"commit": SHA, "replaces": "wiki_x"}
    sg.manifest_path(path).write_text(json.dumps(manifest))

    upstream = ufc300.copy()
    upstream["date"] = pd.to_datetime(upstream["date"])
    upstream = upstream.drop(columns=[c for c in upstream.columns
                                      if c.endswith(("mu_pre", "sigma_pre", "mmr_pre"))])
    monkeypatch.setattr(sync_kaggle, "LOCAL_CSV", path)
    monkeypatch.setattr(sync_kaggle, "_load_upstream", lambda tmp: {"master.csv": upstream})
    monkeypatch.setattr(sync_kaggle, "transform", lambda *a, **k: upstream.copy())
    args = type("A", (), {"dry_run": False, "allow_shift": True})()
    sync_kaggle.cmd_sync(args)

    after = pd.read_csv(path, low_memory=False, dtype=pending_rows.TEXT_COLUMNS)
    assert len(after) == len(local)
    assert after["fight_id"].is_unique
    left = json.loads(sg.manifest_path(path).read_text())["full_rows"]
    assert set(left) == set(later["fight_id"])       # Kaggle took UFC 300 over


def test_the_kaggle_cutoff_is_the_kaggle_rows_own():
    text = (ENGINE / "sync_kaggle.py").read_text()
    body = text[text.index("def cmd_sync"):text.index("def cmd_search_odds")]
    assert body.index("is_full(local, manifest)") < body.index("cutoff = local['date'].max()")


# --- the workflow ----------------------------------------------------------------------------

def test_the_regular_sync_runs_greco_after_kaggle_and_before_wikipedia_and_fails_soft():
    text = WORKFLOW.read_text()
    sync = text[text.rindex("python engine/sync_kaggle.py sync"):]
    greco, wiki = sync.index("python engine/sync_greco.py sync"), sync.index("python engine/sync_wiki.py sync")
    assert greco < wiki
    step = sync[sync.rindex("archive_before_greco", 0, greco) - 200:wiki]
    # copied before, put back on any failure, and the sync goes on
    assert "if ! python engine/sync_greco.py sync" in step and "tee -a sync.log" in step
    assert step.index("cp engine/data/UFC_with_mmr_rebuilt_dedup.csv") < step.index("if ! python")
    on_failure = step[step.index("if ! python"):]
    assert 'engine/data/UFC_with_mmr_rebuilt_dedup.csv' in on_failure
    assert "engine/data/greco_backfill.json" in on_failure and "::warning::" in on_failure


def test_the_workflow_has_a_sync_greco_mode_with_a_dry_run():
    import yaml
    doc = yaml.safe_load(WORKFLOW.read_text())
    inputs = (doc.get("on") or doc.get(True))["workflow_dispatch"]["inputs"]
    assert "sync-greco" in inputs["mode"]["options"]
    text = WORKFLOW.read_text()
    block = text[text.index('= "sync-greco"'):]
    block = block[:block.index("elif")]
    assert "python engine/sync_greco.py sync" in block
    assert "inputs.dry_run && '--dry-run'" in block
    for step in ("Verify the dataset still loads", "Commit the updated dataset"):
        start = text.index(f"- name: {step}")
        assert "inputs.mode == 'sync-greco'" in text[start:start + 400]


# --- the committed archive --------------------------------------------------------------------

def test_every_full_row_in_the_archive_is_whole_and_held_once():
    manifest = sg.read_manifest(sg.manifest_path(ARCHIVE))
    a = pd.read_csv(ARCHIVE, low_memory=False, dtype=pending_rows.TEXT_COLUMNS)
    full = sg.is_full(a, manifest)
    assert full.sum() == len(manifest["full_rows"])
    assert a["fight_id"].is_unique
    prov = a[sw.is_provisional(a)]
    for _, r in a[full].iterrows():
        assert sg.invariant_failures(r) == [], r["fight_id"]
        # a provisional row within a day either side holding either fighter
        # would be the same bout held twice (Wikipedia moves cards a day)
        gap = (pd.to_datetime(prov["date"]) - pd.Timestamp(r["date"])).abs()
        near = prov[gap <= pd.Timedelta(days=1)]
        held = {r["r_id"], r["b_id"]}
        assert not (near["r_id"].isin(held) | near["b_id"].isin(held)).any()
    for fid in manifest["repaired_rows"]:
        r = a[a["fight_id"] == fid].iloc[0]
        assert r[sg.count_columns("r") + sg.count_columns("b")].notna().all()
    if len(manifest["full_rows"]) or len(manifest["repaired_rows"]):
        assert manifest["licence"] == "GPL-3.0" and manifest["url"] == sg.SOURCE_URL
