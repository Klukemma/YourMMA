"""Six candidate feature groups for the UFC winner model, one test.

The winner model reads the 126 features of feature_frame's
feature_cols_winner, and the app prints 0.75 x market + 0.25 x model
(market_blend.blend). This asks, for six groups of new columns, whether
adding the group to those 126 makes the model better - on its own, and inside
the blend the app actually shows. The groups A1-A4 are built by
engine/candidate_features_build.py; A5 and A6 are built by another module
each (engine/candidate_debut.py, engine/candidate_home.py) against the
contract below. Nothing here is a production feature: a group that passes
needs its own change (feature_frame, the live row, tests, README) before it
reaches a card.

PRE-REGISTERED PLAN - written 2026-12-20, before the runner was written and
before any model was fitted on a candidate column; reported unchanged.

What was already seen. No log loss, accuracy, Brier or any other outcome
metric of any candidate arm, and no fit on a candidate column. Seen, with no
outcome read: coverage and distributions of the A1-A4 columns over the
archive (on 2023+ rows the red / blue corner holds an A1 value on 86.6% /
81.3%, an A2 count on 89.8% / 85.2%, an A4 ratio on 82.9% / 74.8%; the A4
ratio before clipping exceeds 3.0 on 78 red and 70 blue rows of the whole
archive; MIN_OPP_BOUTS = 1 / 2 / 3 gives A1 coverage 88.5% / 86.6% / 84.5%
on red 2023+ rows, and 2 was taken); the held-out counts below. A run on
SHUFFLED labels may be timed after registration; its output is deleted and
never read as a result.

Inputs, pinned. A run on other bytes refuses; the runner reads the
registered bytes from git when the working copy has moved.
  archive  engine/data/UFC_with_mmr_rebuilt_dedup.csv, sha256
           e1e9d836998935f1b520c6f3c96d5c09dfbc3fbe5a932f5699056a4e386fab66
           (commit d3bca7412257dbbc31faf393d41e84652f01bd5b; 8,807 rows
           through 2026-12-12)
  market   engine/data/odds.csv, sha256
           91072c0053b85aa73fae20c8773feb0122bbb9109011d61f44ab174200705572
           (commit 32b2f487529b60edf5cc425309b97fdb11cbf86d)
  rounds   engine/data/ufc_rounds.csv.gz, sha256
           d027b904bb9e8686c56f09c0ab7c73e2a810828fb59b1a66910e31729b57da0d
           (commit 32b2f487529b60edf5cc425309b97fdb11cbf86d)
The A5 and A6 modules and whatever they read are recorded by sha256 at run
time (they are another agent's, and are not built at registration).

Point in time. Every candidate column of a fight reads only bouts dated
STRICTLY BEFORE the fight's date (same-card bouts mutually blind), keyed by
fighter id. Before any fit the runner checks truncation invariance for every
module that supplies columns (A1-A4, A5, A6): columns() on the archive rows
dated before 2025-01-01 must equal columns() on the whole archive on those
rows (NaN equal to NaN, rtol 1e-9, atol 1e-12). A module that fails is
recorded "not point in time" and its arm is not run.

Missing is not zero. A column with no evidence is NaN in columns(). The arm's
matrix writes 0 for NaN (and for +-inf) only beside the known flags listed
with it, exactly as feature_frame writes its own matrix.

THE GROUPS. Per-corner columns (prefix r_ / b_) from
candidate_features_build.columns(archive), d being the fight's date, F the
fighter, every bout a UFC bout of the archive:

  A1 opponent-adjusted stats. For each prior bout j of F (date < d) against
     O_j, with F's stat and the bout's minutes (career_stats'
     repaired duration) present: O_j's league rate is O_j's stat per minute
     over O_j's bouts dated before d, EXCLUDING every bout O_j had against F,
     where that stat and the minutes are present, and needs at least 2 such
     bouts (MIN_OPP_BOUTS = 2; bout j is skipped otherwise). Expected_j =
     league rate x minutes_j. F's value = scale x (sum of observed - sum of
     expected) / sum of minutes over the bouts not skipped; NaN when none:
       a1_adj_slpm   F's significant strikes landed; O's rate is strikes it
                     ABSORBED per minute (what it allowed); scale 1
       a1_adj_sapm   F's significant strikes absorbed; O's rate is strikes it
                     LANDED per minute; scale 1
       a1_adj_td15   F's takedowns landed; O's rate is takedowns it
                     CONCEDED per minute; scale 15
     Model features: a1_adj_slpm_diff, a1_adj_slpm_known, a1_adj_sapm_diff,
     a1_adj_sapm_known, a1_adj_td15_diff, a1_adj_td15_known (6). _diff is
     red minus blue, NaN when either is; _known is 1 when both are present.
  A2 recent damage. NaN for a fighter with no prior UFC bout.
       a2_ko_losses_18m      KO/TKO losses (method starting KO or TKO, the
                             fighter the loser) in bouts dated in
                             [d - 18 calendar months, d)
       a2_kd_suffered_18m    the opponents' knockdowns in those bouts; NaN if
                             any of them lacks that count
       a2_days_since_ko_loss days from the last prior KO/TKO loss to d; NaN
                             when there is none
       a2_ko_loss_known      1 if a prior KO/TKO loss exists, else 0
     Model features: a2_ko_losses_18m_diff, a2_ko_losses_18m_known,
     a2_kd_suffered_18m_diff, a2_kd_suffered_18m_known,
     r_a2_days_since_ko_loss, b_a2_days_since_ko_loss, r_a2_ko_loss_known,
     b_a2_ko_loss_known (8; a missing ko_loss_known is 0).
  A3 activity. a3_ufc_bouts_24m: archive bouts, any result, dated in
     [d - 24 calendar months, d) - a true count, 0 for a debutant. Model
     features: a3_ufc_bouts_24m_diff, a3_ufc_bouts_24m_level (the mean of
     the two corners) (2). Pro bouts outside the UFC enter A3 only if
     engine/candidate_debut.py also exposes activity_columns(archive)
     returning r_pro_bouts_24m and b_pro_bouts_24m (pro bouts in any
     promotion dated in [d - 24 months, d), NaN when unknown) aligned to the
     archive's rows; then A3 adds a3_pro_bouts_24m_diff and
     a3_pro_bouts_24m_known (4 in all). Otherwise A3 is UFC only. The result
     records which.
  A4 cardio in five-rounders, from engine/data/ufc_rounds.csv.gz (per-round
     strikes, 8,587 Kaggle bouts through 2026-08-08, joined by fight_id;
     later bouts have no rounds and never qualify). A prior bout qualifies
     when finish_round >= 3, the file holds every round 1..finish_round for
     it, its per-round significant strikes sum to the archive's
     sig_str_landed for both corners, and its last round lasted > 0 s.
     Over F's qualifying prior bouts, early = rounds 1-2 (10 minutes a
     bout), late = rounds 3..finish_round (5 minutes a round, the last round
     to the finish):
       a4_late_ratio = (late landed / late minutes) / (early landed / early
                       minutes), clipped to [0, 3.0]; NaN with no
                       qualifying bout or no early strike landed
       a4_late_bouts = qualifying bouts (NaN for a debutant; not a feature)
     Model features: a4_late_ratio_diff, a4_late_ratio_known,
     a4_late_ratio_diff_x5rnd = a4_late_ratio_diff x is_5rnd (3).
  A5 regional record. Built by the other agent in engine/candidate_debut.py,
     function columns(archive) -> DataFrame aligned to the archive's rows. It
     holds r_/b_ pre-fight pro record features from Sherdog / world_bouts:
     bouts, shrunk win rate, finish rate, KO losses, days since last pro
     bout, known flag. It matters most for debutants.
  A6 home and travel. Built by the other agent in engine/candidate_home.py,
     function columns(archive). It holds r_home / b_home (event in the
     fighter's home country, from fighter_profiles' fighting_out_of) and
     r_tz / b_tz (time zones crossed from home base to the event), with
     known flags. If that module reports itself blocked (too little
     coverage), arm A6 is recorded as blocked, not run.

The A5 / A6 contract, as the runner reads it. `archive` is the registered
archive as pandas.read_csv returns it (8,807 rows); the frame returned has
that archive's index and length. Every column is r_- or b_-prefixed and
numeric, and has its twin in the other corner. For every pair r_X / b_X the
arm's features are a5_r_X and a5_b_X (a6_ for A6) and, unless X ends in
_known, the paired difference a5_X_diff = r_X - b_X. They are mapped to the
model's rows by fight_id. A module that is absent is recorded "not built";
one whose output breaks the contract is recorded "contract not met" with the
reason; one that reports itself blocked is recorded "blocked" (a module-level
BLOCKED that is truthy, a blocked() that returns truthy, columns() returning
None, or columns() raising an exception whose class name contains
"Blocked"). None of these arms is run, and the family stays 7.

The swapped orientation of every candidate column is the same transform of
the per-corner columns with r_ and b_ exchanged (exact for A1-A4, whose
values depend on the fighter and the date, not the corner): diffs negate,
known flags and levels stay, per-corner columns exchange.

ARMS. Seven, each the 126 winner features plus:
  A1, A2, A3, A4, A5, A6   that group's features, in the order above
  ALL                      every group that is run, A1..A6 in order; the
                           result records which groups it held
Baseline: the 126 alone, fitted in the same run (not model_compare's cache).

EVALUATION. model_compare's shipped recipe (fit_symmetric /
predict_symmetric: swap-augmented LR + RF + XGB, symmetrised, Platt) and
its own walk-forward, model_compare.walk_forward: year Y is predicted by
models fitted on the valid fights of years < Y only (every one back to
2001), the last 10% of those by date calibrating. That is the harness's
scheme and it is the one asked for; here first_year = 2023, so the held-out
years are 2023, 2024, 2025 and 2026 (through 2026-12-12, the archive's last
graded fight). Model seed 42 (model_compare.SEED). Valid fights: target_win
present. Held out: 2,088 fights (504, 513, 513, 558) on 172 events;
1,005 of them priced by odds.csv (413, 367, 0, 225 - odds.csv has no 2025
closing line).

Metrics, the same fights for every arm:
  (i)  MODEL-ONLY log loss, model_compare.log_loss_rows (clipped to
       [0.001, 0.999]), on all 2,088 held-out fights.
  (ii) BLEND log loss on the 1,005 priced fights: market_blend.blend(p_model,
       p_market) (0.75 market, clipped to [0.01, 0.99]) where p_market is
       model_compare.market_probabilities - market_blend.devig of the
       closing pair, matched by normalised names and exact date.
Each is the per-fight difference arm - baseline. Inference:
model_compare.compare with alpha = 0.05/7 (the family-wise level 1 -
0.05/7), 4,000 draws, seed 0: an event bootstrap and a fighter bootstrap,
and the WIDER of the two intervals ("low", "high") is the interval.

SHIP RULE, per arm. An arm passes only if
  (a) the model-only delta's upper bound is < 0, AND
  (b) the blend delta's mean is <= 0 and its upper bound is <= +0.002.
Selection. If any arm passes, exactly one registered arm ships: ALL, if it
passes and its model-only delta mean is lower than the best passing single
arm's (or no single arm passes); otherwise the passing single arm with the
lowest model-only delta mean. Every other passer is recorded for a later
confirm test, not shipped. If no arm passes, nothing ships. "Ships" means it
may go forward to its own production change; nothing in this test touches
feature_frame or predict_card.

One run. Seed 42 for the models, seed 0 for the bootstrap, everything above
frozen: no reruns. The result file (candidate_features.json, and its
per-fight rows candidate_features_rows.csv.gz) is never overwritten; the
runner refuses to run if the plan's sha256 has moved.

Reported, never a bar: each arm's deltas by held-out year; Brier and
accuracy deltas; the same tables on fights with a UFC debutant (either
corner's prior bouts 0) and on five-round fights; each group's known-flag
coverage on the held-out fights; XGB early-stopping iterations; runtime.

Caveats stated before the run. The models are up to a year staler than
production (model_compare's docstring), the same for every arm. The 0.75
blend weight was chosen on the whole priced history, the same for every arm.
2025 enters the model-only metric only. A1's opponent rates read opponents'
bouts after bout j but before the fight, as asked; a fighter whose prior
opponents are thin-history is mostly skipped, not imputed. A4 reads no
round after 2026-08-08. A5 and A6 are another module's columns; this test
checks they are truncation-invariant, not how they were made (a profile
scraped today, such as fighting_out_of, is point in time only so far as it
has not changed). Seven arms at 1 - 0.05/7 on about 2,000 fights is a strict
bar: gains of the 0.002-0.005 size this project usually measures will
mostly not clear it, and a failed arm is not evidence of no effect.

POST-REGISTRATION NOTES - added after registration. Nothing above this line
changes: its sha256 is in candidate_features_plan.sha256 and main() refuses
to run if it moves.

  * Order. The plan and its sha256 (registered 2026-12-20T04:22:18Z) were
    committed and pushed alone (e693286). Then the A1-A4 builder and its
    tests (2826656), then this runner and its tests (f801d98). No model was
    fitted on a candidate column with real labels before any of them.
  * Dry runs, SHUFFLED labels only (DRY_RUN_LABEL_SEED), outputs deleted
    unread: every built arm (A1-A4, ALL) on 2026 with each fit cut to its
    last 1,500 training fights, 40 s; and the baseline and ALL on all four
    held-out years with full training sets, 61 s (supply 5 s, frames 19 s,
    8 fits of 4-5 s each, xgb stopping at 13-64 trees). A5 and A6 read
    "not built" in both: neither module existed.
  * Runtime estimate for the registered run, on the 4-core container that
    ran the dry runs: 32 fits (baseline and 7 arms x 4 years) at 4 s with
    shuffled labels, up to about 10 s each when real labels keep XGB near
    its 500-tree cap (550 trees on 14,600 x 145 fake rows: 3.2 s; the
    forest: 6.6 s) - 2 to 6 minutes - plus about 25 s for the inputs and
    frames, about 1 minute of bootstrap (7 arms x 13 comparisons), and
    twice whatever candidate_debut.columns() and candidate_home.columns()
    take (once for the arm, once for the truncation check). About 4 to 8
    minutes in all.
  * Reading of the contract, for the modules' author: a flag pair is one
    whose name ends in "_known" (r_pro_known); a pair named exactly
    r_known / b_known gets a paired difference as well, which is harmless.
    The registered run passes the archive as read (8,807 rows, its default
    RangeIndex) and calls columns() a second time on the rows dated before
    2025-01-01, whose index is a subset of it.
  * The registered run, once, 2026-12-20 (candidate_features.json,
    candidate_features_rows.csv.gz): 2,088 held-out fights, 1,005 priced,
    157 s. A1-A4 and ALL (A1-A4) all FAIL rule (a): no arm's model-only log
    loss interval lies below zero, and every point estimate is slightly
    worse than the baseline. VERDICT: ship nothing. The numbers are in the
    result file; engine/README.md carries the table.
  * A5 was NOT run: "contract not met". candidate_debut.columns() returns
    the paired differences (pre_*_diff) beside the r_/b_ columns, which the
    contract above (r_/b_ pairs only; the runner forms the differences)
    refuses. The two agents were briefed with different wordings of the
    same contract, the module's author with the differences included. It
    is a briefing error, not a property of the data. A5 is measured in a
    test of its own, registered before it ran: candidate_debut_test.py.
    It ran once on 2026-12-20 and A5 failed rule (a) there too; nothing
    ships.
  * A6 was NOT run: blocked. fighter_profile.profile reads the infobox key
    'fightingoutof' where the field is 'fighting_out_of', so 9 of 2,664
    profiles hold a home base. Fixing it needs a re-harvest; PLAN.md
    carries it. Fixed and re-read 2026-12-20 (a72bdcf), A6 was measured in
    a test of its own, registered before it ran: candidate_home_test.py.
    It failed rule (a); nothing ships.

    python engine/experiments/candidate_features.py
"""

import argparse
import hashlib
import importlib
import importlib.util
import io
import json
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ENGINE = Path(__file__).resolve().parents[1]
REPO = ENGINE.parent
sys.path.insert(0, str(ENGINE))

PLAN_FILE = Path(__file__).with_name("candidate_features_plan.sha256")
PLAN_START = "PRE-REGISTERED PLAN"
PLAN_END = "POST-REGISTRATION NOTES"

OUT = Path(__file__).with_suffix(".json")
ROWS_OUT = Path(__file__).with_name("candidate_features_rows.csv.gz")

# (path in the repository, sha256, a commit holding those bytes)
INPUTS = {
    "archive": ("engine/data/UFC_with_mmr_rebuilt_dedup.csv",
                "e1e9d836998935f1b520c6f3c96d5c09dfbc3fbe5a932f5699056a4e386fab66",
                "d3bca7412257dbbc31faf393d41e84652f01bd5b"),
    "odds": ("engine/data/odds.csv",
             "91072c0053b85aa73fae20c8773feb0122bbb9109011d61f44ab174200705572",
             "32b2f487529b60edf5cc425309b97fdb11cbf86d"),
    "rounds": ("engine/data/ufc_rounds.csv.gz",
               "d027b904bb9e8686c56f09c0ab7c73e2a810828fb59b1a66910e31729b57da0d",
               "32b2f487529b60edf5cc425309b97fdb11cbf86d"),
}
FIRST_YEAR = 2023
HELD_OUT_YEARS = (2023, 2024, 2025, 2026)
HELD_OUT_FIGHTS = 2088
PRICED_FIGHTS = 1005
N_BASE = 126
FAMILY = 7
ALPHA = 0.05 / FAMILY
DRAWS = 4000
BOOT_SEED = 0
MODEL_SEED = 42
BLEND_MARGIN = 0.002
TRUNCATION_CUTOFF = "2025-01-01"
RTOL, ATOL = 1e-9, 1e-12
SINGLE_ARMS = ("A1", "A2", "A3", "A4", "A5", "A6")
ARMS = SINGLE_ARMS + ("ALL",)
CONTRACT_MODULES = {"A5": ("candidate_debut", "a5"), "A6": ("candidate_home", "a6")}
ACTIVITY_HOOK = ("candidate_debut", "activity_columns")
DRY_RUN_LABEL_SEED = 20261220


# --------------------------------------------------------------------------
# the plan
# --------------------------------------------------------------------------

def plan_text(doc=None):
    """The pre-registered section of the docstring, and nothing after it."""
    doc = __doc__ if doc is None else doc
    return doc[doc.index(PLAN_START):doc.index(PLAN_END)]


def plan_sha256(doc=None):
    return hashlib.sha256(plan_text(doc).encode()).hexdigest()


def check_plan(path=PLAN_FILE, doc=None):
    """Register the plan's hash the first time; refuse to run if it has
    moved since."""
    current = plan_sha256(doc)
    if path.exists():
        stored = json.loads(path.read_text())
        if stored["sha256"] != current:
            raise SystemExit(
                f"the pre-registered plan has changed since it was registered "
                f"({stored['registered_at']}): {stored['sha256'][:12]} -> {current[:12]}. "
                f"Restore the plan, or register a new experiment under a new name.")
        return stored
    stored = {"sha256": current,
              "registered_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
              "note": "sha256 of candidate_features.plan_text(), written before the runner "
                      "and before any fit on a candidate column; main() refuses to run "
                      "if the section changes"}
    path.write_text(json.dumps(stored, indent=1) + "\n")
    return stored


# --------------------------------------------------------------------------
# the registered inputs
# --------------------------------------------------------------------------

def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def registered_bytes(key, repo=REPO):
    """The registered bytes of INPUTS[key]: the working copy when it still
    hashes to the registered sha256, else the blob at the registered commit.
    Refuses anything else."""
    rel, sha, commit = INPUTS[key]
    try:
        data = (repo / rel).read_bytes()
    except OSError:
        data = b""
    if sha256_bytes(data) == sha:
        return data, "working copy"
    git = subprocess.run(["git", "-C", str(repo), "show", f"{commit}:{rel}"],
                         capture_output=True)
    if git.returncode == 0 and sha256_bytes(git.stdout) == sha:
        return git.stdout, f"git {commit[:12]}"
    raise SystemExit(f"{rel} is not the registered input (sha256 {sha[:12]}), and "
                     f"commit {commit[:12]} could not supply it")


def load_inputs(workdir):
    """Archive and rounds as DataFrames, odds.csv as a path (model_compare
    reads it from a file), each from its registered bytes."""
    archive, a_src = registered_bytes("archive")
    rounds, r_src = registered_bytes("rounds")
    odds, o_src = registered_bytes("odds")
    odds_path = REPO / INPUTS["odds"][0]
    if o_src != "working copy":
        odds_path = Path(workdir) / "odds.csv"
        odds_path.write_bytes(odds)
    return {"raw": pd.read_csv(io.BytesIO(archive), low_memory=False),
            "rounds": pd.read_csv(io.BytesIO(rounds), compression="gzip", low_memory=False),
            "odds_path": odds_path,
            "sources": {"archive": a_src, "rounds": r_src, "odds": o_src}}


# --------------------------------------------------------------------------
# the modules that supply columns
# --------------------------------------------------------------------------

def frame_sha256(frame):
    h = hashlib.sha256()
    h.update(json.dumps(list(map(str, frame.columns))).encode())
    h.update(np.ascontiguousarray(frame.to_numpy(float)).tobytes())
    return h.hexdigest()


def contract_problem(cols, archive, required=None):
    """Why a module's frame breaks the contract, or None."""
    import candidate_features_build as cb
    if not isinstance(cols, pd.DataFrame):
        return f"columns() returned {type(cols).__name__}, not a DataFrame"
    if len(cols) != len(archive) or not cols.index.equals(archive.index):
        return "not aligned to the archive's rows (length or index differs)"
    if not len(cols.columns):
        return "no columns"
    try:
        cb.pairs(cols)
    except ValueError as exc:
        return str(exc)
    missing = [c for c in (required or ()) if c not in cols.columns]
    if missing:
        return f"missing {missing}"
    return None


def _blocked(module, archive):
    flag = getattr(module, "BLOCKED", None)
    if flag:
        return str(flag)
    fn = getattr(module, "blocked", None)
    if callable(fn):
        try:
            said = fn()
        except TypeError:
            said = fn(archive)
        if said:
            return str(said)
    return None


def load_module(name, directory=ENGINE):
    """The module in `directory`/`name`.py, loaded from that file (so the
    bytes hashed are the bytes run), or None when the file does not exist."""
    path = Path(directory) / f"{name}.py"
    if not path.exists():
        return None
    if Path(directory).resolve() == ENGINE.resolve():
        return importlib.import_module(name)
    spec = importlib.util.spec_from_file_location(f"_candidate_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_module(name, archive, directory=ENGINE):
    """(status, frame or None, module or None, info) for a contract module:
    "built", "not built", "blocked" or "contract not met"."""
    path = Path(directory) / f"{name}.py"
    info = {"module": f"engine/{name}.py"}
    if not path.exists():
        return "not built", None, None, info
    info["source_sha256"] = sha256_bytes(path.read_bytes())
    try:
        module = load_module(name, directory)
    except Exception as exc:                            # noqa: BLE001
        info["reason"] = f"import failed: {type(exc).__name__}: {exc}"
        return "contract not met", None, None, info
    reason = _blocked(module, archive)
    if reason:
        info["reason"] = reason
        return "blocked", None, module, info
    try:
        cols = module.columns(archive.copy())
    except Exception as exc:                            # noqa: BLE001
        info["reason"] = f"columns() raised {type(exc).__name__}: {exc}"
        return ("blocked" if "Blocked" in type(exc).__name__ else "contract not met",
                None, module, info)
    if cols is None:
        info["reason"] = "columns() returned None"
        return "blocked", None, module, info
    problem = contract_problem(cols, archive)
    if problem:
        info["reason"] = problem
        return "contract not met", None, module, info
    cols = cols.apply(pd.to_numeric, errors="coerce").astype(float)
    info["output_sha256"] = frame_sha256(cols)
    info["columns"] = list(cols.columns)
    info["coverage"] = {c: float(cols[c].notna().mean()) for c in cols.columns}
    return "built", cols, module, info


def read_activity_hook(module, archive):
    """("UFC only" | "UFC and pro", r_/b_pro_bouts_24m frame or None, info,
    callable or None) from candidate_debut.activity_columns, if it exists."""
    fn = getattr(module, ACTIVITY_HOOK[1], None) if module is not None else None
    if not callable(fn):
        return "UFC only", None, {"reason": "no activity_columns"}, None
    try:
        cols = fn(archive.copy())
    except Exception as exc:                            # noqa: BLE001
        return "UFC only", None, {"reason": f"activity_columns raised {type(exc).__name__}: {exc}"}, None
    need = ("r_pro_bouts_24m", "b_pro_bouts_24m")
    problem = contract_problem(cols, archive, required=need)
    if problem is None:
        cols = cols[list(need)].apply(pd.to_numeric, errors="coerce").astype(float)
        problem = contract_problem(cols, archive, required=need)
    if problem:
        return "UFC only", None, {"reason": f"activity_columns: {problem}"}, None
    return "UFC and pro", cols, {"output_sha256": frame_sha256(cols),
                                 "coverage": float(cols.notna().all(axis=1).mean())}, fn


def truncation_check(fn, archive, full=None, cutoff=TRUNCATION_CUTOFF):
    """columns() on the archive rows dated before `cutoff` against columns()
    on the whole archive, on those rows. {"ok": bool, ...}."""
    dates = pd.to_datetime(archive["date"], errors="coerce")
    cut = archive[dates < pd.Timestamp(cutoff)]
    try:
        full = fn(archive) if full is None else full
        part = fn(cut.copy())
    except Exception as exc:                            # noqa: BLE001
        return {"ok": False, "reason": f"raised {type(exc).__name__}: {exc}"}
    if not isinstance(part, pd.DataFrame) or not part.index.equals(cut.index):
        return {"ok": False, "reason": "the truncated archive's frame is not aligned to it"}
    cols = [c for c in full.columns]
    if list(part.columns) != cols:
        return {"ok": False, "reason": "the truncated archive's frame has other columns"}
    a = full.loc[cut.index, cols].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    b = part[cols].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    close = np.isclose(a, b, rtol=RTOL, atol=ATOL, equal_nan=True)
    bad = [c for c, ok in zip(cols, close.all(axis=0)) if not ok]
    return {"ok": not bad, "rows": int(len(cut)), "cutoff": cutoff,
            "cells_differing": int((~close).sum()), "columns_differing": bad}


def supply(raw, rounds, verbose=True):
    """Every module's per-corner columns and its status, before any fit.

    Returns (per_corner, status, info): per_corner maps "A1-A4", "A3_pro",
    "A5", "A6" to frames on the archive's index; status maps each single
    arm to "run" or the reason it is not run."""
    import candidate_features_build as cb
    per_corner, status, info = {}, {}, {}
    t0 = time.time()
    own = cb.columns(raw, rounds=rounds)
    info["A1-A4"] = {"module": "engine/candidate_features_build.py",
                     "source_sha256": sha256_bytes((ENGINE / "candidate_features_build.py").read_bytes()),
                     "output_sha256": frame_sha256(own),
                     "seconds": round(time.time() - t0, 1),
                     "truncation": truncation_check(lambda a: cb.columns(a, rounds=rounds), raw, own)}
    if verbose:
        print(f"  A1-A4 columns ({info['A1-A4']['seconds']}s); truncation "
              f"{'ok' if info['A1-A4']['truncation']['ok'] else 'FAILED'}", flush=True)
    own_ok = info["A1-A4"]["truncation"]["ok"]
    per_corner["A1-A4"] = own
    for g in ("A1", "A2", "A3", "A4"):
        status[g] = "run" if own_ok else "not point in time"
    modules = {}
    for g, (name, _) in CONTRACT_MODULES.items():
        t0 = time.time()
        st, cols, module, meta = read_module(name, raw)
        modules[name] = module
        if st == "built":
            meta["truncation"] = truncation_check(module.columns, raw, cols)
            st = "run" if meta["truncation"]["ok"] else "not point in time"
            if st == "run":
                per_corner[g] = cols
        meta["seconds"] = round(time.time() - t0, 1)
        status[g] = st
        info[g] = meta
        if verbose:
            print(f"  {g} ({name}): {st}" + (f" - {meta['reason']}" if meta.get("reason") else ""),
                  flush=True)
    hook_state, hook_cols, hook_info, hook_fn = read_activity_hook(modules.get(ACTIVITY_HOOK[0]), raw)
    if hook_cols is not None:
        hook_info["truncation"] = truncation_check(hook_fn, raw, hook_cols)
        if not hook_info["truncation"]["ok"]:
            status["A3"] = "not point in time (activity_columns)"
        else:
            per_corner["A3_pro"] = hook_cols
    info["A3_activity"] = {"state": hook_state, **hook_info}
    if verbose:
        print(f"  A3 activity: {hook_state}", flush=True)
    return per_corner, status, info


# --------------------------------------------------------------------------
# the frame
# --------------------------------------------------------------------------

def on_model_rows(cols, raw, ufc):
    """`cols` (on the archive's rows) re-indexed to the model frame's rows,
    by fight_id."""
    pos = pd.Series(np.arange(len(raw)), index=raw["fight_id"].astype(str).to_numpy())
    if not pos.index.is_unique:
        raise RuntimeError("archive fight_id is not unique")
    take = pos.reindex(ufc["fight_id"].astype(str).to_numpy())
    if take.isna().any():
        raise RuntimeError(f"{int(take.isna().sum())} model rows have no archive row")
    out = cols.iloc[take.to_numpy(int)].copy()
    out.index = ufc.index
    return out


def group_matrices(per_corner, is_5rnd):
    """{group: its model features, NaN kept} from per-corner frames that are
    already on the model's rows."""
    import candidate_features_build as cb
    out = {}
    if "A1-A4" in per_corner:
        m = cb.matrix(per_corner["A1-A4"], is_5rnd)
        for g, names in cb.GROUP_FEATURES.items():
            out[g] = m[names]
    if "A3_pro" in per_corner and "A3" in out:
        p = per_corner["A3_pro"]
        extra = pd.DataFrame({
            "a3_pro_bouts_24m_diff": p["r_pro_bouts_24m"] - p["b_pro_bouts_24m"],
            "a3_pro_bouts_24m_known": (p["r_pro_bouts_24m"].notna()
                                       & p["b_pro_bouts_24m"].notna()).astype(float)},
            index=p.index)
        out["A3"] = pd.concat([out["A3"], extra], axis=1)
    for g, (_, prefix) in CONTRACT_MODULES.items():
        if g in per_corner:
            out[g] = cb.contract_matrix(per_corner[g], prefix)
    return out


def frames(raw, per_corner, verbose=True):
    """symmetry.frames with every candidate column beside the 126: X and
    X_swap on the valid fights, NaN and +-inf written as 0, and the
    candidate columns of each group."""
    import candidate_features_build as cb
    from experiments import symmetry as sy
    import corner_swap
    groups = {}

    def candidate(built, swapped):
        ufc = built["ufc"]
        mapped = {k: on_model_rows(v, raw, ufc) for k, v in per_corner.items()}
        if swapped:
            mapped = {k: cb.exchange(v) for k, v in mapped.items()}
        mats = group_matrices(mapped, ufc["is_5rnd"].to_numpy(float))
        if not swapped:
            groups.update({g: list(m.columns) for g, m in mats.items()})
        return pd.concat(list(mats.values()), axis=1) if mats else pd.DataFrame(index=ufc.index)

    def features(built):
        base = built["X"][built["feature_cols_winner"]]
        return pd.concat([base, candidate(built, False)], axis=1)

    def swap_features(raw_, built):
        base = corner_swap.swapped_matrix(raw_, built)[built["feature_cols_winner"]]
        return pd.concat([base, candidate(built, True)], axis=1)

    fr = sy.frames(raw, features=features, swap_features=swap_features, verbose=verbose)
    base = list(fr["built"]["feature_cols_winner"])
    if len(base) != N_BASE:
        raise SystemExit(f"the shipped winner set has {len(base)} features, the plan {N_BASE}")
    X = fr["X"].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    X_swap = fr["X_swap"].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    if list(X.columns) != list(X_swap.columns):
        raise RuntimeError("the swapped matrix does not hold the listed matrix's columns")
    return {"X": X, "X_swap": X_swap, "y": fr["y"], "ufc": fr["ufc"], "base": base,
            "groups": groups}


def arm_columns(frame, status):
    """{arm: column list} for the baseline and every arm that is run."""
    base = frame["base"]
    run = [g for g in SINGLE_ARMS if status.get(g) == "run" and g in frame["groups"]]
    arms = {"baseline": list(base)}
    for g in run:
        arms[g] = base + frame["groups"][g]
    if run:
        arms["ALL"] = base + [c for g in run for c in frame["groups"][g]]
    return arms, run


# --------------------------------------------------------------------------
# the walk-forward and the scoring
# --------------------------------------------------------------------------

def held_out(frame, odds_path):
    """The held-out fights' identity columns and the market, before any fit."""
    from experiments import model_compare as mc
    ufc = frame["ufc"]
    years = ufc["date"].dt.year
    mask = years.isin(HELD_OUT_YEARS).to_numpy()
    rows = pd.DataFrame({"fight_id": ufc.loc[mask, "fight_id"].astype(str).to_numpy(),
                         "date": ufc.loc[mask, "date"].to_numpy(),
                         "year": years[mask].to_numpy(int),
                         "red_norm": ufc.loc[mask, "r_name"].map(mc.norm_name).to_numpy(),
                         "blue_norm": ufc.loc[mask, "b_name"].map(mc.norm_name).to_numpy(),
                         "is_5rnd": ufc.loc[mask, "is_5rnd"].to_numpy(int)})
    rows["p_market"] = mc.market_probabilities(rows, mc.load_prices(odds_path))
    return rows


def predict(frame, cols, y, *, fitter, predictor, verbose, log, arm, train_tail=None,
            years=HELD_OUT_YEARS):
    """model_compare.walk_forward on the arm's paired matrix, first year
    FIRST_YEAR; the held-out years' rows."""
    from experiments import model_compare as mc
    X = mc.paired(frame["X"][cols], frame["X_swap"][cols])

    def fit(Xf, yf, dates):
        if train_tail:
            Xf, yf, dates = Xf[-train_tail:], yf[-train_tail:], pd.Series(dates).iloc[-train_tail:]
        t0 = time.time()
        models = fitter(Xf, yf, dates)
        log.append({"arm": arm, "trained_through": str(pd.Series(dates).max().date()),
                    "train_rows": int(len(Xf)), "seconds": round(time.time() - t0, 1),
                    "xgb_best_iteration": models.get("xgb_best_iteration")})
        return models

    ufc = frame["ufc"]
    if years != HELD_OUT_YEARS:                      # dry run: drop later years
        keep = (ufc["date"].dt.year <= max(years)).to_numpy()
        X, y, ufc = X.loc[keep].reset_index(drop=True), np.asarray(y)[keep], \
            ufc.loc[keep].reset_index(drop=True)
    out = mc.walk_forward(X, y, ufc, fitter=fit, predictor=predictor,
                          first_year=min(years), verbose=verbose)
    return out[out["year"].isin(years)].reset_index(drop=True)


def blend(p_model, p_market):
    import market_blend
    return np.array([market_blend.blend(m, k) for m, k in zip(p_model, p_market)])


def compare(rows, arm, mask=None):
    from experiments import model_compare as mc
    r = rows if mask is None else rows[mask]
    return mc.compare(r["y"], r["p_baseline"], r[f"p_{arm}"], r["event"],
                      red=r["red"], blue=r["blue"], alpha=ALPHA, draws=DRAWS,
                      seed=BOOT_SEED, label_base="baseline", label_cand="arm")


def compare_blend(rows, arm, mask=None):
    from experiments import model_compare as mc
    r = rows[np.isfinite(rows["p_market"])]
    if mask is not None:
        r = r[mask[np.isfinite(rows["p_market"])]]
    if r["event"].nunique() < 2:
        return None
    return mc.compare(r["y"], blend(r["p_baseline"], r["p_market"]),
                      blend(r[f"p_{arm}"], r["p_market"]), r["event"],
                      red=r["red"], blue=r["blue"], alpha=ALPHA, draws=DRAWS,
                      seed=BOOT_SEED, label_base="baseline", label_cand="arm")


def passes(model, blended):
    """The registered rule: (a) model-only upper bound < 0; (b) blend mean
    <= 0 and blend upper bound <= +BLEND_MARGIN. Bounds are the wider of the
    event and fighter intervals (model_compare.compare's low/high)."""
    m = model["delta"]["log_loss"]
    a = bool(m["high"] < 0)
    if blended is None:
        return {"a": a, "b": False, "pass": False}
    b_ = blended["delta"]["log_loss"]
    b = bool(b_["mean"] <= 0 and b_["high"] <= BLEND_MARGIN)
    return {"a": a, "b": b, "pass": a and b}


def select(results):
    """The registered selection: ALL if it passes and its model-only delta
    mean beats the best passing single arm's (or no single arm passes),
    else the best passing single arm; the other passers go to a confirm
    test."""
    mean = {a: r["model"]["delta"]["log_loss"]["mean"] for a, r in results.items()}
    passed = [a for a in ARMS if a in results and results[a]["rule"]["pass"]]
    singles = [a for a in passed if a != "ALL"]
    best = min(singles, key=lambda a: mean[a]) if singles else None
    if "ALL" in passed and (best is None or mean["ALL"] < mean[best]):
        ship = "ALL"
    else:
        ship = best
    return {"ship": ship, "passed": passed, "confirm_later": [a for a in passed if a != ship]}


def secondaries(rows, arm):
    out = {"by_year": {}}
    for year in HELD_OUT_YEARS:
        m = (rows["year"] == year).to_numpy()
        if m.sum() and rows.loc[m, "event"].nunique() >= 2:
            out["by_year"][str(year)] = {"model": compare(rows, arm, m),
                                         "blend": compare_blend(rows, arm, m)}
    debut = ((rows["red_prior_bouts"] == 0) | (rows["blue_prior_bouts"] == 0)).to_numpy()
    five = (rows["is_5rnd"] == 1).to_numpy()
    for name, m in (("debutant", debut), ("five_round", five)):
        out[name] = {"fights": int(m.sum()),
                     "model": compare(rows, arm, m) if rows.loc[m, "event"].nunique() >= 2 else None,
                     "blend": compare_blend(rows, arm, m)}
    return out


def coverage(frame, rows, groups):
    """Share of held-out fights whose known flags are on, per group."""
    X = frame["X"]
    ids = frame["ufc"]["fight_id"].astype(str)
    held = ids.isin(set(rows["fight_id"])).to_numpy()
    return {g: {c: float(X.loc[held, c].mean()) for c in cols if c.endswith("_known")}
            for g, cols in groups.items()}


# --------------------------------------------------------------------------
# the run
# --------------------------------------------------------------------------

def run(*, dry_run=False, arms=None, years=HELD_OUT_YEARS, train_tail=None, verbose=True):
    """The registered run (dry_run=False), or a dry run on SHUFFLED labels
    that may be cut to some arms, some years and the last `train_tail`
    training fights. Returns (result dict, per-fight rows)."""
    from experiments import model_compare as mc
    timing = {}
    t_all = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        t0 = time.time()
        inputs = load_inputs(tmp)
        raw, rounds = inputs["raw"], inputs["rounds"]
        per_corner, status, supply_info = supply(raw, rounds, verbose)
        timing["supply"] = round(time.time() - t0, 1)
        t0 = time.time()
        frame = frames(raw, per_corner, verbose)
        timing["frames"] = round(time.time() - t0, 1)
        arm_cols, run_groups = arm_columns(frame, status)
        if arms is not None:
            arm_cols = {k: v for k, v in arm_cols.items() if k == "baseline" or k in arms}
        rows = held_out(frame, inputs["odds_path"])
        priced = int(np.isfinite(rows["p_market"]).sum())
        if not dry_run and (len(rows) != HELD_OUT_FIGHTS or priced != PRICED_FIGHTS):
            raise SystemExit(f"held out {len(rows)} fights, {priced} priced; the plan registered "
                             f"{HELD_OUT_FIGHTS} and {PRICED_FIGHTS}")
        y = frame["y"]
        if dry_run:
            y = np.random.default_rng(DRY_RUN_LABEL_SEED).permutation(y)
        log, preds = [], {}
        t0 = time.time()
        for arm, cols in arm_cols.items():
            if verbose:
                print(f"\n  {arm}: {len(cols)} features", flush=True)
            preds[arm] = predict(frame, cols, y, fitter=mc.fit_symmetric,
                                 predictor=mc.predict_symmetric, verbose=verbose, log=log,
                                 arm=arm, train_tail=train_tail, years=tuple(years))
        timing["fits"] = round(time.time() - t0, 1)

    base = preds["baseline"]
    for arm, out in preds.items():
        if not np.array_equal(out["fight_id"].astype(str).to_numpy(),
                              base["fight_id"].astype(str).to_numpy()):
            raise RuntimeError(f"arm {arm} was not scored on the baseline's fights")
    scored = base[["fight_id", "date", "year", "event", "red", "blue", "red_prior_bouts",
                   "blue_prior_bouts", "y", "train_rows"]].copy()
    scored["fight_id"] = scored["fight_id"].astype(str)
    scored = scored.merge(rows[["fight_id", "p_market", "is_5rnd"]], on="fight_id",
                          how="left", validate="one_to_one")
    for arm, out in preds.items():
        scored[f"p_{arm}"] = out["p_model"].to_numpy(float)

    t0 = time.time()
    results = {}
    for arm in arm_cols:
        if arm == "baseline":
            continue
        model = compare(scored, arm)
        blended = compare_blend(scored, arm)
        results[arm] = {"model": model, "blend": blended, "rule": passes(model, blended),
                        "secondary": secondaries(scored, arm)}
    timing["scoring"] = round(time.time() - t0, 1)
    timing["total"] = round(time.time() - t_all, 1)
    groups_of = {g: [g] for g in run_groups}
    groups_of["ALL"] = list(run_groups)
    result = {
        "generated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dry_run": bool(dry_run),
        "inputs": {k: {"path": v[0], "sha256": v[1], "commit": v[2],
                       "read_from": inputs["sources"][k]} for k, v in INPUTS.items()},
        "modules": supply_info,
        "status": {g: status.get(g) for g in SINGLE_ARMS},
        "arms": {arm: {"groups": groups_of.get(arm, []), "features": len(cols),
                       "candidate_columns": cols[N_BASE:]} for arm, cols in arm_cols.items()},
        "held_out": {"years": list(years), "fights": int(len(scored)),
                     "priced": int(np.isfinite(scored["p_market"]).sum()),
                     "events": int(scored["event"].nunique()),
                     "by_year": {str(k): int(v) for k, v in scored["year"].value_counts().sort_index().items()}},
        "coverage": coverage(frame, scored, {g: frame["groups"][g] for g in run_groups}),
        "seeds": {"model": MODEL_SEED, "bootstrap": BOOT_SEED},
        "alpha": ALPHA, "family": FAMILY, "draws": DRAWS, "blend_margin": BLEND_MARGIN,
        "fits": log, "results": results, "verdict": select(results) if results else None,
        "seconds": timing,
    }
    if dry_run:
        result["note"] = ("DRY RUN on SHUFFLED labels: it proves the runner executes and times "
                          "it. Every number in it is noise and none is a result.")
        result["train_tail"] = train_tail
    return result, scored


def main(argv=None):
    parser = argparse.ArgumentParser(description="the pre-registered candidate-features test")
    parser.add_argument("--dry-run", action="store_true",
                        help="SHUFFLED labels: proves the runner executes and times it; never a result")
    parser.add_argument("--out", help="dry run only: where its JSON goes")
    parser.add_argument("--years", help="dry run only: held-out years, comma-separated")
    parser.add_argument("--arms", help="dry run only: arms besides the baseline, comma-separated")
    parser.add_argument("--train-tail", type=int,
                        help="dry run only: fit each year on its last N training fights")
    args = parser.parse_args(argv)
    if not args.dry_run:
        if args.out or args.years or args.arms or args.train_tail:
            raise SystemExit("the registered run takes no options; they are for --dry-run")
        for path in (OUT, ROWS_OUT):
            if path.exists():
                print(f"{path.name} already holds the registered run's result; nothing run.")
                return 1
        registered = check_plan()
        print(f"plan sha256 {registered['sha256'][:12]} registered {registered['registered_at']}")
        result, scored = run()
        result["plan_sha256"] = registered["sha256"]
        result["plan_registered_at"] = registered["registered_at"]
        result["plan"] = plan_text()
        for path in (OUT, ROWS_OUT):
            if path.exists():
                raise SystemExit(f"{path.name} appeared during the run; not overwritten")
        scored.to_csv(ROWS_OUT, index=False, float_format="%.6f", compression="gzip")
        OUT.write_text(json.dumps(result, indent=1, default=float) + "\n")
        print(f"\n  {'arm':<6}{'model delta':>12}{'interval':>22}{'blend delta':>13}"
              f"{'interval':>22}  rule")
        for arm, r in result["results"].items():
            m = r["model"]["delta"]["log_loss"]
            b = r["blend"]["delta"]["log_loss"] if r["blend"] else None
            print(f"  {arm:<6}{m['mean']:>+12.4f}  [{m['low']:+.4f}, {m['high']:+.4f}]"
                  + (f"{b['mean']:>+13.4f}  [{b['low']:+.4f}, {b['high']:+.4f}]" if b else " " * 35)
                  + f"  a={'pass' if r['rule']['a'] else 'fail'} b={'pass' if r['rule']['b'] else 'fail'}")
        for g, st in result["status"].items():
            if st != "run":
                print(f"  {g}: {st}")
        v = result["verdict"] or {}
        print(f"\nVERDICT: ship {v.get('ship') or 'nothing'}; passed {v.get('passed', [])}; "
              f"confirm later {v.get('confirm_later', [])}")
        print(f"wrote {OUT.name} and {ROWS_OUT.name}")
        return 0
    if not args.out:
        raise SystemExit("--dry-run needs --out (a scratch path), never the registered result")
    out = Path(args.out).resolve()
    if out in (OUT.resolve(), ROWS_OUT.resolve()):
        raise SystemExit("a dry run never writes the registered result's file")
    if out.exists():
        raise SystemExit(f"{out} exists; a dry run does not overwrite")
    check_plan()
    years = tuple(int(y) for y in args.years.split(",")) if args.years else HELD_OUT_YEARS
    arms = tuple(a.strip() for a in args.arms.split(",")) if args.arms else None
    result, _ = run(dry_run=True, arms=arms, years=years, train_tail=args.train_tail)
    out.write_text(json.dumps(result, indent=1, default=float) + "\n")
    # timing only: every metric of a shuffled-label run is noise
    print(f"\nDRY RUN (shuffled labels) wrote {out}")
    print(f"  seconds: {result['seconds']}")
    for fit in result["fits"]:
        print(f"  fit {fit['arm']:<9} through {fit['trained_through']} on {fit['train_rows']:,} "
              f"fights: {fit['seconds']}s (xgb {fit['xgb_best_iteration']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
