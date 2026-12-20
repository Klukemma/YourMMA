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

    python engine/experiments/candidate_features.py
"""

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ENGINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENGINE))

PLAN_FILE = Path(__file__).with_name("candidate_features_plan.sha256")
PLAN_START = "PRE-REGISTERED PLAN"
PLAN_END = "POST-REGISTRATION NOTES"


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
