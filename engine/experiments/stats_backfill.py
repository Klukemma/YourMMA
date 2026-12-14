"""Ship test for the per-fight statistics backfill (sync_greco.py).

The Kaggle archive stopped at 2026-08-08. Every UFC bout since is a
provisional row from Wikipedia (sync_wiki.py): result only, NaN in every
strike, takedown and control column. sync_greco.py can fill those columns
from Greco1899/scrape_ufc_stats, a GPL-3.0 scrape of UFCStats. Its own gates
check that the numbers are right. This experiment asks the other question:
does the model predict at least as well with a bout's statistics present as
with them blank? career_stats leaves a blank bout out of every rate, so a
fighter's rates then describe their career before the outage. Filling the
blanks moves the features of every later bout of every fighter who fought
during it, and nothing guarantees that helps.

PRE-REGISTERED PLAN - written 2026-12-14, before any replay run, and reported
unchanged.

What was already seen. This is a re-test, read as such:
  * A 16-week pilot of this replay, run by the audit of the source whose
    files are gone: intact minus blanked log loss +0.0008 [-0.0138,
    +0.0152] on 119 fights. Its numbers are not re-used.
  * Sizing, before this plan, with no model fitted and no outcome read:
    blanking each block below and counting the valid fights whose
    as-listed winner features moved (centres frozen) gave 269 (2023), 268
    (2024), 269 (2025) and 108 (2026), about 914 in all.

Archive. engine/data/UFC_with_mmr_rebuilt_dedup.csv as committed at
registration, sha256 f93370eff7158f8a5293c05a1849fe89b0918614b724a98275ad344c8d184af1
(commit 7498fe8), less every row whose fight_id starts 'wiki_': the 8,587
Kaggle rows, through 2026-08-08. A run on other bytes refuses. Nothing from
Greco1899 enters this test: it measures what the archive's own statistics
are worth, and the 145 bouts of 2025-09-13 to 2025-12-06 that never had a
breakdown stay exactly as they are in both arms.

Blanked columns. The 72 per-bout statistic columns a provisional row lacks
and sync_greco.py fills, for both corners: kd, sig_str_landed,
sig_str_atmpted, total_str_landed, total_str_atmpted, td_landed,
td_atmpted, sub_att, ctrl; head, body, leg, dist, clinch and ground
landed and atmpted; and the derived percentages of schema_map
(accuracy_columns, share_columns). Nothing else moves: results, ratings,
records, profiles, division and dates stay as they are.

Blocks and the outage. Four walk-forward blocks, the calendar years 2023,
2024, 2025 and 2026 (2026 ends 2026-08-08). In block Y the simulated outage
starts on 1 January of Y and runs to the block's end. Every bout dated in
Y has its 72 columns set to NaN. That is an extended outage: 31 to 52 weeks,
against the pilot's 16 and the real outage's 18 (2026-08-15 to
2026-12-12). One blanked archive per block. The other blocks stay intact.

Features. Intact: feature_frame.build on the archive rows. Blanked:
feature_frame.build on block Y's blanked rows with
centres = the intact build's INTERACTION_CENTRES, the way a live build
freezes them, so a feature moves only through the bouts that lost their
statistics. For each build, the winner features (feature_cols_winner) of
the valid rows (target_win present). The swapped orientation is
corner_swap.swapped_matrix on the same build. The two are joined by
model_compare.paired.

Model. The shipped recipe, model_compare.fit_symmetric and
predict_symmetric. For block Y it is fitted once, on the INTACT paired
rows of the valid fights dated before 1 January of Y (model_compare's
walk-forward split; seed 42). Both arms are scored by the same fitted
models, so only the features differ. A real outage would also put blank
rows into later years' training sets. That is not simulated.

Affected fights. A valid fight of block Y whose paired feature row (either
orientation) differs between the two builds: numpy.isclose, rtol 1e-9,
atol 1e-12, NaN equal to NaN. An unaffected fight scores the same in both
arms and is left out. If fewer than 500 fights are affected over the four
blocks, the verdict is INCONCLUSIVE and the backfill does not ship.

Metric. For each affected fight, d = log loss(y, p_intact) - log loss(y,
p_blanked), from model_compare.log_loss_rows (probabilities clipped to
[0.001, 0.999]). y is 1 when the red corner won and p is the red corner's
probability. The statistic is the mean of d over the affected fights of
all four blocks, pooled. Negative means the statistics help.

Interval. An event bootstrap: model_compare.bootstrap_interval with
groups = event_name, 4,000 draws, seed 0, alpha 0.05 (the 2.5th and 97.5th
percentiles of the resampled mean).

Ship rule (non-inferiority, a single test with no family correction). SHIP
if the mean of d is <= 0 AND the upper 95% bound is <= +0.010. Otherwise
DO NOT SHIP. This rule only decides whether filled statistics may enter the
archive. sync_greco.py's gate (a) (overlap with Kaggle) and gate (b)
(per-row invariants) must pass as well, and a pass here does not waive
them.

Reported, never a bar: each block's own mean and interval; the
fighter-resampled interval (model_compare.bootstrap_interval_fighters);
Brier and accuracy deltas; the mean absolute probability shift; the
structural count of affected fights (a corner with an earlier bout in the
block) beside the feature-diff count.

Caveats stated before the run. The models are up to a year staler than
production, the same in both arms. Freezing the centres isolates the lost
statistics from a shift in the frame's means, which a production refit on
blank rows would also see. The 2026 block is seven months long. The 0.010
margin is wide against the gains this project usually measures (0.002 to
0.005), so a pass says the statistics do not measurably hurt, not that they
help. The pilot was seen before this plan was written.

POST-REGISTRATION NOTES - none yet; added after the first run, below this
line, without changing anything above it.

    nice -n 10 python engine/experiments/stats_backfill.py
"""

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ENGINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENGINE))

HERE = Path(__file__).resolve().parent
OUT = Path(__file__).with_suffix(".json")
PLAN_FILE = Path(__file__).with_name("stats_backfill_plan.sha256")
ARCHIVE = ENGINE / "data" / "UFC_with_mmr_rebuilt_dedup.csv"
ARCHIVE_SHA256 = "f93370eff7158f8a5293c05a1849fe89b0918614b724a98275ad344c8d184af1"

PLAN_START = "PRE-REGISTERED PLAN"
PLAN_END = "POST-REGISTRATION NOTES"
BLOCKS = (2023, 2024, 2025, 2026)
DRAWS = 4000
SEED = 0
ALPHA = 0.05
MARGIN = 0.010
MIN_AFFECTED = 500
RTOL, ATOL = 1e-9, 1e-12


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
    moved since. Returns {"sha256", "registered_at", ...}."""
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
              "note": "sha256 of stats_backfill.plan_text(), written before the first run; "
                      "main() refuses to run if the section changes"}
    path.write_text(json.dumps(stored, indent=1) + "\n")
    return stored


def main(argv=None):
    check_plan()
    raise SystemExit("the replay is not implemented yet: only the plan is registered")


if __name__ == "__main__":
    main()
