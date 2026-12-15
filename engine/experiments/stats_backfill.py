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

POST-REGISTRATION NOTES - added after the first run. Nothing above this line
changed: its sha256 is in stats_backfill_plan.sha256, and main() refuses to
run if it moves.

  * Order. The plan and its sha256 (registered 2026-12-14T19:32:14Z) were
    committed and pushed alone (2360e6c) before the replay was written. The
    replay was committed (6ea592c) before its first and only run. The run
    read the registered archive bytes (sha256 f93370ef..., taken from git
    at 7498fe8), because the working copy held the dry-run backfill at the
    time. It took 526 s.
  * RESULT. 914 affected fights over 114 events: 269 (2023), 268 (2024),
    269 (2025) and 108 (2026), the sizing counts. Log loss is 0.6410 intact
    and 0.6426 blanked. Intact minus blanked is -0.0016 [-0.0083, +0.0050]
    (event bootstrap, 4,000 draws, seed 0). The mean is <= 0 and the upper
    bound, +0.0050, is <= +0.010. VERDICT: SHIP, by the rule as written.
  * Secondaries, never a bar. Fighter interval [-0.0064, +0.0032]. Brier
    -0.0007 [-0.0039, +0.0024]. Accuracy +0.9 points [-1.1, +2.8]. Mean
    absolute probability shift 0.033.
  * By block (event intervals): 2023 +0.0010 [-0.0139, +0.0150]; 2024
    -0.0049 [-0.0156, +0.0061]; 2025 -0.0065 [-0.0189, +0.0053]; 2026
    +0.0121 [-0.0001, +0.0271], fighter interval [+0.0006, +0.0244]. The
    2026 block points the other way. It is the shortest block (108 fights,
    18 events) and the nearest to the outage being backfilled, and on it the
    statistics made the predictions worse by about as much as the pooled
    margin allows. It is one of four blocks read after the fact and
    re-decides nothing. It does mean the pass says only what the plan said
    it would: the statistics do not measurably hurt on the pooled bar, not
    that they help. The graded live picks (grade.py) on cards that read the
    backfilled rows are the place to watch it.
  * Counts. Fights affected but with no earlier bout in the block under the
    same normalised name, so moved through another fighter's history: 4, 3,
    1 and 1 by block. Fights with such a bout that did not move: 1, 1, 0 and
    0. Later fights the blanking moved outside its own block, not scored by
    design: 1,148, 737, 291 and 0.
  * The 16-week pilot read +0.0008 [-0.0138, +0.0152] on 119 fights. This
    replay's pooled interval is about half as wide.

    nice -n 10 python engine/experiments/stats_backfill.py
"""

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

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


# --------------------------------------------------------------------------
# rows
# --------------------------------------------------------------------------

def blanked_columns():
    """The 72 columns of the plan: sync_greco.STAT_COLUMNS."""
    import sync_greco
    cols = list(sync_greco.STAT_COLUMNS)
    if len(cols) != 72:
        raise RuntimeError(f"the plan blanks 72 columns, sync_greco names {len(cols)}")
    return cols


def load_archive(path=ARCHIVE, expected=ARCHIVE_SHA256):
    """The registered archive's Kaggle rows. Refuses other bytes."""
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if expected and digest != expected:
        raise SystemExit(f"{Path(path).name} is not the registered archive "
                         f"({digest[:12]} against {expected[:12]}): check out commit 7498fe8's "
                         f"copy and pass it with --archive")
    raw = pd.read_csv(path, low_memory=False)
    return raw[~raw["fight_id"].astype(str).str.startswith("wiki_")].reset_index(drop=True)


def blank(raw, year, columns):
    """The archive with every bout of `year` stripped of its statistics."""
    out = raw.copy()
    out.loc[pd.to_datetime(out["date"]).dt.year == year, columns] = np.nan
    return out


def frame(raw, centres=None):
    """Valid rows, both orientations of the winner features (model_compare
    .paired) and the labels - symmetry.frames' frame, with the interaction
    centres frozen when `centres` is given."""
    import corner_swap
    import feature_frame
    from experiments import model_compare as mc
    built = feature_frame.build(raw, centres=centres, verbose=False)
    cols = built["feature_cols_winner"]
    ufc = built["ufc"].copy()
    valid = ufc["target_win"].notna().to_numpy()
    X = pd.DataFrame(built["X"][cols]).loc[valid].reset_index(drop=True).astype(float)
    X_swap = corner_swap.swapped_matrix(raw, built)[cols]
    X_swap = X_swap.loc[valid].reset_index(drop=True).astype(float)
    ufc = ufc.loc[valid].reset_index(drop=True)
    ufc["date"] = pd.to_datetime(ufc["date"])
    return {"ufc": ufc, "X": mc.paired(X, X_swap), "y": ufc["target_win"].to_numpy(float),
            "centres": built["INTERACTION_CENTRES"], "features": list(cols)}


def changed_rows(a, b):
    """Rows of two paired matrices that differ anywhere (NaN equal to NaN)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return ~np.isclose(a, b, rtol=RTOL, atol=ATOL, equal_nan=True).all(axis=1)


def structural(ufc, mask):
    """Fights of the block (`mask`) where a corner had an earlier bout in it."""
    from name_resolution import norm_name
    seen, out = {}, np.zeros(len(ufc), dtype=bool)
    dates = ufc["date"].to_numpy()
    for i in np.flatnonzero(mask):
        for c in "rb":
            seen.setdefault(norm_name(ufc.at[i, f"{c}_name"]), []).append(dates[i])
    for i in np.flatnonzero(mask):
        out[i] = any(any(d < dates[i] for d in seen[norm_name(ufc.at[i, f"{c}_name"])])
                     for c in "rb")
    return out


# --------------------------------------------------------------------------
# the replay
# --------------------------------------------------------------------------

def replay(raw, *, blocks=BLOCKS, verbose=True, fit=None, predict=None):
    """Per-fight rows for every affected fight of every block:
    block, fight_id, event, red, blue, y, p_intact, p_blanked."""
    from experiments import model_compare as mc
    fit = fit or mc.fit_symmetric
    predict = predict or mc.predict_symmetric
    columns = blanked_columns()
    t0 = time.time()
    intact = frame(raw)
    if verbose:
        print(f"  intact frame: {len(intact['ufc']):,} valid fights x "
              f"{len(intact['features'])} features x 2 ({time.time() - t0:.0f}s)", flush=True)
    years = intact["ufc"]["date"].dt.year.to_numpy()
    X = intact["X"].to_numpy(float)
    rows, blocks_out = [], {}
    for year in blocks:
        t1 = time.time()
        train, test = years < year, years == year
        models = fit(X[train], intact["y"][train], intact["ufc"]["date"][train])
        _, p_intact = predict(models, X[test])
        blanked = frame(blank(raw, year, columns), centres=intact["centres"])
        if not np.array_equal(blanked["ufc"]["fight_id"].astype(str).to_numpy(),
                              intact["ufc"]["fight_id"].astype(str).to_numpy()):
            raise RuntimeError("the blanked frame's rows are not the intact frame's")
        if not np.array_equal(blanked["y"], intact["y"]):
            raise RuntimeError("blanking moved a label")
        XB = blanked["X"].to_numpy(float)
        _, p_blanked = predict(models, XB[test])
        moved = changed_rows(X, XB)
        outside = int((moved & ~test).sum())
        idx = np.flatnonzero(test)
        affected = moved[idx]
        block = intact["ufc"].iloc[idx]
        struct = structural(intact["ufc"], test)[idx]
        part = pd.DataFrame({
            "block": year, "fight_id": block["fight_id"].astype(str).to_numpy(),
            "date": block["date"].to_numpy(), "event": block["event_name"].to_numpy(),
            "red": block["r_name"].to_numpy(), "blue": block["b_name"].to_numpy(),
            "y": intact["y"][idx], "p_intact": np.asarray(p_intact, float),
            "p_blanked": np.asarray(p_blanked, float), "affected": affected,
            "structural": struct})
        rows.append(part)
        blocks_out[year] = {"fights": int(len(idx)), "affected": int(affected.sum()),
                            "structural": int(struct.sum()),
                            "structural_and_affected": int((struct & affected).sum()),
                            "moved_outside_block": outside,
                            "train_fights": int(train.sum()),
                            "seconds": round(time.time() - t1, 1)}
        if verbose:
            print(f"  {year}: trained on {train.sum():,}, {len(idx)} fights, "
                  f"{int(affected.sum())} affected ({time.time() - t1:.0f}s)", flush=True)
    return pd.concat(rows, ignore_index=True), blocks_out


def score(rows):
    """The registered comparison on the affected fights: intact minus
    blanked (model_compare.compare, the blanked arm as baseline)."""
    from experiments import model_compare as mc
    hit = rows[rows["affected"]]
    out = mc.compare(hit["y"], hit["p_blanked"], hit["p_intact"], hit["event"],
                     red=hit["red"], blue=hit["blue"], alpha=ALPHA, draws=DRAWS, seed=SEED,
                     label_base="blanked", label_cand="intact")
    out["mean_abs_shift"] = float(np.mean(np.abs(hit["p_intact"] - hit["p_blanked"])))
    return out


def verdict(primary, n_affected):
    ll = primary["delta"]["log_loss"]
    if n_affected < MIN_AFFECTED:
        return "INCONCLUSIVE"
    return "SHIP" if (ll["mean"] <= 0 and ll["event_high"] <= MARGIN) else "DO NOT SHIP"


def main(argv=None):
    parser = argparse.ArgumentParser(description="stats backfill ship test")
    parser.add_argument("--archive", default=str(ARCHIVE),
                        help="the registered archive's bytes (sha256 checked)")
    parser.add_argument("--out", default=str(OUT),
                        help="where the result goes; the registered run's file is never replaced")
    args = parser.parse_args(argv)
    out = Path(args.out)
    if out.exists():
        # the plan registers one run: its result is not written over
        print(f"{out.name} already holds the registered run's result; nothing run.")
        return 1
    registered = check_plan()
    print(f"plan sha256 {registered['sha256'][:12]} registered {registered['registered_at']}")
    raw = load_archive(Path(args.archive))
    print(f"archive: {len(raw):,} Kaggle rows through {pd.to_datetime(raw['date']).max().date()}")
    t0 = time.time()
    rows, blocks = replay(raw)
    primary = score(rows)
    for year in BLOCKS:
        part = rows[rows["block"] == year]
        if part["affected"].any():
            blocks[year]["compare"] = score(part)
    n = int(rows["affected"].sum())
    ruling = verdict(primary, n)
    ll = primary["delta"]["log_loss"]
    print(f"\nPRIMARY: {n} affected fights, {primary['events']} events")
    print(f"  log loss intact {primary['intact']['log_loss']:.4f}, blanked "
          f"{primary['blanked']['log_loss']:.4f}")
    print(f"  intact - blanked {ll['mean']:+.4f} [{ll['event_low']:+.4f}, {ll['event_high']:+.4f}] "
          f"(event bootstrap, {DRAWS} draws); fighter [{ll['fighter_low']:+.4f}, "
          f"{ll['fighter_high']:+.4f}]")
    for year in BLOCKS:
        b = blocks[year]
        c = b.get("compare")
        if c:
            d = c["delta"]["log_loss"]
            print(f"  {year}: {b['affected']} affected of {b['fights']}: {d['mean']:+.4f} "
                  f"[{d['event_low']:+.4f}, {d['event_high']:+.4f}]")
    print(f"\nVERDICT: {ruling}  (ship if mean <= 0 and upper 95% <= +{MARGIN:.3f}, "
          f"with {MIN_AFFECTED}+ affected fights)")
    out.write_text(json.dumps({
        "generated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "plan": __doc__, "plan_sha256": registered["sha256"],
        "plan_registered_at": registered["registered_at"],
        "archive_sha256": ARCHIVE_SHA256, "blocks": {str(k): v for k, v in blocks.items()},
        "draws": DRAWS, "seed": SEED, "alpha": ALPHA, "margin": MARGIN,
        "min_affected": MIN_AFFECTED, "affected": n, "primary": primary,
        "verdict": ruling, "seconds": round(time.time() - t0, 1)}, indent=1, default=float) + "\n")
    print(f"wrote {out.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
