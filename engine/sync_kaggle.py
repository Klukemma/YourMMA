"""Pull the UFC dataset from Kaggle and merge new fights into the local CSV.

    python engine/sync_kaggle.py inspect     # download, report schema, change nothing
    python engine/sync_kaggle.py sync        # merge new fights and rate them
    python engine/sync_kaggle.py sync --dry-run

Source: https://www.kaggle.com/datasets/neelagiriaditya/ufc-datasets-1994-2025

Auth: set KAGGLE_API_TOKEN, or put the token in ~/.kaggle/access_token.
Never commit the token - this repository is public.

New fights are rated by continuing each fighter's existing TrueSkill series
(see ratings.extend), so rows already in the file keep the exact values the
model was trained on.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import schema_map
from ratings import DEFAULT, extend
from transform import carry_forward_records, fix_units, transform

DATASET = "neelagiriaditya/ufc-datasets-1994-2025"
ENGINE_DIR = Path(__file__).resolve().parent
DATA_DIR = ENGINE_DIR / "data"
LOCAL_CSV = Path(os.environ.get("UFC_CSV", DATA_DIR / "UFC_with_mmr_rebuilt_dedup.csv"))

# Columns the model cannot work without.
KEY_COLUMNS = ["date", "event_name", "r_name", "b_name", "winner"]
RATING_COLUMNS = ["r_mu_pre", "r_sigma_pre", "r_mmr_pre",
                  "b_mu_pre", "b_sigma_pre", "b_mmr_pre"]


def _have_token():
    return bool(os.environ.get("KAGGLE_API_TOKEN")) or (Path.home() / ".kaggle" / "access_token").exists()


def download(dest):
    """Download and unzip the dataset. Returns the directory it landed in."""
    if not _have_token():
        sys.exit("No Kaggle credentials. Set KAGGLE_API_TOKEN or write "
                 "~/.kaggle/access_token, then retry.")
    if shutil.which("kaggle") is None:
        sys.exit("The kaggle CLI is not installed. pip install kaggle")
    dest.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {DATASET} ...")
    result = subprocess.run(
        ["kaggle", "datasets", "download", "-d", DATASET, "-p", str(dest), "--unzip"],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        sys.exit(f"Kaggle download failed:\n{result.stdout}\n{result.stderr}")
    files = sorted(dest.rglob("*.csv"))
    if not files:
        sys.exit(f"No CSV found in the download. Contents: {list(dest.iterdir())}")
    return files


def series_is_datelike(series):
    """Cheap check: does this column parse as dates?"""
    sample = series.dropna().head(20)
    if sample.empty or sample.dtype.kind in 'if':
        return False
    try:
        return pd.to_datetime(sample, errors='coerce', format='mixed').notna().mean() > 0.8
    except Exception:
        return False


def cmd_inspect(args):
    """Dump enough of the upstream schema to design a join against our layout.

    The upstream dataset is relational (event / fight / fighter / round tables)
    while the local file is one wide row per bout, so this prints every column
    of every table with sample values, not just a column diff.
    """
    with tempfile.TemporaryDirectory() as tmp:
        files = download(Path(tmp))
        local = pd.read_csv(LOCAL_CSV, low_memory=False, nrows=3)

        print(f"\nLOCAL: {LOCAL_CSV.name}")
        print(f"  {len(local.columns)} columns, one row per bout")
        print(f"  key columns: {KEY_COLUMNS}")

        for f in sorted(files):
            df = pd.read_csv(f, low_memory=False)
            print("\n" + "=" * 72)
            print(f"{f.name}   {len(df):,} rows x {len(df.columns)} columns")
            print("-" * 72)
            for col in df.columns:
                sr = df[col]
                sample = [str(x)[:26] for x in sr.dropna().head(2).tolist()]
                print(f"  {col:<26} {str(sr.dtype):<8} nulls={sr.isna().mean():5.1%} "
                      f"uniq={sr.nunique():<7} {sample}")
            ids = [c for c in df.columns if c.lower().endswith('id')]
            dates = [c for c in df.columns if 'date' in c.lower() or series_is_datelike(df[c])]
            if ids:
                print(f"  -> id-like   : {ids}")
            if dates:
                print(f"  -> date-like : {dates}")

        print("\n" + "=" * 72)
        print("Next: decide which tables join to reproduce one wide row per bout.")
        print("COLUMN_MAP alone is not enough for a relational source.")


# Positional strike columns: upstream keeps a "sig" token that local drops.
#   local     r_head_landed
#   upstream  r_total_sig_str_landed_head
_POSITIONS = {'head', 'body', 'leg', 'dist', 'clinch', 'ground'}

# Tokens that carry no meaning for matching, only house style.
_NOISE = {'total', 'str', 'fighter', 'inches', 'lbs', 'seconds', 'no'}

_SYNONYM = {
    'atmp': 'atmpted', 'attempted': 'atmpted', 'attempts': 'atmpted',
    'success': 'landed', 'distance': 'dist', 'slpm': 'splm',
    'percent': 'per', 'pct': 'per', 'rnd': 'round',
}


def _canon(col):
    """Reduce a column name to a comparable token set."""
    tokens = [_SYNONYM.get(t, t) for t in str(col).lower().split('_')]
    tokens = [t for t in tokens if t and t not in _NOISE]
    # A positional breakdown column is already unambiguous without "sig".
    if _POSITIONS & set(tokens):
        tokens = [t for t in tokens if t != 'sig']
    return frozenset(tokens)


def cmd_propose_map(args):
    """Emit a candidate COLUMN_MAP by matching upstream columns to local ones.

    Prints only the proposal and the unmatched local columns, so the output is
    reviewable. Nothing is written - the mapping is committed by hand after
    checking it.
    """
    local = pd.read_csv(LOCAL_CSV, low_memory=False, nrows=5)
    local_cols = list(local.columns)

    with tempfile.TemporaryDirectory() as tmp:
        files = {f.name: pd.read_csv(f, low_memory=False, nrows=200)
                 for f in download(Path(tmp))}

    wide = files.get('master.csv')
    if wide is None:
        sys.exit(f"master.csv not found. Got: {list(files)}")

    remote_cols = list(wide.columns)
    remote_by_canon = {}
    for rc in remote_cols:
        remote_by_canon.setdefault(_canon(rc), []).append(rc)

    exact, canon, unmatched = {}, {}, []
    for lc in local_cols:
        if lc in remote_cols:
            exact[lc] = lc
            continue
        hits = remote_by_canon.get(_canon(lc), [])
        if len(hits) == 1:
            canon[hits[0]] = lc
        else:
            unmatched.append((lc, hits))

    print(f"\nmaster.csv: {len(wide.columns)} columns   local: {len(local_cols)} columns")
    print(f"identical names      : {len(exact)}")
    print(f"matched by meaning   : {len(canon)}")
    print(f"unmatched local cols : {len(unmatched)}")

    print("\n# --- proposed COLUMN_MAP (kaggle_name -> local_name) ---")
    print("COLUMN_MAP = {")
    for rc, lc in sorted(canon.items(), key=lambda kv: kv[1]):
        print(f'    {rc!r}: {lc!r},')
    print("}")

    print("\n# --- local columns with no confident source ---")
    for lc, hits in unmatched:
        note = f"  ambiguous: {hits}" if hits else ""
        print(f"    {lc}{note}")

    print("\n# --- every master.csv column, for writing the map by hand ---")
    print(sorted(remote_cols))

    print("\n# --- upstream columns we would not use ---")
    used = set(exact) | set(canon)
    print(sorted(c for c in remote_cols if c not in used))

    for name in ('fighter.csv', 'event.csv'):
        if name in files:
            print(f"\n# --- {name} columns ---")
            print(sorted(files[name].columns))


# Fill this in once `inspect` shows the upstream names. {kaggle_name: local_name}
COLUMN_MAP = {}


def _normalise(df):
    if COLUMN_MAP:
        df = df.rename(columns=COLUMN_MAP)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    return df.dropna(subset=["date"])


def _fight_key(df):
    """Identity for a bout, so re-running sync cannot duplicate rows."""
    return (df["date"].dt.strftime("%Y-%m-%d") + "|"
            + df["r_name"].astype(str).str.strip().str.lower() + "|"
            + df["b_name"].astype(str).str.strip().str.lower())


def _load_upstream(tmpdir):
    """Download and return {filename: DataFrame}."""
    return {f.name: pd.read_csv(f, low_memory=False) for f in download(Path(tmpdir))}


def _excluded_fight_ids(tables):
    """fight_ids upstream flagged as incompletely parsed.

    scrape_error.csv records PartialFightParse failures. Importing those rows
    would add bouts with missing round data, which reads as a real zero to
    every downstream feature.
    """
    errors = tables.get('scrape_error.csv')
    if errors is None or 'entity_id' not in errors.columns:
        return set()
    unresolved = errors
    if 'resolved' in errors.columns:
        unresolved = errors[errors['resolved'].fillna(0).astype(int) == 0]
    if 'entity_type' in unresolved.columns:
        unresolved = unresolved[unresolved['entity_type'].astype(str) == 'fight']
    return set(unresolved['entity_id'].dropna().astype(str))



# Ratings sit on a continuous per-fighter series and the win/loss records are
# point-in-time, both computed from local history rather than from any single
# upstream row. A repair must not touch either.
PROTECTED_FROM_REPAIR = (set(schema_map.RATING_COLUMNS)
                         | set(schema_map.CARRIED_FORWARD)
                         | {"date", "r_name", "b_name"})

# Absence of this column is how a bout with no scraped statistics announces
# itself: it is recorded for every fight that has any statistics at all.
STAT_PROBE = "r_total_str_landed"


def blank_stat_rows(local, probe=STAT_PROBE):
    """Boolean mask of bouts whose measured statistics never arrived.

    A provisional row (sync_wiki.py) never had any. It is replaced whole by
    sync once upstream has the bout, never filled here: its corners were
    assigned by rating, so upstream's red-corner counts could land in the
    blue corner's columns.
    """
    if probe not in local.columns:
        return pd.Series(False, index=local.index)
    from sync_wiki import is_provisional
    return local[probe].isna() & ~is_provisional(local)


def repair_blank_stats(local, fresh, probe=STAT_PROBE):
    """Fill cells that are empty locally but present upstream.

    cmd_sync only ever appends: it takes the rows it has not seen and whose
    date is past the local cutoff, so a bout published before its statistics
    were scraped keeps its blanks permanently, even once upstream backfills
    them. That is how 145 fights between 2025-09-13 and 2025-12-06 ended up
    with no striking, takedown or control data at all.

    Only null cells are filled. A value that is already present is never
    overwritten, so nothing the ratings or any earlier analysis depend on can
    move underneath them.

    Returns (repaired, report).
    """
    mask = blank_stat_rows(local, probe)
    report = {"blank_rows": int(mask.sum()), "matched": 0,
              "cells_filled": 0, "rows_repaired": 0, "unmatched": []}
    if not mask.any():
        return local, report

    upstream = fresh.set_index(_fight_key(fresh))
    upstream = upstream[~upstream.index.duplicated(keep="first")]

    repaired = local.copy()
    keys = _fight_key(local)
    fillable = [c for c in local.columns
                if c in fresh.columns and c not in PROTECTED_FROM_REPAIR]

    for idx in local.index[mask]:
        key = keys.loc[idx]
        if key not in upstream.index:
            report["unmatched"].append(key)
            continue
        report["matched"] += 1
        source = upstream.loc[key]
        filled = 0
        for col in fillable:
            if pd.isna(repaired.at[idx, col]) and not pd.isna(source[col]):
                repaired.at[idx, col] = source[col]
                filled += 1
        report["cells_filled"] += filled
        if filled and not pd.isna(repaired.at[idx, probe]):
            report["rows_repaired"] += 1

    return repaired, report


def cmd_repair(args):
    """Re-fetch upstream and fill in bouts whose statistics never arrived."""
    local = pd.read_csv(LOCAL_CSV, low_memory=False)
    local["date"] = pd.to_datetime(local["date"], errors="coerce")

    mask = blank_stat_rows(local)
    print(f"Local: {len(local):,} fights, {int(mask.sum()):,} with no statistics")
    if not mask.any():
        print("Nothing to repair.")
        return
    blank_dates = local.loc[mask, "date"]
    print(f"  spanning {blank_dates.min().date()} -> {blank_dates.max().date()}")

    with tempfile.TemporaryDirectory() as tmp:
        tables = _load_upstream(tmp)
    master = tables.get("master.csv")
    if master is None:
        sys.exit(f"master.csv not found upstream. Got: {sorted(tables)}")

    fresh = transform(master, tables.get("fighter.csv"), tables.get("round.csv"))
    print(f"Kaggle: {len(fresh):,} fights through {fresh['date'].max().date()}")

    repaired, report = repair_blank_stats(local, fresh)
    print("")
    print(f"Blank rows        : {report['blank_rows']:,}")
    print(f"Matched upstream  : {report['matched']:,}")
    print(f"Fully repaired    : {report['rows_repaired']:,}")
    print(f"Cells filled      : {report['cells_filled']:,}")
    if report["unmatched"]:
        print(f"Not found upstream: {len(report['unmatched']):,}")
        for key in report["unmatched"][:10]:
            print(f"    {key}")

    if report["cells_filled"] == 0:
        print("")
        print("Upstream has no data for these bouts either; nothing written.")
        return

    still = int(blank_stat_rows(repaired).sum())
    print(f"Still blank after : {still:,}")

    if args.dry_run:
        print("")
        print("--dry-run: nothing written.")
        return

    backup = LOCAL_CSV.with_suffix(".backup-before-repair.csv")
    if not backup.exists():
        shutil.copy2(LOCAL_CSV, backup)
        print(f"Backed up to {backup.name}")
    repaired.to_csv(LOCAL_CSV, index=False)
    print(f"Wrote {LOCAL_CSV}")



# Words a professional-record column would be named with. The record counts
# bouts outside the UFC, so it cannot be recomputed from this dataset - if
# upstream does not carry it, a debutant's record is genuinely unavailable.
#
# Long words are matched anywhere in the name; short ones only as a whole
# token, because a substring test on them is useless - "nc" appears inside
# "stance", which is a profile column, not a record.
RECORD_SUBSTRINGS = ("win", "loss", "lose", "draw", "record", "no_contest")
RECORD_EXACT_TOKENS = ("nc", "w", "l", "d")


def record_like_columns(df):
    """Columns in a fighter table that could hold a professional record."""
    out = []
    for col in df.columns:
        low = str(col).lower()
        tokens = low.split("_")
        if any(w in low for w in RECORD_SUBSTRINGS) or \
                any(t in RECORD_EXACT_TOKENS for t in tokens):
            out.append(col)
    return out


def cmd_inspect_fighter(args):
    """Report fighter.csv alone, to settle whether records can be restored.

    carry_forward_records leaves a fighter it has never seen blank rather than
    assuming 0-0. The dataset as first committed had records for debutants, so
    they came from somewhere; this says whether that somewhere is still there.
    """
    with tempfile.TemporaryDirectory() as tmp:
        tables = _load_upstream(tmp)

    fighters = tables.get("fighter.csv")
    if fighters is None:
        print(f"fighter.csv not found upstream. Got: {sorted(tables)}")
        return

    print(f"fighter.csv   {len(fighters):,} rows x {len(fighters.columns)} columns")
    print("-" * 72)
    for col in fighters.columns:
        nulls = fighters[col].isna().mean()
        sample = fighters[col].dropna().head(2).tolist()
        print(f"  {str(col):<26} {str(fighters[col].dtype):<9} "
              f"nulls={nulls:6.1%}  {sample}")

    hits = record_like_columns(fighters)
    print("")
    print("=" * 72)
    if hits:
        print(f"Record-like columns present: {hits}")
        for col in hits:
            vals = fighters[col].dropna()
            print(f"  {col}: {len(vals):,} non-null, "
                  f"e.g. {vals.head(5).tolist()}")
        print("")
        print("A debutant's professional record can be restored from these.")
    else:
        print("No record-like column upstream.")
        print("Debutant records cannot be restored from this source; leaving")
        print("them blank is then the only honest option, and the non-UFC")
        print("history would have to come from elsewhere.")



# A column whose new values sit this many standard deviations from the
# existing ones is not drift, it is a different measurement. The reach bug
# scored 9.3 and the weight bug 5.6, while the largest genuine year-on-year
# move among real columns was 0.33, so the two are not close.
SHIFT_THRESHOLD = 2.0
MIN_ROWS_FOR_SHIFT = 30


def distribution_shift(existing, new, threshold=SHIFT_THRESHOLD):
    """Numeric columns whose new values look nothing like the existing ones.

    Renaming an upstream column straight across is silent when the units
    differ: r_reach_inches went into a centimetres column and 358 rows landed
    with a mean reach of 71.5 against 181.9 for every row before them. Nothing
    was null, nothing raised, and the sync committed it.

    Returns a list of dicts, worst first.
    """
    out = []
    for col in existing.columns:
        if col not in new.columns:
            continue
        if not pd.api.types.is_numeric_dtype(existing[col]):
            continue
        if not pd.api.types.is_numeric_dtype(new[col]):
            continue
        old_values = existing[col].dropna()
        new_values = new[col].dropna()
        if len(old_values) < MIN_ROWS_FOR_SHIFT or len(new_values) < MIN_ROWS_FOR_SHIFT:
            continue
        spread = float(old_values.std())
        if not np.isfinite(spread) or spread == 0:
            continue
        shift = (float(new_values.mean()) - float(old_values.mean())) / spread
        if abs(shift) >= threshold:
            out.append({"column": col, "shift": shift,
                        "existing_mean": float(old_values.mean()),
                        "new_mean": float(new_values.mean())})
    out.sort(key=lambda r: abs(r["shift"]), reverse=True)
    return out


def report_distribution_shift(shifts):
    print(f"\n::error::{len(shifts)} column(s) differ from existing rows by "
          f"{SHIFT_THRESHOLD}+ standard deviations:")
    for row in shifts:
        print(f"    {row['column']:<24} existing mean {row['existing_mean']:>10.2f}"
              f"   new mean {row['new_mean']:>10.2f}   ({row['shift']:+.1f} SD)")
    print("\n  This is what a unit or format mismatch looks like: the values are")
    print("  present and numeric, just measured differently. Check schema_map")
    print("  and transform before writing these rows.")
    print("  Pass --allow-shift if the change is real and expected.")



def cmd_fix_units(args):
    """Convert already-written imperial rows to metric. Needs no network."""
    local = pd.read_csv(LOCAL_CSV, low_memory=False)
    fixed, report = fix_units(local)
    print(f"Local: {len(local):,} fights")
    print(f"Rows in imperial units : {report['rows']:,}")
    if not report['rows']:
        print("Nothing to convert.")
        return
    print(f"Cells converted        : {report['cells']:,}")
    print(f"Columns                : {sorted(set(report['columns']))}")

    for col in ('r_reach', 'r_weight'):
        if col in local.columns:
            before = pd.to_numeric(local[col], errors='coerce').mean()
            after = pd.to_numeric(fixed[col], errors='coerce').mean()
            print(f"  {col:<10} mean {before:8.2f} -> {after:8.2f}")

    if args.dry_run:
        print("")
        print("--dry-run: nothing written.")
        return

    backup = LOCAL_CSV.with_suffix(".backup-before-units.csv")
    if not backup.exists():
        shutil.copy2(LOCAL_CSV, backup)
        print(f"Backed up to {backup.name}")
    fixed.to_csv(LOCAL_CSV, index=False)
    print(f"Wrote {LOCAL_CSV}")


def cmd_sync(args):
    local = pd.read_csv(LOCAL_CSV, low_memory=False)
    local['date'] = pd.to_datetime(local['date'], errors='coerce')
    # Results sync_wiki.py added while this dataset lagged. Upstream's rows
    # for the same bouts carry the statistics those lack, so they go, and
    # sync_wiki.py rebuilds whatever upstream still does not have.
    from sync_wiki import is_provisional
    provisional = is_provisional(local)
    if provisional.any():
        print(f"Dropping {int(provisional.sum())} provisional rows (sync_wiki.py rebuilds them)")
        local = local[~provisional].reset_index(drop=True)
    # Full-statistics rows sync_greco.py wrote in place of provisional ones.
    # They are not Kaggle's, so the cutoff is the Kaggle rows' own: Kaggle's
    # row replaces each one it now has, and the others stay (sync_wiki.py
    # puts them back in their bouts' places and refreshes their ratings).
    import sync_greco
    manifest_file = sync_greco.manifest_path(LOCAL_CSV)
    manifest = sync_greco.read_manifest(manifest_file)
    full = sync_greco.is_full(local, manifest)
    greco_rows = local[full].reset_index(drop=True)
    if full.any():
        print(f"Setting aside {int(full.sum())} full rows from {sync_greco.SOURCE_REPO}")
        local = local[~full].reset_index(drop=True)
    cutoff = local['date'].max()
    print(f"Local:  {len(local):,} fights through {cutoff.date()}")

    with tempfile.TemporaryDirectory() as tmp:
        tables = _load_upstream(tmp)

    master = tables.get('master.csv')
    if master is None:
        sys.exit(f"master.csv not found upstream. Got: {sorted(tables)}")

    rows = transform(master, tables.get('fighter.csv'), tables.get('round.csv'))
    print(f"Kaggle: {len(rows):,} fights through {rows['date'].max().date()}")

    skip = _excluded_fight_ids(tables)
    if skip and 'fight_id' in rows.columns:
        bad = rows['fight_id'].astype(str).isin(skip)
        if bad.any():
            print(f"  excluding {bad.sum():,} fights flagged as partially parsed upstream")
            rows = rows[~bad]

    known = set(_fight_key(local))
    new = rows[~_fight_key(rows).isin(known)]
    new = new[new['date'] > cutoff].copy()
    print(f"New fights: {len(new):,}")
    if new.empty:
        print("Already up to date.")
        return
    replaced = greco_rows['fight_id'].astype(str).isin(set(new['fight_id'].astype(str)))
    if replaced.any():
        agree, cells = sync_greco.agreement(greco_rows[replaced], new)
        print(f"  Kaggle replaces {int(replaced.sum())} full rows from {sync_greco.SOURCE_REPO}: "
              f"{agree:,} of {cells:,} statistic cells agree")
        for fight_id in greco_rows.loc[replaced, 'fight_id'].astype(str):
            manifest['full_rows'].pop(fight_id, None)
    greco_rows = greco_rows[~replaced]

    print(f"  {new['date'].min().date()} -> {new['date'].max().date()}")
    counts = new.groupby('event_name').size().sort_values(ascending=False)
    for event, n in counts.items():
        print(f"    {n:3d}  {event}")

    new = carry_forward_records(local, new)

    # Ratings continue each fighter's existing series; existing rows never move.
    combined = extend(local, new)
    combined = combined.reindex(columns=list(local.columns))
    print(f"Combined: {len(combined):,} fights through {combined['date'].max().date()}")

    blank = [c for c in local.columns if combined.tail(len(new))[c].isna().all()]
    if blank:
        print(f"  columns with no data in the new rows: {blank}")

    # A blank column is easy to notice. A column silently in the wrong units
    # is not, so compare the new rows against the ones already here.
    shifts = distribution_shift(local, combined.tail(len(new)))
    if shifts:
        report_distribution_shift(shifts)
        if not getattr(args, "allow_shift", False):
            sys.exit(1)
        print("  --allow-shift: continuing anyway.")

    if args.dry_run:
        print("\n--dry-run: nothing written.")
        return

    backup = LOCAL_CSV.with_suffix(f".backup-{cutoff.date()}.csv")
    if not backup.exists():
        shutil.copy2(LOCAL_CSV, backup)
        print(f"Backed up to {backup.name}")
    from name_resolution import canonical_winners
    combined = canonical_winners(combined)
    if len(greco_rows):
        combined = pd.concat([combined, greco_rows.reindex(columns=combined.columns)],
                             ignore_index=True)
        combined = combined.sort_values('date', kind='mergesort').reset_index(drop=True)
    combined.to_csv(LOCAL_CSV, index=False)
    print(f"Wrote {LOCAL_CSV}")
    # The archive first, as in sync_wiki: the manifest only loses entries here.
    if replaced.any():
        sync_greco.write_manifest(manifest, manifest_file)
        print(f"Wrote {manifest_file.name}")


def cmd_search_odds(args):
    """Look for a Kaggle dataset carrying historical UFC betting odds.

    The Odds API serves upcoming events only, so it cannot price fights that
    have already happened. Without a historical source there is no way to
    compute ROI on the 2026 predictions.
    """
    queries = ['ufc odds', 'ufc betting odds', 'mma odds', 'ufc moneyline',
               'ufc betting', 'ufc fights odds']
    seen = {}
    for q in queries:
        print(f"\n--- searching: {q!r} ---")
        result = subprocess.run(['kaggle', 'datasets', 'list', '-s', q, '--csv'],
                                capture_output=True, text=True)
        if result.returncode != 0:
            print(f"  failed: {result.stderr.strip()[:200]}")
            continue
        lines = [l for l in result.stdout.splitlines() if l.strip()]
        if len(lines) < 2:
            print("  no results")
            continue
        import csv as _csv
        for row in _csv.DictReader(lines):
            ref = row.get('ref')
            if ref and ref not in seen:
                seen[ref] = row
                print(f"  {ref}")
                print(f"      {row.get('title','')[:70]}  "
                      f"size={row.get('size','?')}  updated={row.get('lastUpdated','')[:10]}")

    print(f"\n{'='*70}")
    print(f"{len(seen)} candidate datasets. Inspect one with:")
    print("  kaggle datasets files <ref>")


def cmd_search_rounds(args):
    """Look for a public dataset carrying UFC statistics BY ROUND.

    A measured cardio feature needs each fight's strikes, takedowns and
    control time round by round. UFCStats has them, but its pages now sit
    behind a JavaScript browser check, which this project will not work
    around. A dataset someone has already compiled is the honest route.
    """
    queries = ['ufc round by round', 'ufc per round stats', 'ufc round stats',
               'ufc fight stats rounds', 'mma round statistics',
               'ufcstats rounds', 'ufc significant strikes round']
    seen = {}
    import csv as _csv
    for q in queries:
        print(f"\n--- searching: {q!r} ---")
        result = subprocess.run(['kaggle', 'datasets', 'list', '-s', q, '--csv'],
                                capture_output=True, text=True)
        if result.returncode != 0:
            print(f"  failed: {result.stderr.strip()[:200]}")
            continue
        lines = [l for l in result.stdout.splitlines() if l.strip()]
        if len(lines) < 2:
            print("  no results")
            continue
        for row in _csv.DictReader(lines):
            ref = row.get('ref')
            if ref and ref not in seen:
                seen[ref] = row
                print(f"  {ref}")
                print(f"      {row.get('title', '')[:70]}  "
                      f"size={row.get('size', '?')}  "
                      f"updated={row.get('lastUpdated', '')[:10]}")
    print(f"\n{'=' * 70}")
    print(f"{len(seen)} candidate datasets. For each, the file list:")
    for ref in list(seen)[:12]:
        result = subprocess.run(['kaggle', 'datasets', 'files', ref],
                                capture_output=True, text=True)
        print(f"\n  {ref}\n    " + result.stdout.strip().replace("\n", "\n    ")[:600])


ROUNDS_FILE = DATA_DIR / 'ufc_rounds.csv.gz'


def cmd_fetch_rounds(args):
    """Download the per-ROUND statistics file of the archive's own upstream.

    search-rounds found that the dataset this archive is synced from
    (DATASET) carries a round.csv - strikes, takedowns, control time by
    round - which UFCStats itself no longer serves to a script. It is kept
    as data/ufc_rounds.csv.gz, raw; the parser and the point-in-time cardio
    feature read it from there. The schema is printed, not assumed.
    """
    with tempfile.TemporaryDirectory() as tmp:
        result = subprocess.run(
            ['kaggle', 'datasets', 'download', '-d', DATASET, '-f', 'round.csv',
             '-p', tmp, '--unzip'], capture_output=True, text=True)
        if result.returncode != 0:
            sys.exit(f"download failed: {result.stderr.strip()[:300]}")
        files = sorted(Path(tmp).rglob('*'))
        source = next((f for f in files if f.name.lower().startswith('round')
                       and f.suffix in ('.csv', '.zip')), None)
        if source is None:
            sys.exit(f"round.csv not found. Got: {[f.name for f in files]}")
        raw = pd.read_csv(source, low_memory=False)
    print(f"round.csv: {len(raw):,} rows x {len(raw.columns)} columns")
    print(f"  columns: {list(raw.columns)}")
    print(raw.head(4).T.to_string()[:4000])
    for col in raw.columns:
        if 'id' in col.lower():
            print(f"  {col}: {raw[col].nunique():,} distinct, e.g. {raw[col].iloc[0]!r}")
    if args.dry_run:
        print("\n--dry-run: nothing written.")
        return
    raw.to_csv(ROUNDS_FILE, index=False, compression='gzip')
    print(f"\nWrote {ROUNDS_FILE} ({ROUNDS_FILE.stat().st_size // 1024} KB)")


# Shortlisted by `search-odds`. The rest of the 23 results end in 2024/2025,
# before the period we need to price.
ODDS_CANDIDATES = [
    'p0p0xyz/ufc-fights-ml-with-odds-csv',            # "ml" = moneyline, updated 2026-01-14
    'oliviersportsdata/ufc-multimarket-sample-2025',  # updated 2026-06-24
    'martnoisrodgz/ufc-events-fight-results-2026',    # what we currently use
    'juanpez24/ufc-fight-outcome-prediction-1994-2025',
    'valihameed/ufc-stats',                           # "Fights, Stats, and Odds"
    'mmaodds/ufc-odds',
    'maksbasher/ufc-complete-dataset-all-events-1996-2024',
]

# The file in use covers 2026 only: 275 prices against 8,587 fights. That is
# what limits the backtest to 131 bets, and no amount of held-out training data
# can lift it - a return cannot be computed without a price. Historical depth is
# the thing worth finding, so it is what gets reported first.
BACKTEST_START = pd.Timestamp('2010-01-01')


def cmd_inspect_odds(args):
    """Download each candidate and report whether it can price our predictions."""
    history = json.loads((DATA_DIR / 'prediction_history.json').read_text())
    need = pd.to_datetime([p['event_date'] for p in history['predictions']])
    print(f"predictions to price: {need.min().date()} -> {need.max().date()}\n")

    for ref in ODDS_CANDIDATES:
        print("=" * 72)
        print(ref)
        with tempfile.TemporaryDirectory() as tmp:
            result = subprocess.run(
                ['kaggle', 'datasets', 'download', '-d', ref, '-p', tmp, '--unzip'],
                capture_output=True, text=True)
            if result.returncode != 0:
                print(f"  download failed: {result.stderr.strip()[:160]}")
                continue
            for f in sorted(Path(tmp).rglob('*.csv')):
                try:
                    df = pd.read_csv(f, low_memory=False)
                except Exception as exc:
                    print(f"  {f.name}: unreadable ({exc})")
                    continue
                odds_cols = [c for c in df.columns if any(
                    k in c.lower() for k in ('odd', 'moneyline', 'ml_', 'line', 'price', 'book'))]
                date_cols = [c for c in df.columns if 'date' in c.lower()]
                print(f"  {f.name}: {len(df):,} rows x {len(df.columns)} cols")
                print(f"    odds-like : {odds_cols[:8] or 'NONE'}")
                if not odds_cols:
                    continue
                for dc in date_cols[:1]:
                    parsed = pd.to_datetime(df[dc], errors='coerce')
                    if not parsed.notna().any():
                        continue
                    print(f"    {dc}: {parsed.min().date()} -> {parsed.max().date()}")
                    covers = ((parsed >= need.min()) & (parsed <= need.max())).sum()
                    print(f"    rows inside our prediction window: {covers:,}")

                    # The number that matters: priced fights before 2026, which
                    # is where a bigger backtest would come from.
                    priced = df[odds_cols[0]].notna()
                    deep = ((parsed >= BACKTEST_START) & (parsed < '2026-01-01')
                            & priced).sum()
                    print(f"    PRICED FIGHTS 2010-2025: {deep:,}"
                          f"   (we currently have 0)")
                    if deep:
                        years = parsed[(parsed >= BACKTEST_START) & priced].dt.year
                        counts = years.value_counts().sort_index()
                        span = ', '.join(f'{y}:{n}' for y, n in counts.items())
                        print(f"    by year: {span[:200]}")
                print(f"    columns   : {sorted(df.columns)[:24]}")


ODDS_DATASET = 'martnoisrodgz/ufc-events-fight-results-2026'
ODDS_FILE = DATA_DIR / 'odds.csv'



# 6,301 priced fights from 2010 to 2025, against the 275 we had - all of them
# 2026. The backtest was capped at 131 bets by odds coverage alone, so this is
# the difference between "no evidence either way" and a measurable answer.
HISTORY_ODDS_DATASET = 'valihameed/ufc-stats'
HISTORY_ODDS_FILE = 'ufc-master.csv'

# The prices must be proved American before anything is written: reading
# decimal odds as American inverts every favourite and the backtest still
# looks plausible.
#
# The first attempt checked RedOdds against RedDecOdds, assuming "Dec" meant
# decimal, and got 0.0% agreement on 5,435 rows. It does not. The column family
# is RKOOdds, RSubOdds, RedDecOdds - prop bets on the fight ending by knockout,
# by submission, or by DECISION. RedDecOdds carries negative values, which a
# decimal price cannot, so it was never a conversion of anything.
#
# The guard fired correctly on a reference column that was wrong. With no
# genuine decimal column to compare against, the format is decided from the
# values themselves, which is what detect_odds_format already does.
AMERICAN_VS_DECIMAL_TOLERANCE = 0.02
FORMAT_AGREEMENT = 0.95

# The prop columns - odds on the fight ending by knockout, submission or
# decision. Not taken here, but they are the natural input for the method
# model, which currently has no market information at all.
PROP_ODDS_COLUMNS = ['RKOOdds', 'BKOOdds', 'RSubOdds', 'BSubOdds',
                     'RedDecOdds', 'BlueDecOdds']


def american_to_decimal(american):
    """-150 -> 1.667, +130 -> 2.30."""
    value = pd.to_numeric(american, errors='coerce')
    return np.where(value > 0, value / 100.0 + 1.0, 100.0 / np.abs(value) + 1.0)


def verify_american(american, decimal):
    """Share of rows where the American column really is American.

    Returns (agreement, n_checked). A low agreement means the column is
    something else and must not be used.
    """
    a = pd.to_numeric(american, errors='coerce')
    d = pd.to_numeric(decimal, errors='coerce')
    usable = a.notna() & d.notna() & (a != 0)
    if not usable.any():
        return 0.0, 0
    implied = pd.Series(american_to_decimal(a[usable]), index=a[usable].index)
    close = (implied - d[usable]).abs() <= AMERICAN_VS_DECIMAL_TOLERANCE
    return float(close.mean()), int(usable.sum())


def cmd_fetch_odds_history(args):
    """Pull historical moneylines and merge them into data/odds.csv."""
    with tempfile.TemporaryDirectory() as tmp:
        result = subprocess.run(
            ['kaggle', 'datasets', 'download', '-d', HISTORY_ODDS_DATASET,
             '-p', tmp, '--unzip'], capture_output=True, text=True)
        if result.returncode != 0:
            sys.exit(f"download failed: {result.stderr.strip()[:300]}")
        source = Path(tmp) / HISTORY_ODDS_FILE
        if not source.exists():
            found = [f.name for f in Path(tmp).rglob('*.csv')]
            sys.exit(f"{HISTORY_ODDS_FILE} not found. Got: {found}")
        raw = pd.read_csv(source, low_memory=False)

    needed = ['Date', 'RedFighter', 'BlueFighter', 'RedOdds', 'BlueOdds']
    if 'RedFighter' not in raw.columns:
        needed[1:3] = ['RedCorner', 'BlueCorner']
    missing = [c for c in needed if c not in raw.columns]
    if missing:
        sys.exit(f"upstream is missing {missing}. Got: {sorted(raw.columns)[:40]}")

    print(f"upstream: {len(raw):,} rows")

    # Refuse to guess the format, the way the 2026 source already does.
    for side in ('RedOdds', 'BlueOdds'):
        values = pd.to_numeric(raw[side], errors='coerce').dropna()
        detected = detect_odds_format(values)
        # No American price sits strictly between -100 and +100; a decimal one
        # lives almost entirely there. This separates them even when the
        # magnitude test is borderline.
        impossible = ((values > -100) & (values < 100) & (values != 0)).mean()
        print(f"  {side}: detected {detected}  "
              f"({impossible:.1%} of values in the impossible band -100..100)")
        if detected != 'american' or impossible > 0.05:
            # Show what the column actually holds rather than only a verdict.
            print(f"\n  what {side} contains:")
            print(f"    first values: {list(values.head(8))}")
            print(f"    min {values.min():.2f}  max {values.max():.2f}  "
                  f"median {values.median():.2f}")
            sys.exit(f"::error::{side} is not American odds (detected "
                     f"{detected}). Refusing to write prices that would "
                     f"invert every favourite.")

    date_col, red_col, blue_col = needed[0], needed[1], needed[2]
    out = pd.DataFrame({
        'date': pd.to_datetime(raw[date_col], errors='coerce'),
        'fighter_a': raw[red_col],
        'fighter_b': raw[blue_col],
        'odds_a': pd.to_numeric(raw['RedOdds'], errors='coerce'),
        'odds_b': pd.to_numeric(raw['BlueOdds'], errors='coerce'),
    })
    out = out.dropna(subset=['date', 'fighter_a', 'fighter_b',
                             'odds_a', 'odds_b'])
    print(f"priced fights: {len(out):,}  "
          f"({out['date'].min().date()} -> {out['date'].max().date()})")

    if ODDS_FILE.exists():
        existing = pd.read_csv(ODDS_FILE)
        existing['date'] = pd.to_datetime(existing['date'], errors='coerce')
        before = len(existing)
        out = pd.concat([existing, out], ignore_index=True)
        out = out.drop_duplicates(subset=['date', 'fighter_a', 'fighter_b'],
                                  keep='first')
        print(f"merged with the {before:,} prices already held "
              f"-> {len(out):,} total")

    out = out.sort_values('date')
    by_year = out.groupby(out['date'].dt.year).size()
    print("\nprices per year:")
    for year, count in by_year.items():
        print(f"  {int(year)}  {count:,}")

    if args.dry_run:
        print("\n--dry-run: nothing written.")
        return
    out.to_csv(ODDS_FILE, index=False)
    print(f"\nWrote {ODDS_FILE}")


METHOD_ODDS_FILE = DATA_DIR / 'method_odds.csv'

# What the same upstream file carries beside the moneyline, found by
# check_line_history.py while it was looking for an opening price and finding
# none. These are method-of-victory props - the market's own price on HOW a
# fight ends - on roughly 5,200 fights.
#
# It matters because the method model has never had a market to be measured
# against. experiments/method_doubt.py concluded that a wrongness layer for
# the method call had no second opinion to read, and that was right about the
# LIVE api, which prices no method market on this plan. It was wrong about
# history, which was never checked.
METHOD_COLUMNS = {
    'dec_a': 'RedDecOdds', 'dec_b': 'BlueDecOdds',
    'ko_a': 'RKOOdds', 'ko_b': 'BKOOdds',
    'sub_a': 'RSubOdds', 'sub_b': 'BSubOdds',
}


def cmd_fetch_method_odds(args):
    """Pull the historical method-of-victory props into data/method_odds.csv.

    Kept out of odds.csv on purpose: that file is the moneyline, every reader
    of it expects two prices per row, and widening it would quietly change
    what load_odds returns to everything that already depends on it.
    """
    with tempfile.TemporaryDirectory() as tmp:
        result = subprocess.run(
            ['kaggle', 'datasets', 'download', '-d', HISTORY_ODDS_DATASET,
             '-p', tmp, '--unzip'], capture_output=True, text=True)
        if result.returncode != 0:
            sys.exit(f"download failed: {result.stderr.strip()[:300]}")
        source = Path(tmp) / HISTORY_ODDS_FILE
        if not source.exists():
            sys.exit(f"{HISTORY_ODDS_FILE} not found")
        raw = pd.read_csv(source, low_memory=False)

    needed = ['Date', 'RedFighter', 'BlueFighter']
    if 'RedFighter' not in raw.columns:
        needed[1:3] = ['RedCorner', 'BlueCorner']
    missing = [c for c in needed + list(METHOD_COLUMNS.values())
               if c not in raw.columns]
    if missing:
        sys.exit(f"upstream is missing {missing}")

    # The same refusal the moneyline fetch makes. A decimal price written into
    # an American column inverts every favourite, and a prop is no different.
    for name, column in METHOD_COLUMNS.items():
        values = pd.to_numeric(raw[column], errors='coerce').dropna()
        if values.empty:
            sys.exit(f"::error::{column} is empty")
        detected = detect_odds_format(values)
        impossible = ((values > -100) & (values < 100) & (values != 0)).mean()
        print(f"  {column:<14} {len(values):>6,} prices, detected {detected} "
              f"({impossible:.1%} impossible)")
        if detected != 'american' or impossible > 0.05:
            sys.exit(f"::error::{column} is not American odds ({detected}).")

    out = pd.DataFrame({
        'date': pd.to_datetime(raw[needed[0]], errors='coerce'),
        'fighter_a': raw[needed[1]],
        'fighter_b': raw[needed[2]],
        **{name: pd.to_numeric(raw[column], errors='coerce')
           for name, column in METHOD_COLUMNS.items()},
    })
    out = out.dropna(subset=['date', 'fighter_a', 'fighter_b'])
    # A row with no prop price at all carries nothing.
    out = out.dropna(subset=list(METHOD_COLUMNS), how='all')
    print(f"\nfights with at least one method price: {len(out):,}  "
          f"({out['date'].min().date()} -> {out['date'].max().date()})")
    complete = out.dropna(subset=list(METHOD_COLUMNS))
    print(f"fights with all six: {len(complete):,}")

    if args.dry_run:
        print("\n--dry-run: nothing written.")
        return
    out.sort_values('date').to_csv(METHOD_ODDS_FILE, index=False)
    print(f"\nWrote {METHOD_ODDS_FILE}")


# OPENING lines, 2010-2025 (247 priced fights in 2025, the year odds.csv
# has none). They are kept apart from odds.csv on purpose: odds.csv holds
# CLOSING prices, which carry everything the market learned in fight week,
# and an opening price is a weaker forecast. Mixing them would make 2025
# look like a year the market was worse. Kept separately they answer a
# question of their own: the live card reads prices days before the bell,
# nearer an opening line than a closing one, while the blend weight was
# fitted on closing lines.
OPENING_ODDS_DATASET = 'p0p0xyz/ufc-fights-ml-with-odds-csv'
OPENING_ODDS_FILE = DATA_DIR / 'opening_odds.csv'
_NAME_PAIRS = [('fighter_a_name', 'fighter_b_name'), ('fighter_a', 'fighter_b'),
               ('A_name', 'B_name'), ('A_fighter', 'B_fighter'),
               ('fighter_a_fighter', 'fighter_b_fighter'),
               ('red_fighter', 'blue_fighter'), ('r_fighter', 'b_fighter')]


def cmd_fetch_opening_odds(args):
    """Download historical OPENING moneylines into data/opening_odds.csv."""
    with tempfile.TemporaryDirectory() as tmp:
        result = subprocess.run(
            ['kaggle', 'datasets', 'download', '-d', OPENING_ODDS_DATASET,
             '-p', tmp, '--unzip'], capture_output=True, text=True)
        if result.returncode != 0:
            sys.exit(f"download failed: {result.stderr.strip()[:300]}")
        files = sorted(Path(tmp).rglob('*.csv'))
        source = next((f for f in files if 'odds' in f.name.lower()), None)
        if source is None:
            sys.exit(f"no odds file. Got: {[f.name for f in files]}")
        raw = pd.read_csv(source, low_memory=False)
    print(f"{source.name}: {len(raw):,} rows x {len(raw.columns)} cols")
    texty = [c for c in raw.columns if raw[c].dtype == object]
    print(f"  text columns: {texty[:30]}")
    print(raw.head(3).T.head(40).to_string()[:3000])

    pair = next(((a, b) for a, b in _NAME_PAIRS
                 if a in raw.columns and b in raw.columns), None)
    if pair is None:
        sys.exit("::error::no fighter-name columns recognised - add the pair "
                 "printed above to _NAME_PAIRS. Nothing written.")
    date_col = 'event_date' if 'event_date' in raw.columns else 'date'
    for side in ('A_open_odds', 'B_open_odds'):
        values = pd.to_numeric(raw[side], errors='coerce').dropna()
        detected = detect_odds_format(values)
        impossible = ((values > -100) & (values < 100) & (values != 0)).mean()
        print(f"  {side}: detected {detected} ({impossible:.1%} in -100..100)")
        if detected != 'american' or impossible > 0.05:
            sys.exit(f"::error::{side} is not American odds ({detected}). "
                     f"Refusing to write prices that could invert favourites.")
    out = pd.DataFrame({
        'date': pd.to_datetime(raw[date_col], errors='coerce'),
        'fighter_a': raw[pair[0]], 'fighter_b': raw[pair[1]],
        'open_a': pd.to_numeric(raw['A_open_odds'], errors='coerce'),
        'open_b': pd.to_numeric(raw['B_open_odds'], errors='coerce'),
    }).dropna()
    out = out[out['date'] >= '2010-01-01'].sort_values('date')
    by_year = out.groupby(out['date'].dt.year).size()
    print("\nopening prices per year:")
    for year, count in by_year.items():
        print(f"  {int(year)}  {count:,}")
    if args.dry_run:
        print("\n--dry-run: nothing written.")
        return
    out.to_csv(OPENING_ODDS_FILE, index=False)
    print(f"\nWrote {OPENING_ODDS_FILE} ({len(out):,} fights)")


def detect_odds_format(values):
    """American (-150, +130) or decimal (1.67, 2.30)?

    Guessing wrong silently inverts every payout, so this decides from the
    values and says which it picked.
    """
    v = pd.to_numeric(pd.Series(values), errors='coerce').dropna()
    if v.empty:
        return 'unknown'
    if (v.abs() >= 100).mean() > 0.8:
        return 'american'
    if ((v > 1.0) & (v < 60)).mean() > 0.8:
        return 'decimal'
    return 'unknown'


def decimal_to_american(d):
    d = float(d)
    if d <= 1.0:
        return None
    return round((d - 1) * 100) if d >= 2.0 else -round(100 / (d - 1))


def cmd_fetch_odds(args):
    """Pull historical odds and write them in the schema roi.py expects."""
    with tempfile.TemporaryDirectory() as tmp:
        result = subprocess.run(
            ['kaggle', 'datasets', 'download', '-d', ODDS_DATASET, '-p', tmp, '--unzip'],
            capture_output=True, text=True)
        if result.returncode != 0:
            sys.exit(f"download failed: {result.stderr.strip()[:300]}")
        files = sorted(Path(tmp).rglob('*.csv'))
        frames = [pd.read_csv(f, low_memory=False) for f in files]

    df = next((f for f in frames if {'RedOdds', 'BlueOdds', 'RedCorner',
                                     'BlueCorner', 'Date'} <= set(f.columns)), None)
    if df is None:
        sys.exit(f"no file had the expected columns. Got: "
                 f"{[sorted(f.columns)[:8] for f in frames]}")

    fmt_red = detect_odds_format(df['RedOdds'])
    fmt_blue = detect_odds_format(df['BlueOdds'])
    print(f"odds format: RedOdds={fmt_red}, BlueOdds={fmt_blue}")
    print(f"sample: {df[['RedOdds', 'BlueOdds']].head(3).to_dict('records')}")
    if fmt_red != fmt_blue or fmt_red == 'unknown':
        sys.exit(f"cannot determine the odds format ({fmt_red}/{fmt_blue}); "
                 f"refusing to guess, since guessing inverts every payout")

    out = pd.DataFrame({
        'date': pd.to_datetime(df['Date'], errors='coerce'),
        'fighter_a': df['RedCorner'].astype(str).str.strip(),
        'fighter_b': df['BlueCorner'].astype(str).str.strip(),
        'odds_a': pd.to_numeric(df['RedOdds'], errors='coerce'),
        'odds_b': pd.to_numeric(df['BlueOdds'], errors='coerce'),
    })
    if fmt_red == 'decimal':
        print("converting decimal odds to American")
        out['odds_a'] = out['odds_a'].map(lambda d: decimal_to_american(d) if pd.notna(d) else None)
        out['odds_b'] = out['odds_b'].map(lambda d: decimal_to_american(d) if pd.notna(d) else None)

    before = len(out)
    out = out.dropna(subset=['date', 'odds_a', 'odds_b'])
    print(f"rows: {before} -> {len(out)} with a date and both prices")
    if len(out):
        print(f"range: {out['date'].min().date()} -> {out['date'].max().date()}")
    ODDS_FILE.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(ODDS_FILE, index=False)
    print(f"wrote {ODDS_FILE}")


# Non-UFC promotions and general MMA databases. The model knows nothing about
# a fighter until their second UFC bout, which is when it is weakest, so records
# from everywhere else are the gap worth filling.
MMA_QUERIES = [
    'bellator', 'pfl mma', 'one championship mma', 'rizin mma',
    'cage warriors', 'ksw mma', 'invicta fc',
    'mma fighters dataset', 'mma fight results', 'sherdog',
    'professional mma records', 'mixed martial arts dataset',
]


def cmd_search_mma(args):
    """Find non-UFC fight data on Kaggle.

    Reports rows and last-updated for each hit so a big, current database is
    distinguishable from a one-event scrape, which the titles alone do not tell
    you.
    """
    import csv as _csv
    seen = {}
    for query in MMA_QUERIES:
        result = subprocess.run(['kaggle', 'datasets', 'list', '-s', query, '--csv'],
                                capture_output=True, text=True)
        if result.returncode != 0:
            print(f"  {query!r}: failed - {result.stderr.strip()[:120]}")
            continue
        lines = [l for l in result.stdout.splitlines() if l.strip()]
        if len(lines) < 2:
            continue
        for row in _csv.DictReader(lines):
            ref = row.get('ref')
            if not ref or ref in seen:
                continue
            seen[ref] = row
            title = (row.get('title') or '')[:58]
            try:
                size = int(row.get('size') or 0)
            except ValueError:
                size = 0
            print(f"  {ref}")
            print(f"      {title}")
            print(f"      size={size:>10,}  updated={(row.get('lastUpdated') or '')[:10]}"
                  f"  votes={row.get('voteCount', '?')}  query={query!r}")

    print(f"\n{'=' * 72}")
    print(f"{len(seen)} distinct datasets.")
    big = {k: v for k, v in seen.items()
           if (v.get('size') or '0').isdigit() and int(v['size']) > 200_000}
    print(f"{len(big)} over 200KB, i.e. plausibly a real database rather than "
          f"one event:")
    for ref in sorted(big):
        print(f"  {ref}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("inspect", help="download and report the upstream schema")
    sub.add_parser("propose-map", help="suggest a COLUMN_MAP from upstream to local")
    sub.add_parser("search-odds", help="look for a Kaggle dataset with historical odds")
    sub.add_parser("inspect-odds", help="check whether shortlisted odds datasets cover our window")
    sub.add_parser("search-mma", help="find non-UFC fight data on Kaggle")
    sub.add_parser("search-rounds", help="find UFC round-by-round statistics on Kaggle")
    sub.add_parser("inspect-fighter", help="report fighter.csv and whether it carries records")
    sub.add_parser("fetch-odds", help="download 2026 odds into data/odds.csv")
    fh = sub.add_parser("fetch-odds-history",
                        help="add 2010-2025 moneylines to data/odds.csv")
    fh.add_argument("--dry-run", action="store_true", help="report without writing")
    fr = sub.add_parser("fetch-rounds",
                        help="per-round statistics from the archive's upstream into data/ufc_rounds.csv.gz")
    fr.add_argument("--dry-run", action="store_true", help="report without writing")
    fo = sub.add_parser("fetch-opening-odds",
                        help="2010-2025 OPENING moneylines into data/opening_odds.csv")
    fo.add_argument("--dry-run", action="store_true", help="report without writing")
    fm = sub.add_parser("fetch-method-odds",
                        help="add historical method props to data/method_odds.csv")
    fm.add_argument("--dry-run", action="store_true", help="report without writing")
    u = sub.add_parser("fix-units", help="convert imperial rows to metric (offline)")
    u.add_argument("--dry-run", action="store_true", help="report without writing")
    r = sub.add_parser("repair", help="refill bouts whose statistics never arrived")
    r.add_argument("--dry-run", action="store_true", help="report without writing")
    s = sub.add_parser("sync", help="merge new fights into the local CSV")
    s.add_argument("--dry-run", action="store_true", help="report without writing")
    s.add_argument("--allow-shift", action="store_true",
                   help="write even if new rows differ distributionally")
    args = ap.parse_args()
    {"inspect": cmd_inspect, "propose-map": cmd_propose_map,
     "search-odds": cmd_search_odds, "inspect-odds": cmd_inspect_odds,
     "search-mma": cmd_search_mma, "search-rounds": cmd_search_rounds, "inspect-fighter": cmd_inspect_fighter,
     "fetch-odds": cmd_fetch_odds,
     "fetch-odds-history": cmd_fetch_odds_history,
     "fetch-opening-odds": cmd_fetch_opening_odds,
     "fetch-rounds": cmd_fetch_rounds,
     "fetch-method-odds": cmd_fetch_method_odds, "repair": cmd_repair,
     "fix-units": cmd_fix_units,
     "sync": cmd_sync}[args.cmd](args)


if __name__ == "__main__":
    main()
