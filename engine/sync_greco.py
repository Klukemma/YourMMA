"""Per-fight UFC statistics for the bouts the Kaggle archive lacks, from
Greco1899/scrape_ufc_stats.

    python engine/sync_greco.py sync                 # fetch, gate, write
    python engine/sync_greco.py sync --dry-run       # fetch, gate, report only
    python engine/sync_greco.py sync --out X.csv     # write the result elsewhere
    python engine/sync_greco.py sync --ref latest    # the source's newest commit
    python engine/sync_greco.py check                # gate (a) alone, nothing written

SOURCE. https://github.com/Greco1899/scrape_ufc_stats publishes UFCStats as
CSV (events, results, round-by-round statistics, fighters), refreshed daily
by its author's scheduled scraper. The files are read at one commit:
PINNED_SHA unless --ref names another, and the commit a run used is
recorded in data/greco_backfill.json beside every row it wrote. The source
is licensed GPL-3.0, and so are the statistics derived from it here;
data/greco_backfill.json lists exactly which rows hold them (see
engine/README.md, "Data sources and licences").

WHAT IT FILLS.
  - A provisional row (sync_wiki.py, fight_id 'wiki_...') that a source
    bout covers is replaced by a full-statistics row: the provisional row's
    rating, record and profile columns, the source's UFCStats ids for the
    bout and event (the archive's own id scheme, so a Kaggle catch-up
    carries the same fight_id), the source's corners (the real UFC ones -
    a provisional row puts the higher-rated fighter in red), and every
    strike, takedown and control column. Its result fields (winner, method,
    round, time) must equal the provisional row's, or it is not written.
  - A Kaggle row whose breakdown never arrived (145 bouts of late 2025:
    total strikes, the head/body/leg/distance/clinch/ground split and
    takedown attempts) is filled through sync_kaggle.repair_blank_stats,
    which only ever fills empty cells.

GATES, ON EVERY RUN.
  (a) Overlap. The source must reproduce the archive's own Kaggle
      statistics: at least 99.9% of the count cells equal on the 300 or
      more most recent bouts both hold (whole events). Otherwise nothing is
      written.
  (b) Per row. Control time fits the fight (ctrl_r + ctrl_b <= elapsed);
      head + body + leg = distance + clinch + ground = significant strikes
      landed; landed <= attempted everywhere; every round of the bout is
      present; result fields equal the row being replaced. A row that
      fails, or whose fighter does not resolve to the archive's fighter id,
      stays as it was (provisional, or blank), with its reason in the
      report.

THE TRAPS IN THE SOURCE.
  - Renamed events. When UFC renames a card the scraper files its bouts
    again under the new name and keeps the old copies: at the pinned commit
    124 round rows and 27 result rows sit under three event names that no
    longer exist in the event table. Summed by bout they would double the
    statistics, so every row whose event is not in the event table is
    dropped.
  - Corners. The source keeps UFCStats' corners; a provisional row follows
    the higher rating. Pairing is by fighter, never by corner.
  - Local dates. Wikipedia dates a card by its local day, UFCStats by the
    American one: a provisional row may sit one day after its bout.

FAILING SOFT. An unreachable source or a failed gate keeps every row as it
was and exits non-zero (3 and 2); the dataset workflow carries on without
it.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ENGINE = Path(__file__).resolve().parent
sys.path.insert(0, str(ENGINE))

import pending_rows  # noqa: E402
import schema_map as sm  # noqa: E402
from career_stats import fight_elapsed_seconds  # noqa: E402
from name_resolution import norm_name  # noqa: E402
from transform import (_clean_division, _is_title_fight, _rounds_from_format,  # noqa: E402
                       _safe_ratio, _to_seconds)

SOURCE_REPO = "Greco1899/scrape_ufc_stats"
SOURCE_URL = f"https://github.com/{SOURCE_REPO}"
PINNED_SHA = "32a944381ee622963a979cc40fa6a9c12d401f4e"   # 2026-12-13 data refresh
LICENCE = "GPL-3.0"
LICENCE_URL = "https://www.gnu.org/licenses/gpl-3.0.html"
RAW = "https://raw.githubusercontent.com/{repo}/{sha}/{name}"
FILES = {"events": "ufc_event_details.csv", "results": "ufc_fight_results.csv",
         "stats": "ufc_fight_stats.csv", "fighters": "ufc_fighter_details.csv"}

DATA = ENGINE / "data"
ARCHIVE = Path(os.environ.get("UFC_CSV", DATA / "UFC_with_mmr_rebuilt_dedup.csv"))
MANIFEST_NAME = "greco_backfill.json"
PROVISIONAL = "wiki_"

# Gate (a).
OVERLAP_MIN_BOUTS = 300
OVERLAP_MIN_RATE = 0.999
# Gate (a) reads only bouts Kaggle also holds, and the source's scraper adds
# new events without scraping old ones again, so a change that reaches only
# new events would pass it. The source's newest bouts get a check of their
# own on every run: gate (b) on each, and the unit guard on them as a set.
# On the pinned commit every one of 5,100+ bouts since 2016 passes gate (b).
RECENT_BOUTS = 200
RECENT_MIN_RATE = 0.98
# Exit codes: the workflow treats both as "keep the rows, carry on".
EXIT_GATE = 2
EXIT_SOURCE = 3

ROUND_SECONDS = 300.0

# The source's round columns, local name for each. Positions reuse
# schema_map.POSITIONS ('distance' -> 'dist'), upper-cased as the source
# writes them.
LANDED_OF = {"SIG.STR.": "sig_str", "TOTAL STR.": "total_str", "TD": "td"}
LANDED_OF.update({up.upper(): loc for up, loc in sm.POSITIONS})
PLAIN = {"KD": "kd", "SUB.ATT": "sub_att"}

# Per-corner count columns, in the archive's names: the cells gate (a)
# compares and every full row must carry.
PAIRS = ["sig_str", "total_str", "td"] + [loc for _, loc in sm.POSITIONS]
COUNTS = ["kd", "sub_att", "ctrl"] + [f"{p}_{k}" for p in PAIRS for k in ("landed", "atmpted")]


def count_columns(corner):
    return [f"{corner}_{c}" for c in COUNTS]


def derived_columns(corner):
    return list(sm.accuracy_columns(corner)) + list(sm.share_columns(corner))


# Everything a provisional row lacks and a full row carries: 21 counts and
# 15 percentages per corner (the 72 columns experiments/stats_backfill.py
# blanks).
STAT_COLUMNS = [c for corner in "rb" for c in count_columns(corner) + derived_columns(corner)]
RESULT_FIELDS = ("winner", "method", "finish_round", "match_time_sec")


# --------------------------------------------------------------------------
# fetching
# --------------------------------------------------------------------------

def resolve_ref(ref):
    """A commit SHA for `ref`: 'pinned' (PINNED_SHA), a 40-hex SHA as given,
    or 'latest', the head of the source's main branch at this moment."""
    ref = (ref or "pinned").strip()
    if ref == "pinned":
        return PINNED_SHA
    if re.fullmatch(r"[0-9a-f]{40}", ref):
        return ref
    if ref != "latest":
        raise ValueError(f"--ref takes 'pinned', 'latest' or a 40-hex commit, not {ref!r}")
    try:
        out = subprocess.run(["git", "ls-remote", f"{SOURCE_URL}.git", "refs/heads/main"],
                             capture_output=True, text=True, timeout=60)
        sha = out.stdout.split()[0] if out.returncode == 0 and out.stdout.strip() else ""
    except (OSError, subprocess.SubprocessError):
        sha = ""
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        import requests
        r = requests.get(f"https://api.github.com/repos/{SOURCE_REPO}/commits/main", timeout=60)
        r.raise_for_status()
        sha = r.json()["sha"]
    return sha


def fetch(sha, dest, *, attempts=3):
    """Download the source's four CSVs at commit `sha` into `dest`."""
    import requests
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    for name in FILES.values():
        url = RAW.format(repo=SOURCE_REPO, sha=sha, name=name)
        for attempt in range(1, attempts + 1):
            try:
                r = requests.get(url, timeout=120)
                r.raise_for_status()
                (dest / name).write_bytes(r.content)
                break
            except requests.RequestException as err:
                if attempt == attempts:
                    raise RuntimeError(f"could not fetch {url}: {err}") from err
                time.sleep(3 * attempt)
    return dest


def load(directory):
    """{key: DataFrame} for the four source files in `directory`."""
    directory = Path(directory)
    missing = [n for n in FILES.values() if not (directory / n).exists()]
    if missing:
        raise FileNotFoundError(f"source files missing from {directory}: {missing}")
    return {key: pd.read_csv(directory / name, dtype=str, keep_default_na=False,
                             na_values=[""])
            for key, name in FILES.items()}


def source_digest(directory):
    """sha256 of each source file, so a report names the exact bytes read."""
    return {name: hashlib.sha256((Path(directory) / name).read_bytes()).hexdigest()
            for name in FILES.values()}


# --------------------------------------------------------------------------
# the source in the archive's layout
# --------------------------------------------------------------------------

def _strip(frame, columns):
    out = frame.copy()
    for col in columns:
        if col in out.columns:
            out[col] = out[col].astype("string").str.strip()
    return out


def clean(tables):
    """The tables with the renamed-event copies and exact duplicates gone.
    Returns (tables, report)."""
    events = _strip(tables["events"], ["EVENT", "URL", "DATE", "LOCATION"])
    results = _strip(tables["results"], list(tables["results"].columns))
    stats = _strip(tables["stats"], list(tables["stats"].columns))
    fighters = _strip(tables["fighters"], list(tables["fighters"].columns))
    known = set(events["EVENT"].dropna())
    report = {}
    orphan = ~stats["EVENT"].isin(known)
    report["round_rows_under_renamed_events"] = int(orphan.sum())
    report["renamed_events"] = sorted(stats.loc[orphan, "EVENT"].dropna().unique().tolist())
    stats = stats[~orphan]
    dup = stats.duplicated()
    report["duplicate_round_rows"] = int(dup.sum())
    stats = stats[~dup]
    orphan = ~results["EVENT"].isin(known)
    report["result_rows_under_renamed_events"] = int(orphan.sum())
    results = results[~orphan]
    dup = results["URL"].duplicated(keep="first")
    report["duplicate_result_rows"] = int(dup.sum())
    results = results[~dup]
    return {"events": events, "results": results, "stats": stats,
            "fighters": fighters}, report


def _hex(url):
    """'http://ufcstats.com/fight-details/fc11508eb5ae83b0' -> 'fc11508eb5ae83b0'."""
    m = re.search(r"/([0-9a-f]{16})\s*$", str(url or ""))
    return m.group(1) if m else None


def fighter_ids(fighters):
    """{full name as the source writes it: [UFCStats fighter ids]}, and
    {id: nickname}."""
    first = fighters["FIRST"].fillna("")
    last = fighters["LAST"].fillna("")
    full = (first + " " + last).str.replace(r"\s+", " ", regex=True).str.strip()
    ids = fighters["URL"].map(_hex)
    by_name = {}
    for name, fid in zip(full, ids):
        if fid:
            by_name.setdefault(name, [])
            if fid not in by_name[name]:
                by_name[name].append(fid)
    nick = {fid: n for fid, n in zip(ids, fighters["NICKNAME"]) if fid and isinstance(n, str) and n}
    return by_name, nick


def _of_columns(series):
    """'7 of 13' -> landed 7.0, attempted 13.0, over a whole column; any
    other text (a blank, '--') -> NaN in both."""
    parts = series.astype("string").str.extract(r"^\s*(\d+)\s+of\s+(\d+)\s*$")
    return (pd.to_numeric(parts[0], errors="coerce").astype(float),
            pd.to_numeric(parts[1], errors="coerce").astype(float))


def per_corner(stats, bouts):
    """Each fighter's round rows summed into one row per bout.

    Returns a frame indexed by (EVENT, BOUT) with r_/b_ count columns and
    r_/b_rounds, the round numbers present. A count that is missing in any
    round is missing in the total (never a partial sum). A round row whose
    fighter is neither corner of the BOUT is left out, and shows up as a
    missing round."""
    names = bouts.set_index(["EVENT", "BOUT"])[["r_name", "b_name"]]
    names = names[~names.index.duplicated(keep="first")]
    key = pd.MultiIndex.from_arrays([stats["EVENT"], stats["BOUT"]])
    text = lambda s: s.astype("string").fillna("").to_numpy(dtype=str)  # noqa: E731
    red = text(names["r_name"].reindex(key))
    blue = text(names["b_name"].reindex(key))
    fighter = text(stats["FIGHTER"])
    corner = np.where((fighter == red) & (fighter != ""), "r",
                      np.where((fighter == blue) & (fighter != ""), "b", ""))
    long = pd.DataFrame({"EVENT": stats["EVENT"].to_numpy(), "BOUT": stats["BOUT"].to_numpy(),
                         "corner": corner})
    long["round"] = pd.to_numeric(stats["ROUND"].astype("string")
                                  .str.extract(r"^\s*Round\s+(\d+)\s*$")[0],
                                  errors="coerce").to_numpy()
    for col, loc in LANDED_OF.items():
        landed, attempted = _of_columns(stats[col])
        long[f"{loc}_landed"], long[f"{loc}_atmpted"] = landed.to_numpy(), attempted.to_numpy()
    for col, loc in PLAIN.items():
        long[loc] = pd.to_numeric(stats[col], errors="coerce").astype(float).to_numpy()
    long["ctrl"] = stats["CTRL"].map(_to_seconds).astype(float).to_numpy()
    # only "Round N" rows: a totals row, should the source add one, would
    # double every count and still pass gate (b)
    long = long[(long["corner"] != "") & long["round"].notna()]
    if long.empty:
        return pd.DataFrame()
    groups = long.groupby(["EVENT", "BOUT", "corner"], sort=False)
    total = groups[COUNTS].sum(min_count=1)
    gaps = groups[COUNTS].count().lt(groups.size(), axis=0)
    total = total.mask(gaps)
    total["rounds"] = groups["round"].agg(
        lambda s: tuple(sorted(int(x) for x in s if x == x)))
    wide = total.unstack("corner")
    wide.columns = [f"{c}_{col}" for col, c in wide.columns]
    return wide


def source_bouts(tables):
    """One row per source bout in the archive's columns, plus helpers:
    _outcome ('W/L', 'L/W', 'D/D', 'NC/NC'), _r_ufcstats / _b_ufcstats (the
    UFCStats ids the source gives that name), _r_rounds / _b_rounds (the
    round numbers present) and _bout (the source's 'A vs. B')."""
    events, results, stats = tables["events"], tables["results"], tables["stats"]
    by_name, nick = fighter_ids(tables["fighters"])
    ev = events.assign(_date=pd.to_datetime(events["DATE"], format="%B %d, %Y", errors="coerce"),
                       _event_id=events["URL"].map(_hex)).set_index("EVENT")
    split = results["BOUT"].str.split(" vs. ", n=1, expand=True, regex=False)
    bouts = pd.DataFrame({
        "EVENT": results["EVENT"].to_numpy(), "BOUT": results["BOUT"].to_numpy(),
        "r_name": split[0].str.strip().to_numpy(),
        "b_name": (split[1].str.strip() if 1 in split.columns else pd.Series(pd.NA, index=split.index)).to_numpy(),
    })
    out = pd.DataFrame(index=bouts.index)
    out["event_id"] = bouts["EVENT"].map(ev["_event_id"]).to_numpy()
    out["event_name"] = bouts["EVENT"].to_numpy()
    out["date"] = bouts["EVENT"].map(ev["_date"]).to_numpy()
    out["location"] = bouts["EVENT"].map(ev["LOCATION"]).to_numpy()
    out["fight_id"] = results["URL"].map(_hex).to_numpy()
    out["division"] = results["WEIGHTCLASS"].map(_clean_division).to_numpy()
    out["title_fight"] = results["WEIGHTCLASS"].map(_is_title_fight).to_numpy()
    out["method"] = results["METHOD"].to_numpy()
    out["finish_round"] = pd.to_numeric(results["ROUND"], errors="coerce").to_numpy()
    out["match_time_sec"] = results["TIME"].map(_to_seconds).to_numpy()
    out["total_rounds"] = results["TIME FORMAT"].map(_rounds_from_format).to_numpy()
    out["referee"] = results["REFEREE"].to_numpy()
    out["r_name"] = bouts["r_name"]
    out["b_name"] = bouts["b_name"]
    outcome = results["OUTCOME"].fillna("").to_numpy()
    out["_outcome"] = outcome
    out["winner"] = np.select([outcome == "W/L", outcome == "L/W"],
                              [out["r_name"].to_numpy(dtype=object),
                               out["b_name"].to_numpy(dtype=object)], default=None)
    out["winner"] = out["winner"].where(out["winner"].notna(), np.nan)
    out["_bout"] = bouts["BOUT"]
    for c in "rb":
        out[f"_{c}_ufcstats"] = out[f"{c}_name"].map(lambda n: tuple(by_name.get(n, ())))
        out[f"{c}_nick_name"] = out[f"_{c}_ufcstats"].map(
            lambda ids: nick.get(ids[0], np.nan) if len(ids) == 1 else np.nan)

    counts = per_corner(stats, pd.DataFrame({"EVENT": bouts["EVENT"], "BOUT": bouts["BOUT"],
                                             "r_name": bouts["r_name"],
                                             "b_name": bouts["b_name"]}))
    key = pd.MultiIndex.from_arrays([bouts["EVENT"], bouts["BOUT"]])
    counts = counts.reindex(key)
    for c in "rb":
        for col in COUNTS:
            name = f"{c}_{col}"
            out[name] = (counts[name].to_numpy(dtype=float) if name in counts
                         else np.full(len(out), np.nan))
        rounds = counts[f"{c}_rounds"] if f"{c}_rounds" in counts else pd.Series([()] * len(out))
        out[f"_{c}_rounds"] = [v if isinstance(v, tuple) else () for v in rounds]
        for col, (landed, attempted) in sm.accuracy_columns(c).items():
            out[col] = _safe_ratio(out[landed], out[attempted])
        for col, (part, whole) in sm.share_columns(c).items():
            out[col] = _safe_ratio(out[part], out[whole])
    out["date"] = pd.to_datetime(out["date"])
    return out.reset_index(drop=True)


# --------------------------------------------------------------------------
# the archive's layers
# --------------------------------------------------------------------------

def manifest_path(archive_path=None):
    """data/greco_backfill.json, beside the archive it describes."""
    return Path(archive_path or ARCHIVE).with_name(MANIFEST_NAME)


def empty_manifest():
    return {"source": SOURCE_REPO, "url": SOURCE_URL, "licence": LICENCE,
            "licence_url": LICENCE_URL, "commit": None, "updated": None,
            "full_rows": {}, "repaired_rows": {}}


def read_manifest(path=None):
    """The rows this module wrote: {"full_rows": {fight_id: {"commit",
    "replaces"}}, "repaired_rows": {fight_id: {"commit"}}, ...}, where
    "replaces" is the provisional fight_id the row took the place of. Empty
    when there is none."""
    path = Path(path) if path is not None else manifest_path()
    if not path.exists():
        return empty_manifest()
    data = json.loads(path.read_text())
    out = empty_manifest()
    out.update(data)
    return out


def is_provisional(frame):
    """sync_wiki's rows, by their fight_id (sync_wiki.is_provisional)."""
    if "fight_id" not in frame.columns:
        return pd.Series(False, index=frame.index)
    return frame["fight_id"].astype(str).str.startswith(PROVISIONAL)


def is_full(frame, manifest=None):
    """Full-statistics rows this module wrote in place of provisional ones.

    They carry the archive's own id scheme, so the manifest, not the id,
    says which they are. A Kaggle catch-up drops them from it as it replaces
    them (sync_kaggle.cmd_sync)."""
    if "fight_id" not in frame.columns:
        return pd.Series(False, index=frame.index)
    manifest = read_manifest() if manifest is None else manifest
    ids = set(manifest.get("full_rows", {}))
    return frame["fight_id"].astype(str).isin(ids) & ~is_provisional(frame)


def kaggle_rows(frame, manifest=None):
    """Rows from Kaggle: neither provisional nor written here as full rows."""
    return ~is_provisional(frame) & ~is_full(frame, manifest)


# --------------------------------------------------------------------------
# who is who
# --------------------------------------------------------------------------

class Resolver:
    """Does a source fighter resolve to the fighter a provisional row holds?

    Built on the Kaggle rows. A provisional row holds a veteran under their
    archive id and a debutant under 'wiki_<hash>'. A source name resolves
    to a veteran when one of the UFCStats ids the source gives that name,
    or one of the archive ids the archive spells that way, is the
    provisional row's id: two fighters who share a name are told apart by
    the id the provisional row already settled on. It resolves to a
    debutant only when neither the source nor the archive ties the name to
    any archive fighter and the two spellings agree (or hold the same words
    in another order). Anything else does not resolve."""

    def __init__(self, base):
        self.canon = pending_rows._canon_ids(base)
        self.known = set(self.canon.values())
        self.candidates = pending_rows.fighter_candidates(base)

    def archive_ids(self, name, ufcstats_ids):
        out = {self.canon.get(i, i) for i in ufcstats_ids}
        out &= self.known
        out |= set(self.candidates.get(norm_name(name), []))
        return out

    def same(self, prov_name, prov_id, name, ufcstats_ids):
        """(resolves, how)."""
        prov_id = str(prov_id)
        ids = self.archive_ids(name, ufcstats_ids)
        if not prov_id.startswith(PROVISIONAL):
            if self.canon.get(prov_id, prov_id) in ids:
                return True, "archive id"
            return False, "not the provisional row's fighter"
        if ids:
            return False, (f"{name} is an archive fighter ({', '.join(sorted(ids))}) "
                           f"the provisional row holds as a debutant")
        a, b = norm_name(prov_name), norm_name(name)
        if a and a == b:
            return True, "debut"
        if a and sorted(a.split()) == sorted(b.split()):
            return True, "debut, words reordered"
        return False, f"debutant spelled {prov_name!r} on Wikipedia and {name!r} by UFCStats"


def _day(value):
    return pd.Timestamp(value).normalize()


def pair(provisional, source, resolver):
    """Match each provisional row to the source bout it records.

    The source bout must be dated the provisional row's day or the day
    before (Wikipedia's local date) and hold both of its fighters, in either
    corner. Returns {provisional index: (source index, swapped)} and
    {provisional index: reason it has none}."""
    by_day = {}
    for idx, day in zip(source.index, source["date"].map(_day)):
        by_day.setdefault(day, []).append(idx)
    paired, reasons = {}, {}
    for pidx, p in provisional.iterrows():
        day = _day(p["date"])
        cands = by_day.get(day, []) + by_day.get(day - pd.Timedelta(days=1), [])
        if not cands:
            reasons[pidx] = (f"the source has no UFC event on {(day - pd.Timedelta(days=1)).date()}"
                             f" or {day.date()}")
            continue
        hits, partial = [], []
        for gidx in cands:
            g = source.loc[gidx]
            check = {(pc, gc): resolver.same(p[f"{pc}_name"], p[f"{pc}_id"],
                                              g[f"{gc}_name"], g[f"_{gc}_ufcstats"])
                     for pc in "rb" for gc in "rb"}
            if check[("r", "r")][0] and check[("b", "b")][0]:
                hits.append((gidx, False))
            elif check[("r", "b")][0] and check[("b", "r")][0]:
                hits.append((gidx, True))
            elif any(ok for ok, _ in check.values()):
                partial.append((gidx, check))
        if len(hits) == 1:
            paired[pidx] = hits[0]
        elif len(hits) > 1:
            reasons[pidx] = f"{len(hits)} source bouts on the date hold both fighters"
        elif partial:
            gidx, check = partial[0]
            g = source.loc[gidx]
            # the orientation in which one fighter resolves: the other is the
            # one that does not
            for (a, b), (c, d) in ((("r", "r"), ("b", "b")), (("r", "b"), ("b", "r")),
                                   (("b", "b"), ("r", "r")), (("b", "r"), ("r", "b"))):
                if check[(a, b)][0] and not check[(c, d)][0]:
                    break
            reasons[pidx] = (f"the source's bout is {g['_bout']}: {p[f'{c}_name']} does not "
                             f"resolve to its {g[f'{d}_name']} ({check[(c, d)][1]})")
        else:
            reasons[pidx] = (f"no source bout on {day.date()} holds {p['r_name']} or "
                             f"{p['b_name']}")
    return paired, reasons


# --------------------------------------------------------------------------
# gate (b): one row
# --------------------------------------------------------------------------

def invariant_failures(row, rounds=None):
    """What is wrong with a row's statistics, [] when nothing is.

    `row` is in the archive's columns (a Series). `rounds`, when given, is
    {corner: round numbers the source holds}; every round from 1 to
    finish_round must be there for both corners."""
    fails = []
    for c in "rb":
        missing = [col for col in count_columns(c) if pd.isna(row.get(col))]
        if missing:
            fails.append(f"{c}: no value for {', '.join(missing)}")
    if rounds is not None:
        need = int(row["finish_round"]) if pd.notna(row.get("finish_round")) else 0
        for c in "rb":
            if tuple(rounds.get(c, ())) != tuple(range(1, need + 1)):
                fails.append(f"{c}: rounds {list(rounds.get(c, ()))} for a bout that "
                             f"ended in round {need}")
    if fails:
        return fails
    elapsed = float(fight_elapsed_seconds(pd.DataFrame([row])).iloc[0])
    ctrl = float(row["r_ctrl"]) + float(row["b_ctrl"])
    if not ctrl <= elapsed:
        fails.append(f"control {ctrl:.0f}s exceeds the fight's {elapsed:.0f}s")
    for c in "rb":
        sig = float(row[f"{c}_sig_str_landed"])
        target = sum(float(row[f"{c}_{p}_landed"]) for p in ("head", "body", "leg"))
        position = sum(float(row[f"{c}_{p}_landed"]) for p in ("dist", "clinch", "ground"))
        if target != sig or position != sig:
            fails.append(f"{c}: head+body+leg {target:.0f}, distance+clinch+ground "
                         f"{position:.0f}, significant landed {sig:.0f}")
        for p in PAIRS:
            landed, attempted = float(row[f"{c}_{p}_landed"]), float(row[f"{c}_{p}_atmpted"])
            if landed > attempted:
                fails.append(f"{c}: {p} landed {landed:.0f} of {attempted:.0f}")
    return fails


def _winner_corner(row):
    w = row.get("winner")
    if not isinstance(w, str) or not w:
        return None
    for c in "rb":
        if norm_name(w) == norm_name(row.get(f"{c}_name")):
            return c
    return "?"


def result_mismatches(old, new, swapped=False):
    """Where `new`'s result differs from `old`'s: winner (by corner, after
    the swap), method, round and time. [] when they agree."""
    out = []
    flip = {"r": "b", "b": "r"} if swapped else {"r": "r", "b": "b"}
    before = _winner_corner(old)
    before = flip.get(before, before)
    after = _winner_corner(new)
    if before != after:
        out.append(f"winner: {old.get('winner') if before else 'none'} against "
                   f"{new.get('winner') if after else 'none'}")
    if str(old.get("method")) != str(new.get("method")):
        out.append(f"method: {old.get('method')!r} against {new.get('method')!r}")
    for col in ("finish_round", "match_time_sec"):
        a, b = pd.to_numeric(old.get(col), errors="coerce"), pd.to_numeric(new.get(col), errors="coerce")
        if not (a == b or (pd.isna(a) and pd.isna(b))):
            out.append(f"{col}: {old.get(col)} against {new.get(col)}")
    return out


# --------------------------------------------------------------------------
# gate (a): does the source reproduce the archive?
# --------------------------------------------------------------------------

def _equal_cells(left, right):
    a = pd.to_numeric(pd.Series(left), errors="coerce").to_numpy(float)
    b = pd.to_numeric(pd.Series(right), errors="coerce").to_numpy(float)
    return (a == b) | (np.isnan(a) & np.isnan(b))


def overlap(kaggle, source, *, min_bouts=OVERLAP_MIN_BOUTS, min_rate=OVERLAP_MIN_RATE):
    """Gate (a). The Kaggle rows that carry statistics, matched to the source
    by fight_id, compared cell by cell on the 21 count columns of each
    corner (42 a bout) over the most recent whole events holding at least
    `min_bouts` bouts. Passes at `min_rate` exact cells. Also reports the
    same comparison over every bout both hold and over 2026's."""
    have = kaggle[kaggle["r_total_str_landed"].notna()]
    src = source.drop_duplicates("fight_id").set_index("fight_id")
    both = have[have["fight_id"].astype(str).isin(src.index)].copy()
    both["_day"] = pd.to_datetime(both["date"]).dt.normalize()
    cells = count_columns("r") + count_columns("b")
    out = {"cells_per_bout": len(cells), "min_bouts": min_bouts, "min_rate": min_rate}

    def compare(rows):
        theirs = src.loc[rows["fight_id"].astype(str)]
        equal = np.zeros(len(rows), dtype=int)
        by_column = {}
        for col in cells:
            same = _equal_cells(rows[col].to_numpy(), theirs[col].to_numpy())
            equal += same
            if (~same).any():
                by_column[col] = int((~same).sum())
        corners = int(sum(norm_name(a) == norm_name(b) and norm_name(c) == norm_name(d)
                          for a, b, c, d in zip(rows["r_name"], theirs["r_name"],
                                                rows["b_name"], theirs["b_name"])))
        bad = rows.loc[equal < len(cells), ["fight_id", "r_name", "b_name"]]
        return {"bouts": int(len(rows)), "cells": int(len(rows) * len(cells)),
                "equal": int(equal.sum()),
                "rate": float(equal.sum() / max(len(rows) * len(cells), 1)),
                "corners_agree": corners, "mismatched_columns": by_column,
                "mismatched_bouts": [f"{f} {r} vs {b}" for f, r, b in bad.head(10).itertuples(index=False)]}

    days = sorted(both["_day"].unique(), reverse=True)
    window, taken = [], 0
    for day in days:
        window.append(day)
        taken += int((both["_day"] == day).sum())
        if taken >= min_bouts:
            break
    recent = both[both["_day"].isin(window)]
    out["recent"] = compare(recent)
    out["recent"]["events"] = len(window)
    out["recent"]["from"] = str(min(window).date()) if window else None
    out["recent"]["to"] = str(max(window).date()) if window else None
    out["all"] = compare(both)
    out["year_2026"] = compare(both[both["_day"].dt.year == 2026])
    out["passed"] = bool(out["recent"]["bouts"] >= min_bouts and out["recent"]["rate"] >= min_rate)
    return out


# --------------------------------------------------------------------------
# rows
# --------------------------------------------------------------------------

def _swap_corners(row):
    """The row with every r_/b_ pair exchanged (sync_wiki.red_is_higher_rated
    for one row). The winner column names a fighter, so it stays."""
    out = row.copy()
    for col in row.index:
        if col.startswith("r_") and f"b_{col[2:]}" in row.index:
            out[col], out[f"b_{col[2:]}"] = row[f"b_{col[2:]}"], row[col]
    return out


def full_row(provisional, source, swapped):
    """The full-statistics row that replaces `provisional`.

    Everything the provisional row holds stays, turned to the source's
    corners: the fighters under their archive names and ids (a debutant
    keeps the 'wiki_' id every other row of theirs holds, so one fighter is
    never two), the ratings, records and profiles the bout was rated with,
    the result, the date, division, title flag and scheduled rounds, and
    the event's name and place (the rest of the card may still be
    provisional and must stay one event). From the source: the bout's and
    the event's UFCStats ids, the referee, the nicknames and every
    statistic."""
    row = _swap_corners(provisional) if swapped else provisional.copy()
    row["fight_id"] = source["fight_id"]
    row["event_id"] = source["event_id"]
    row["referee"] = source["referee"]
    for col in STAT_COLUMNS:
        row[col] = source[col]
    for c in "rb":
        nick = source.get(f"{c}_nick_name")
        if isinstance(nick, str) and nick:
            row[f"{c}_nick_name"] = nick
    return row


def _method_class(label):
    """The kind of finish, whatever the spelling: 'U-DEC' and 'Decision -
    Unanimous', 'KO/TKO Punches' and 'KO/TKO', 'CNC' and 'Could Not
    Continue' are one kind each."""
    text = str(label or "").strip().upper()
    if text.startswith(("KO", "TKO")):
        return "KO/TKO"
    if text.startswith(("SUB", "SUBMISSION")):
        return "SUB"
    if text.startswith("DECISION") or text.endswith("-DEC"):
        return "DEC"
    if text in ("CNC", "COULD NOT CONTINUE"):
        return "CNC"
    return text


def same_bout(kaggle, source):
    """Reasons a Kaggle row and a source bout are not the same bout, [] when
    they are: the corners, the winner's corner, the round, the elapsed time,
    the kind of finish (the 145 rows spell methods 'U-DEC', 'KO/TKO
    Punches'), and every count the Kaggle row already holds except the
    significant attempts, which the sync that wrote them reconstructed
    from a rounded accuracy (118.75 for UFCStats' 117)."""
    out = []
    if str(kaggle["fight_id"]) != str(source["fight_id"]):
        out.append(f"fight_id {kaggle['fight_id']} against {source['fight_id']}")
    for c in "rb":
        if norm_name(kaggle[f"{c}_name"]) != norm_name(source[f"{c}_name"]):
            out.append(f"{c}: {kaggle[f'{c}_name']} against {source[f'{c}_name']}")
    if _winner_corner(kaggle) != _winner_corner(source):
        out.append(f"winner: {kaggle.get('winner')} against {source.get('winner')}")
    if _method_class(kaggle["method"]) != _method_class(source["method"]):
        out.append(f"method: {kaggle['method']} against {source['method']}")
    elapsed = fight_elapsed_seconds(pd.DataFrame([kaggle, source]))
    if not (pd.to_numeric(kaggle["finish_round"]) == pd.to_numeric(source["finish_round"])
            and elapsed.iloc[0] == elapsed.iloc[1]):
        out.append(f"round/time: {kaggle['finish_round']} {elapsed.iloc[0]:.0f}s against "
                   f"{source['finish_round']} {elapsed.iloc[1]:.0f}s")
    for col in count_columns("r") + count_columns("b"):
        if col.endswith("sig_str_atmpted") or pd.isna(kaggle[col]):
            continue
        if not _equal_cells([kaggle[col]], [source[col]])[0]:
            out.append(f"{col}: {kaggle[col]} against {source[col]}")
    return out


# --------------------------------------------------------------------------
# one run
# --------------------------------------------------------------------------

def _put(frame, idx, col, value):
    """frame.at[idx, col] = value, widening a column that cannot hold it (a
    referee column that was all blank reads as float) rather than failing."""
    try:
        frame.at[idx, col] = value
    except (TypeError, ValueError):
        frame[col] = frame[col].astype(object)
        frame.at[idx, col] = value


def run(archive, source, *, sha, manifest=None, min_bouts=OVERLAP_MIN_BOUTS,
        min_rate=OVERLAP_MIN_RATE):
    """Everything a sync decides, nothing written.

    archive: the archive as read (dates as text). source: source_bouts().
    Returns (out, manifest, report): out is None when gate (a) fails;
    otherwise the archive with provisional rows replaced in place and the
    blank Kaggle rows repaired."""
    import sync_kaggle
    manifest = empty_manifest() if manifest is None else json.loads(json.dumps(manifest))
    report = {"source": {"repo": SOURCE_REPO, "commit": sha, "licence": LICENCE}}
    dates = pd.to_datetime(archive["date"])
    work = archive.assign(date=dates)
    prov = is_provisional(work)
    full = is_full(work, manifest)
    kaggle = work[~prov & ~full]
    report["archive"] = {"rows": int(len(work)), "kaggle": int(len(kaggle)),
                         "provisional": int(prov.sum()), "full": int(full.sum()),
                         "kaggle_through": str(kaggle["date"].max().date())}

    gate_a = overlap(kaggle, source, min_bouts=min_bouts, min_rate=min_rate)
    report["gate_a"] = gate_a
    if not gate_a["passed"]:
        return None, manifest, report

    recent = source.sort_values("date", kind="mergesort").tail(RECENT_BOUTS)
    failing = [g["_bout"] for _, g in recent.iterrows()
               if invariant_failures(g, {"r": g["_r_rounds"], "b": g["_b_rounds"]})]
    rate = 1.0 - len(failing) / len(recent) if len(recent) else 0.0
    checked = len(recent) >= sync_kaggle.MIN_ROWS_FOR_SHIFT
    report["recent"] = {
        "bouts": int(len(recent)),
        "from": str(recent["date"].min().date()) if len(recent) else None,
        "to": str(recent["date"].max().date()) if len(recent) else None,
        "gate_b_failing": failing, "pass_rate": rate, "min_rate": RECENT_MIN_RATE,
        "checked": checked,
        "shift": sync_kaggle.distribution_shift(kaggle, recent[STAT_COLUMNS]) if checked else [],
        "passed": (not checked) or rate >= RECENT_MIN_RATE}
    if not report["recent"]["passed"]:
        return None, manifest, report

    out = archive.copy()
    written = []

    # 1. provisional rows the source covers
    resolver = Resolver(kaggle)
    provisional = work[prov]
    later = source[source["date"] >= provisional["date"].min() - pd.Timedelta(days=1)] \
        if len(provisional) else source.iloc[0:0]
    # a bout the archive already holds (a full row, or Kaggle's) is never
    # written a second time, whatever provisional row it would pair with
    held = later["fight_id"].astype(str).isin(set(archive["fight_id"].astype(str)))
    later = later[~held]
    paired, reasons = pair(provisional, later, resolver)
    filled, left = [], []
    for pidx in provisional.index:
        p = provisional.loc[pidx]
        label = f"{p['date'].date()} {p['r_name']} vs {p['b_name']}"
        if pidx not in paired:
            left.append({"fight_id": p["fight_id"], "bout": label, "reason": reasons[pidx]})
            continue
        gidx, swapped = paired[pidx]
        g = later.loc[gidx]
        fails = invariant_failures(g, {"r": g["_r_rounds"], "b": g["_b_rounds"]})
        fails += result_mismatches(p, g, swapped)
        if fails:
            left.append({"fight_id": p["fight_id"], "bout": label,
                         "source": g["_bout"], "reason": "; ".join(fails)})
            continue
        row = full_row(archive.loc[pidx], g, swapped)
        for col in row.index:
            _put(out, pidx, col, row[col])
        manifest["full_rows"][str(g["fight_id"])] = {"commit": sha, "replaces": p["fight_id"]}
        written.append(pidx)
        filled.append({"fight_id": str(g["fight_id"]), "replaces": p["fight_id"],
                       "bout": label, "corners": "swapped" if swapped else "as provisional"})
    paired_src = {gidx for gidx, _ in paired.values()}
    window = later[later["date"] > kaggle["date"].max()]
    unclaimed = window[~window.index.isin(paired_src)]
    report["provisional"] = {
        "rows": int(prov.sum()), "filled": len(filled), "left": len(left),
        "corners_swapped": sum(f["corners"] == "swapped" for f in filled),
        "left_rows": left,
        "source_bouts_unclaimed": [f"{d.date()} {b}" for d, b in
                                   zip(unclaimed["date"], unclaimed["_bout"])],
        "source_bouts_held": int(held.sum()),
        "source_through": str(source["date"].max().date())}
    report["provisional"]["filled_rows"] = filled

    # 2. Kaggle rows whose breakdown never arrived
    blank = sync_kaggle.blank_stat_rows(work) & ~full
    fresh = source[["date", "r_name", "b_name"] + STAT_COLUMNS]
    repaired, rep = sync_kaggle.repair_blank_stats(work[blank], fresh)
    by_key = source.set_index(sync_kaggle._fight_key(source))
    by_key = by_key[~by_key.index.duplicated(keep="first")]
    keys = sync_kaggle._fight_key(work[blank])
    kept, reverted, attempts_off = [], [], []
    for idx in repaired.index:
        row = repaired.loc[idx]
        if pd.isna(row["r_total_str_landed"]):
            continue
        g = by_key.loc[keys.loc[idx]]
        fails = same_bout(work.loc[idx], g) + invariant_failures(row, {"r": g["_r_rounds"],
                                                                      "b": g["_b_rounds"]})
        label = f"{row['date'].date()} {row['r_name']} vs {row['b_name']}"
        if fails:
            reverted.append({"fight_id": row["fight_id"], "bout": label, "reason": "; ".join(fails)})
            continue
        for c in "rb":
            held = pd.to_numeric(work.loc[idx, f"{c}_sig_str_atmpted"], errors="coerce")
            if pd.notna(held) and held != g[f"{c}_sig_str_atmpted"]:
                attempts_off.append(abs(float(held) - float(g[f"{c}_sig_str_atmpted"])))
        for col in STAT_COLUMNS:
            if pd.isna(out.at[idx, col]) and pd.notna(row[col]):
                _put(out, idx, col, row[col])
        manifest["repaired_rows"][str(row["fight_id"])] = {"commit": sha}
        written.append(idx)
        kept.append(label)
    report["repair"] = {"blank_rows": rep["blank_rows"], "matched": rep["matched"],
                        "cells_filled": rep["cells_filled"], "repaired": len(kept),
                        "reverted": reverted, "unmatched": rep["unmatched"],
                        "sig_attempts_reconstructed": len(attempts_off),
                        "sig_attempts_max_gap": max(attempts_off) if attempts_off else 0.0}

    # 3. the sync's unit guard, on the rows this run wrote
    changed = out.loc[written].assign(date=pd.to_datetime(out.loc[written, "date"]))
    shifts = sync_kaggle.distribution_shift(kaggle, changed) if len(changed) else []
    report["distribution_shift"] = shifts
    report["distribution_shift_checked"] = len(changed) >= sync_kaggle.MIN_ROWS_FOR_SHIFT
    report["written_rows"] = len(written)
    manifest["commit"] = sha
    manifest["updated"] = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    return out, manifest, report


# --------------------------------------------------------------------------
# reporting and the command line
# --------------------------------------------------------------------------

def print_report(report, log=print):
    src = report["source"]
    log(f"Source: {src['repo']} @ {src['commit']} ({src['licence']})")
    if "cleaning" in report:
        c = report["cleaning"]
        log(f"  dropped {c['round_rows_under_renamed_events']} round rows and "
            f"{c['result_rows_under_renamed_events']} result rows filed under renamed events "
            f"({', '.join(c['renamed_events'])}), {c['duplicate_round_rows']} duplicate round rows")
    a = report.get("archive", {})
    if a:
        log(f"Archive: {a['rows']:,} rows - {a['kaggle']:,} Kaggle through {a['kaggle_through']}, "
            f"{a['provisional']} provisional, {a['full']} full rows from this source")
    g = report.get("gate_a")
    if g:
        r = g["recent"]
        log(f"Gate (a): {r['equal']:,} of {r['cells']:,} cells equal ({r['rate']:.4%}) on the "
            f"{r['bouts']} bouts of the last {r['events']} events both hold "
            f"({r['from']} to {r['to']}); corners agree on {r['corners_agree']}; "
            f"needs {g['min_rate']:.1%} on {g['min_bouts']}+ -> {'PASS' if g['passed'] else 'FAIL'}")
        for key, label in (("all", "every bout both hold"), ("year_2026", "2026")):
            x = g[key]
            log(f"    {label}: {x['equal']:,} of {x['cells']:,} cells over {x['bouts']:,} bouts")
        if r["mismatched_columns"]:
            log(f"    mismatched columns: {r['mismatched_columns']}")
        if not g["passed"]:
            return
    n = report.get("recent")
    if n:
        if n["checked"]:
            log(f"Newest {n['bouts']} source bouts ({n['from']} to {n['to']}): gate (b) passes "
                f"{n['pass_rate']:.1%}, needs {n['min_rate']:.0%} -> "
                f"{'PASS' if n['passed'] else 'FAIL'}; unit guard: "
                + (f"{len(n['shift'])} column(s) {[x['column'] for x in n['shift']]}"
                   if n["shift"] else "no shift"))
            for bout in n["gate_b_failing"]:
                log(f"    fails gate (b): {bout}")
        else:
            log(f"Newest source bouts: {n['bouts']}, too few to check (n<"
                f"{sync_kaggle_min()})")
        if not n["passed"]:
            return
    p = report.get("provisional")
    if p:
        log(f"Provisional rows: {p['rows']}; filled {p['filled']} "
            f"({p['corners_swapped']} with the corners turned to UFCStats'), left {p['left']}; "
            f"source through {p['source_through']}")
        for row in p["left_rows"]:
            log(f"    stays provisional: {row['bout']}: {row['reason']}")
        for bout in p["source_bouts_unclaimed"]:
            log(f"    in the source, no provisional row takes it: {bout}")
    r = report.get("repair")
    if r:
        log(f"Blank Kaggle rows: {r['blank_rows']}; matched {r['matched']}, repaired "
            f"{r['repaired']} ({r['cells_filled']:,} cells offered), reverted {len(r['reverted'])}, "
            f"unmatched {len(r['unmatched'])}")
        for row in r["reverted"]:
            log(f"    left blank: {row['bout']}: {row['reason']}")
        if r["sig_attempts_reconstructed"]:
            log(f"    {r['sig_attempts_reconstructed']} significant-attempt cells already held "
                f"differ from UFCStats by up to {r['sig_attempts_max_gap']:.2f} (reconstructed "
                f"from a rounded accuracy; repair never overwrites a value)")
    if report.get("distribution_shift"):
        log(f"Distribution shift: {len(report['distribution_shift'])} column(s) "
            f"{[s['column'] for s in report['distribution_shift']]}")
    elif report.get("distribution_shift_checked"):
        log("Distribution shift: none")
    elif "distribution_shift" in report:
        log(f"Distribution shift of the written rows: skipped "
            f"({report.get('written_rows', 0)} rows, n<{sync_kaggle_min()}; the newest "
            f"source bouts were checked above)")


def sync_kaggle_min():
    import sync_kaggle
    return sync_kaggle.MIN_ROWS_FOR_SHIFT


def _write_csv_atomic(frame, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")     # .gitignore: engine/data/*.tmp
    frame.to_csv(tmp, index=False)
    os.replace(tmp, path)


def write_manifest(manifest, path):
    """The manifest through a temporary file and a rename: a reader sees the
    old one or the new one, never half of either."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, path)


def _read_archive(path):
    # round_trip and text ids: rows this run does not touch are written back
    # byte for byte (sync_wiki reads it the same way).
    return pd.read_csv(path, low_memory=False, dtype=pending_rows.TEXT_COLUMNS,
                       float_precision="round_trip")


def _source(args, report):
    """(source bouts, sha); raises on an unreachable source. --source reads
    a local copy instead, taken to be PINNED_SHA's unless --ref names the
    commit it came from."""
    def read(directory):
        tables, cleaning = clean(load(directory))
        report["cleaning"] = cleaning
        report["source_files_sha256"] = source_digest(directory)
        return source_bouts(tables)

    if args.source:
        sha = args.ref if re.fullmatch(r"[0-9a-f]{40}", args.ref or "") else PINNED_SHA
        return read(Path(args.source)), sha
    sha = resolve_ref(args.ref)
    with tempfile.TemporaryDirectory(prefix="greco_") as tmp:
        fetch(sha, tmp)
        return read(Path(tmp)), sha


def cmd_sync(args):
    archive_path = Path(args.archive)
    report = {"source": {"repo": SOURCE_REPO, "commit": None, "licence": LICENCE}}
    try:
        source, sha = _source(args, report)
    except Exception as err:                     # an outage: keep everything
        print(f"::warning::Greco source unavailable ({err}); provisional rows kept.")
        return EXIT_SOURCE
    archive = _read_archive(archive_path)
    manifest = read_manifest(manifest_path(archive_path))
    out, manifest, run_report = run(archive, source, sha=sha, manifest=manifest)
    report.update({k: v for k, v in run_report.items() if k != "source"})
    report["source"]["commit"] = sha
    print_report(report)
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=1, default=str) + "\n")
    if out is None and not report["gate_a"]["passed"]:
        print("::warning::Gate (a) failed: the source does not reproduce the archive's "
              "statistics. Nothing written; provisional rows kept.")
        return EXIT_GATE
    if out is None:
        print("::warning::the source's newest bouts fail gate (b) too often. Nothing "
              "written; provisional rows kept.")
        return EXIT_GATE
    if (report["distribution_shift"] or report["recent"]["shift"]) and not args.allow_shift:
        print("::warning::the written rows or the source's newest bouts differ "
              "distributionally from the archive (sync_kaggle.distribution_shift). Nothing "
              "written; pass --allow-shift if expected.")
        return EXIT_GATE
    if args.dry_run:
        print("\n--dry-run: nothing written.")
        return 0
    if report["written_rows"] == 0:
        print("Nothing to write.")
        return 0
    target = Path(args.out) if args.out else archive_path
    if not args.out:
        backup = archive_path.with_suffix(".backup-before-greco.csv")
        if not backup.exists():
            shutil.copy2(archive_path, backup)
    # The manifest first: it is what marks a row as full, and a manifest
    # naming a row the archive does not hold yet marks nothing. The other
    # order, stopped between the two, leaves full rows that read as Kaggle's
    # and move sync_wiki's cutoff past every provisional bout.
    write_manifest(manifest, manifest_path(target))
    _write_csv_atomic(out, target)
    print(f"Wrote {target} and {manifest_path(target).name}: {report['written_rows']} rows")
    return 0


def cmd_check(args):
    """Gate (a) alone: does the source still reproduce the archive?"""
    report = {"source": {"repo": SOURCE_REPO, "commit": None, "licence": LICENCE}}
    try:
        source, sha = _source(args, report)
    except Exception as err:
        print(f"::warning::Greco source unavailable ({err}).")
        return EXIT_SOURCE
    report["source"]["commit"] = sha
    archive = _read_archive(Path(args.archive))
    manifest = read_manifest(manifest_path(args.archive))
    work = archive.assign(date=pd.to_datetime(archive["date"]))
    report["gate_a"] = overlap(work[kaggle_rows(work, manifest)], source)
    print_report(report)
    return 0 if report["gate_a"]["passed"] else EXIT_GATE


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("sync", "check"):
        s = sub.add_parser(name)
        s.add_argument("--ref", default="pinned",
                       help="'pinned' (default), 'latest', or a 40-hex commit of the source")
        s.add_argument("--source", help="read the source CSVs from this directory, no network")
        s.add_argument("--archive", default=str(ARCHIVE))
        s.add_argument("--report", help="also write the run's report here as JSON")
        if name == "sync":
            s.add_argument("--dry-run", action="store_true")
            s.add_argument("--out", help="write the result here instead of over the archive")
            s.add_argument("--allow-shift", action="store_true")
    args = parser.parse_args(argv)
    return {"sync": cmd_sync, "check": cmd_check}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())


# --------------------------------------------------------------------------
# for sync_wiki: the full rows among freshly rebuilt provisional ones
# --------------------------------------------------------------------------

def _fighters(row):
    return {c: (str(row[f"{c}_id"]), norm_name(row[f"{c}_name"])) for c in "rb"}


def _same_fighter(a, b):
    return a[0] == b[0] or (a[1] != "" and a[1] == b[1])


def _moved(before, after):
    """Columns whose value differs between two rows: blank equals blank,
    numbers compare as numbers, anything else as text."""
    out = []
    for col in before.index:
        a, b = before[col], after.get(col)
        if pd.isna(a) and pd.isna(b):
            continue
        x, y = pd.to_numeric(pd.Series([a, b]), errors="coerce")
        if pd.notna(x) and pd.notna(y):
            if x != y:
                out.append(col)
        elif str(a) != str(b):
            out.append(col)
    return out


def cover(rows, full, manifest):
    """Put the full rows back among provisional rows sync_wiki has just
    rebuilt, so that no bout is held twice.

    rows: the rebuilt provisional rows (every bout after the Kaggle date,
    rated in one sequence as before any full row existed). full: the
    archive's full rows. A full row keeps its provisional row's date and
    fighters, so it covers the rebuilt row for the same two fighters (by id
    or name), or the one whose fight_id it replaced, dated the same day or
    one day either side (Wikipedia moving a card a day must not leave its
    bouts held twice; the same day is tried first, and the full row takes
    the rebuilt row's date):
      - it takes that row's place, its ratings, records and every other
        provisional column refreshed from the rebuilt row (so the rating
        series stays one sequence), its statistics and ids kept;
      - unless the results now differ: then gate (b) no longer holds, the
        rebuilt provisional row stays and the full row is dropped (and
        leaves the manifest; sync_greco.py will try it again).
    A rebuilt row that shares one fighter with a full row within that day
    either side, but not both, is left out: the full row holds that
    fighter's bout. A full
    row nothing covers (its page was not read this time) stays as it is.

    Returns (rows, report, manifest): rows with the full rows in place,
    the provisional ones and the uncovered full rows, date-sorted."""
    manifest = json.loads(json.dumps(manifest))
    entries = manifest.get("full_rows", {})
    report = {"covered": 0, "refreshed": 0, "kept_uncovered": 0, "demoted": [], "overlaps": []}
    if full is None or len(full) == 0:
        return rows, report, manifest
    day = pd.to_datetime(rows["date"]).dt.normalize() if len(rows) else pd.Series(dtype="datetime64[ns]")
    fday = pd.to_datetime(full["date"]).dt.normalize()
    used, out, drop = set(), [], set()
    for ridx in rows.index:
        r = rows.loc[ridx]
        rf = _fighters(r)
        exact, partial = None, None
        gap = (fday - day.loc[ridx]).abs()
        near = gap[gap <= pd.Timedelta(days=1)].sort_values(kind="mergesort")
        for fidx in near.index:
            if fidx in used:
                continue
            f = full.loc[fidx]
            ff = _fighters(f)
            replaces = (entries.get(str(f["fight_id"])) or {}).get("replaces")
            if _same_fighter(rf["r"], ff["r"]) and _same_fighter(rf["b"], ff["b"]):
                exact = (fidx, False)
            elif _same_fighter(rf["r"], ff["b"]) and _same_fighter(rf["b"], ff["r"]):
                exact = (fidx, True)
            elif replaces and replaces == str(r["fight_id"]):
                exact = (fidx, _same_fighter(rf["r"], ff["b"]) or _same_fighter(rf["b"], ff["r"]))
            elif partial is None and any(_same_fighter(rf[a], ff[b])
                                         for a in "rb" for b in "rb"):
                partial = fidx
            if exact:
                break
        if exact:
            fidx, swapped = exact
            f = full.loc[fidx]
            used.add(fidx)
            report["covered"] += 1
            differs = result_mismatches(r, f, swapped)
            if differs:
                report["demoted"].append(f"{f['fight_id']} {f['r_name']} vs {f['b_name']}: "
                                         + "; ".join(differs))
                entries.pop(str(f["fight_id"]), None)
                out.append(r)
                continue
            new = full_row(r, f, swapped)
            # same day: the full row's own value, so an unchanged archive is
            # written back byte for byte; a moved card: the rebuilt row's
            new["date"] = f["date"] if fday.loc[fidx] == day.loc[ridx] else r["date"]
            if _moved(f, new):
                report["refreshed"] += 1
            out.append(new)
        elif partial is not None:
            f = full.loc[partial]
            report["overlaps"].append(f"{pd.Timestamp(r['date']).date()} {r['r_name']} vs "
                                      f"{r['b_name']}: {f['r_name']} vs {f['b_name']} holds it")
            drop.add(ridx)
        else:
            out.append(r)
    for fidx in full.index:
        if fidx not in used:
            report["kept_uncovered"] += 1
            out.append(full.loc[fidx])
    merged = pd.DataFrame(out, columns=rows.columns if len(rows.columns) else full.columns)
    merged["date"] = pd.to_datetime(merged["date"])
    merged = merged.sort_values("date", kind="mergesort").reset_index(drop=True)
    return merged, report, manifest


def agreement(full, kaggle):
    """(equal, compared) count cells between full rows and Kaggle's rows for
    the same fight_ids - what a Kaggle catch-up reports as it replaces them."""
    theirs = (kaggle.assign(_key=kaggle["fight_id"].astype(str))
              .drop_duplicates("_key").set_index("_key"))
    mine = full[full["fight_id"].astype(str).isin(theirs.index)]
    theirs = theirs.loc[mine["fight_id"].astype(str)]
    cells = count_columns("r") + count_columns("b")
    equal = sum(int(_equal_cells(mine[c].to_numpy(), theirs[c].to_numpy()).sum())
                for c in cells if c in theirs.columns)
    return equal, len(mine) * len(cells)
