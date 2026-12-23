"""Can an ESPN-only match's pick close at ESPN's same-day kickoff minus 60
minutes instead of 00:00 UK? (E1-02) One pre-registered check, run once.

PRE-REGISTERED PLAN - written 2026-12-23, before this file compared any read
with a real kickoff.

  The question. A match only ESPN lists (no fixturedownload.com row: League
  One and Two, the National League, Serie B, the 2. Bundesliga, Segunda,
  the J1 League, ...) has no confirmed time, so its pick closes at 00:00 UK
  on match day - before football-data.co.uk posts that day's prices on
  Tuesday and Friday afternoons, so it stays the model's alone. The
  proposed rule closes it instead at ESPN's kickoff minus 60 minutes, but
  only on a qualifying read. Is ESPN's time on such a read ever later than
  the real kickoff by more than the 60 minutes?

  A qualifying read. In one committed version of soccer/data/feed.json: an
  ESPN row (source "espn") with status "scheduled", time_confirmed true
  (ESPN's timeValid) and a kickoff_utc K, whose pairing (league, season,
  home, away) has no fixturedownload.com row in that version; read on the
  match's own UK day (its request's answered time A in the version's
  "requests", on the Europe/London date of the row's uk_date); unchanged
  since the previous read (the row's seen_at, the first fetch that read it
  as it now reads, is before A); and while the pick would still be open
  (A before K - 60 minutes).

  The history. Every version of soccer/data/feed.json in the git history of
  commit 520e6d649b3e (the branch head when this plan was written; its last
  feed commit is 5b501e39 of 2026-12-22 22:27 UTC), oldest first. Every
  qualifying read of every match is kept (a match is its league, home,
  away and uk_date).

  The real kickoff. football-data.co.uk's own: the match archive
  (soccer/data/matches) as committed at 520e6d649b3e, the row of the same
  league, home, away and date, its kickoff (the UK clock, in UTC) - else
  ESPN's final: the kickoff_utc of the match's row with status "final" in
  the latest version of the history that has one. A match with neither (not
  played by then, postponed, abandoned) has no real kickoff: counted and
  reported, not judged.

  The rule. Over the matches with a real kickoff R:
    early    - a match with any qualifying read whose K - 60 minutes is
               after R (the pick would have stayed open past the kickoff);
    changed  - a match with any qualifying read whose K differs from R.
  PASS only if the matches judged are at least 300, early is 0, and
  changed is under 0.5% of them. Otherwise FAIL, and the 00:00 UK close
  stays.

  Reported beside, never part of the rule: per league, the matches judged,
  early and changed, and each early or changed match's reads; the matches
  with no real kickoff; how many qualifying reads there were.

  After a pass (a later change, not this file): the rule ships in
  soccer_schedule, and each week the picks priced that would have frozen on
  the model alone are counted, with the void rate on these picks; it is
  reverted if that void rate passes 1%.

  Smallest detectable effect (G1-03). This is a count, not an estimate: the
  dry run (--dry-run, which reads no real kickoff) finds 529 matches with a
  qualifying read in the history (SP2 57, I2 50, E2 50, E3 49, EC 43, JPN
  36, D2 35, G1 33, B1 32, NOR 28, AUT 21, BRA 20, SC1 17, DNK 16, USA 13,
  SWE 13, ARG 10, MEX 6). With 0 early among n matches judged, the one-sided
  95% upper bound on the early rate is 3/n (the rule of three): 0.57% at
  529, 1.0% at the minimum 300. A true early rate under about 0.6% could
  pass unseen; the after-switch void count is the guard for that.

  One run; the result file is never overwritten. The plan's text and the
  pinned commit are hashed into espn_close_check_plan.sha256 at
  registration, and main() refuses to run if either moves.

POST-REGISTRATION NOTES - added after registration. Nothing above this line
changes: its sha256 is in espn_close_check_plan.sha256 and main() refuses to
run if it moves.

  Run once, 2026-12-23 (plan sha256 ac79c6399727, registered 01:40:32Z and
  pushed before the run). The first attempt stopped while reading the match
  archive, before any read was compared with a kickoff and with no result
  written: fd_kickoffs unpacked the archive's columns in the file's order,
  not the order asked for. Fixed (the columns named), then run to the end.
  Result in espn_close_check.json (128 feed versions, 920 qualifying reads).

  VERDICT: PASS. 526 matches judged in 18 leagues; none early (no real
  kickoff before a read's time minus 60 minutes); 1 changed (0.19%: MLS,
  FC Dallas v St. Louis City on 2026-12-06, read at 20:30 UTC on the day,
  kicked off at 20:45 - later, not earlier); 3 with no real kickoff. With 0
  early in 526 the one-sided 95% upper bound on the early rate is 0.57%.
  So the rule ships (soccer_schedule.ESPN_SAME_DAY), with its guard: the
  picks it keeps open are counted each run, and it switches itself off if
  their void rate passes 1%.

    python soccer/engine/experiments/espn_close_check.py [--dry-run | --register]
"""
import argparse
import gzip
import hashlib
import io
import json
import subprocess
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
PLAN_FILE = Path(__file__).with_name("espn_close_check_plan.sha256")
OUT = Path(__file__).with_suffix(".json")
PLAN_START, PLAN_END = "PRE-REGISTERED PLAN", "POST-REGISTRATION NOTES"
PINNED = "520e6d649b3ed0a814971320b41783a61768d9c3"
FEED = "soccer/data/feed.json"
MATCHES = "soccer/data/matches"
LEAD = pd.Timedelta(minutes=60)
MIN_MATCHES = 300
MAX_CHANGED = 0.005
UK = "Europe/London"


# ---------------------------------------------------------------- registration

def plan_text(doc=None):
    doc = __doc__ if doc is None else doc
    return doc[doc.index(PLAN_START):doc.index(PLAN_END)]


def plan_sha256(doc=None):
    return hashlib.sha256(plan_text(doc).encode()).hexdigest()


def check_plan(path=PLAN_FILE, register=False):
    current, inputs = plan_sha256(), {"pinned_commit": PINNED}
    if path.exists():
        stored = json.loads(path.read_text())
        if stored["sha256"] != current:
            raise SystemExit(f"the pre-registered plan has changed since {stored['registered_at']}: "
                             f"{stored['sha256'][:12]} -> {current[:12]}")
        if stored["inputs"] != inputs:
            raise SystemExit(f"input moved since registration: {stored['inputs']} -> {inputs}")
        return stored
    if not register:
        raise SystemExit("not registered: run with --register first, commit and push the .sha256")
    stored = {"sha256": current, "inputs": inputs,
              "registered_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
              "note": "sha256 of espn_close_check plan_text() and the pinned commit whose history it reads, "
                      "written before the run; main() refuses to run if either moves"}
    path.write_text(json.dumps(stored, indent=1) + "\n")
    return stored


# ---------------------------------------------------------------- the history

def git(*args):
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, check=True).stdout


def versions(commit=PINNED):
    """[(sha, snapshot)] of every committed feed.json in `commit`'s history,
    oldest first (an unreadable version is skipped)."""
    shas = git("log", "--reverse", "--format=%H", commit, "--", FEED).decode().split()
    out = []
    for h in shas:
        try:
            out.append((h, json.loads(git("show", f"{h}:{FEED}"))))
        except (subprocess.CalledProcessError, ValueError):
            continue
    return out


def uk_date(t):
    return pd.Timestamp(t).tz_convert(UK).strftime("%Y-%m-%d")


def qualifying_reads(snap):
    """[(match key, A, K)] for one version (the plan's qualifying read)."""
    rows = snap.get("rows") or []
    fd_pairs = {(r["league"], r["season"], r["home"], r["away"]) for r in rows if r["source"] == "fixturedownload"}
    req = snap.get("requests") or {}
    out = []
    for r in rows:
        if r["source"] != "espn" or r.get("status") != "scheduled" or not r.get("time_confirmed") \
                or not r.get("kickoff_utc") or not r.get("uk_date"):
            continue
        if (r["league"], r["season"], r["home"], r["away"]) in fd_pairs:
            continue
        answered = req.get(r.get("request"))
        if not answered or not r.get("seen_at"):
            continue
        a, k = pd.Timestamp(answered), pd.Timestamp(r["kickoff_utc"])
        if uk_date(a) != r["uk_date"] or not pd.Timestamp(r["seen_at"]) < a or not a < k - LEAD:
            continue
        out.append(((r["league"], r["home"], r["away"], r["uk_date"]), a, k))
    return out


def espn_finals(vs):
    """{match key: kickoff} from the latest version with the match final."""
    out = {}
    for _, snap in vs:
        for r in snap.get("rows") or []:
            if r["source"] == "espn" and r.get("status") == "final" and r.get("kickoff_utc") and r.get("uk_date"):
                out[(r["league"], r["home"], r["away"], r["uk_date"])] = pd.Timestamp(r["kickoff_utc"])
    return out


def fd_kickoffs(leagues, commit=PINNED):
    """{match key: kickoff (UTC)} from the match archive as committed at
    `commit`, for the given leagues' files."""
    out = {}
    names = git("ls-tree", "-r", "--name-only", commit, MATCHES).decode().split()
    for name in names:
        parts = name.split("/")
        if len(parts) < 4 or parts[-2] not in leagues or not name.endswith(".csv.gz"):
            continue
        t = pd.read_csv(io.BytesIO(gzip.decompress(git("show", f"{commit}:{name}"))),
                        usecols=["league", "date", "home", "away", "kickoff"], dtype=str)
        t = t[t["kickoff"].notna()]
        for lg, d, h, a, k in t[["league", "date", "home", "away", "kickoff"]].itertuples(index=False):
            out[(lg, h, a, d)] = pd.Timestamp(k).tz_localize("UTC")
    return out


def reads_of(vs):
    reads = defaultdict(list)
    for _, snap in vs:
        for key, a, k in qualifying_reads(snap):
            reads[key].append((a, k))
    return reads


# ---------------------------------------------------------------- the run

def dry_run(vs):
    reads = reads_of(vs)
    return {"versions": len(vs), "matches": len(reads), "reads": sum(len(v) for v in reads.values()),
            "by_league": dict(Counter(k[0] for k in reads).most_common())}


def judge(reads, real):
    judged, early, changed, unknown = [], [], [], []
    per = defaultdict(lambda: {"judged": 0, "early": 0, "changed": 0})
    for key, rs in sorted(reads.items()):
        r = real.get(key)
        if r is None:
            unknown.append(key)
            continue
        judged.append(key)
        per[key[0]]["judged"] += 1
        detail = [{"read_at": str(a), "kickoff_read": str(k), "real": str(r)} for a, k in rs]
        if any(k - LEAD > r for _, k in rs):
            early.append({"match": list(key), "reads": detail})
            per[key[0]]["early"] += 1
        if any(k != r for _, k in rs):
            changed.append({"match": list(key), "reads": detail})
            per[key[0]]["changed"] += 1
    n = len(judged)
    share = len(changed) / n if n else None
    ok = n >= MIN_MATCHES and not early and share is not None and share < MAX_CHANGED
    return {"verdict": "PASS" if ok else "FAIL", "judged": n, "early": len(early), "changed": len(changed),
            "changed_share": share, "no_real_kickoff": len(unknown), "reads": sum(len(v) for v in reads.values()),
            "by_league": dict(sorted(per.items())), "early_matches": early, "changed_matches": changed,
            "no_real_kickoff_matches": [list(k) for k in unknown]}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="count the qualifying reads; no real kickoff read")
    ap.add_argument("--register", action="store_true", help="hash the plan and the pinned commit (once)")
    a = ap.parse_args(argv)
    if a.register:
        print(json.dumps(check_plan(register=True), indent=1))
        return
    t0 = time.time()
    vs = versions()
    if a.dry_run:
        print(json.dumps(dry_run(vs), indent=1))
        return
    stored = check_plan()
    if OUT.exists():
        raise SystemExit(f"{OUT.name} exists: this check runs once")
    reads = reads_of(vs)
    real = espn_finals(vs)
    real.update(fd_kickoffs({k[0] for k in reads}))          # football-data.co.uk's own wins
    result = dict(judge(reads, real), versions=len(vs), pinned_commit=PINNED,
                  generated=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                  seconds=round(time.time() - t0, 1), plan_sha256=stored["sha256"],
                  plan_registered_at=stored["registered_at"], plan=plan_text())
    OUT.write_text(json.dumps(result, indent=1) + "\n")
    print(result["verdict"], {k: result[k] for k in ("judged", "early", "changed", "changed_share",
                                                     "no_real_kickoff")})


if __name__ == "__main__":
    main()
