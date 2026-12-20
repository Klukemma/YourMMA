"""Candidate A5: each fighter's professional record before the fight, in
every promotion, from Sherdog.

The UFC archive only knows a fighter's UFC bouts, so a debutant arrives with
nothing. Sherdog lists every professional bout with its date, and the
project has harvested it twice (harvest_sherdog.py):

  sherdog_ufc_records.jsonl.gz   every archive fighter, looked up by the
                                 archive's own name and verified against
                                 their first UFC bout (2,603 looked up);
  sherdog_records.jsonl.gz       both fighters of every Contender Series
                                 bout, verified against that bout (849).

world_bouts.csv.gz is NOT used. Its event pages cover only the promotions
Wikipedia has results pages for, so a count from them undercounts in a way
that depends on where a fighter fought, and its fighters' own record tables
exist because the fighter later succeeded (world_model.results_only has the
measurement). A count from it would not mean what a count from Sherdog
means, and the known flag would hide that.

COLUMNS, for each corner c in {r, b}:

  c_pre_bouts        professional bouts before this fight, any promotion:
                     wins + losses + draws. A no contest is not counted, as
                     in world_model.State;
  c_pre_winrate      (wins + 2.5) / (bouts + 5);
  c_pre_finish_rate  share of wins by KO/TKO or submission (world_model.FINISH
                     in the method); NaN when there are no wins yet;
  c_pre_ko_losses    losses by KO or TKO (world_model's "ko" in the method:
                     doctor stoppages, injuries and retirements included);
  c_pre_days_since   days since the previous professional bout, of any
                     result, no contest included; NaN when there is none;
  c_pre_known        1 when a record is matched to the fighter and usable at
                     this date, else 0 - and then the corner's other columns
                     are NaN.

  and pre_bouts_diff, pre_winrate_diff, pre_finish_rate_diff,
  pre_ko_losses_diff, pre_days_since_diff (red minus blue, NaN when either
  corner is unknown or either value is NaN) and pre_known_both.

  A NaN finish rate or days-since beside c_pre_known = 1 means "no win yet"
  or "no bout yet", not "unknown": the flag says which.

POINT IN TIME. Everything a fight's columns read is dated on or before it:

  - the numbers: the record's bouts dated strictly before the fight's date,
    minus the record's entry for this very fight (a bout up to
    SAME_BOUT_DAYS earlier against an opponent of this opponent's surname).
    Sherdog dates every matched archive bout the same day or one day later,
    never earlier, but a time zone could put one a day earlier, and a date
    cut alone would then count the fight's own result;
  - the identity (below): decided from the archive's bouts and names up to
    the fight's date, and this fight's date and opponent, which are known
    before it - never from a later bout or a later spelling;
  - a record is used only from the day it became knowable, its owner's first
    UFC appearance (or first Contender Series appearance, for the second
    file), as world_model.gated does.

A record is as complete as the day it was looked up (`looked_up`). For a
fight after that day, the fighter's archive bouts between the lookup and the
fight are added (results from the archive's own winner and method) unless
the page already holds them. A regional bout after the lookup cannot be seen;
the report counts the corner-fights this touches ("stale").

What no date cut can fix: every bout is read from today's Sherdog page, so a
result changed after the fact (a win overturned to a no contest) reads as it
stands now, and a famous fighter's early regional bouts may have been added
to Sherdog after the fight being described.

MATCHING an archive fighter to a record, at a fight on day d:

  1. The archive's fighter is its id, read through pending_rows._canon_ids
     (a sync's 'new_<hex>' / 'unk_<name>' placeholder is the real id it
     stands for), with the names that id carried on its bouts up to d.
  2. Candidates: the UFC-file record whose target IS one of those names (the
     harvest keyed it by the archive's own spelling), and any Contender-file
     record whose normalised target equals one. A record the harvest could
     not verify (a name-only match), or one with an undated bout, is never a
     candidate.
  3. A candidate is confirmed when it holds one of the fighter's archive
     bouts up to d that it must hold - dated LOOKUP_MARGIN_DAYS or more
     before its lookup: a bout within SAME_BOUT_DAYS against an opponent of
     that surname, or, while no other archive fighter has carried the name
     by d, a UFC event within UFC_EVENT_DAYS.
  4. When there is no such bout (a debutant looked up before the debut), a
     UFC-file record still counts, because the harvest verified it against
     their pre-UFC bouts - unless another archive fighter has carried the
     name by d. A Contender-file record gets no such exception: matched by
     name alone across two sources, it must hold an archive bout.
  5. REFUSED, so the corner is unknown: confirmed candidates that are two
     different Sherdog fighters, and a Sherdog fighter that a second archive
     fighter also confirms by d.

    python engine/candidate_debut.py         matching and coverage report

No outcome is computed here; a separate, pre-registered test measures the
columns.
"""

import argparse
import bisect
import datetime
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ENGINE = Path(__file__).resolve().parent
sys.path.insert(0, str(ENGINE))

import pending_rows
import world_model
from name_resolution import norm_name

ARCHIVE = ENGINE / "data" / "UFC_with_mmr_rebuilt_dedup.csv"
UFC_RECORDS = ENGINE / "data" / "sherdog_ufc_records.jsonl.gz"
CONTENDER_RECORDS = world_model.SHERDOG
SAME_BOUT_DAYS = 3        # an archive bout and a record bout are the same
                          # bout when this close and against the same surname
UFC_EVENT_DAYS = 1        # ... or, for a name nobody else holds, a UFC event
                          # this close
LOOKUP_MARGIN_DAYS = 2    # a bout this close to the lookup may not be on the
                          # page yet, so it cannot refute the record
SINCE = "2015-01-01"
CORNER = ("pre_bouts", "pre_winrate", "pre_finish_rate", "pre_ko_losses",
          "pre_days_since")
DIFFS = tuple(f"{c}_diff" for c in CORNER)
NEVER = 10 ** 9           # an ordinal day after every real one
_SUFFIX = {"jr", "sr", "ii", "iii", "iv", "v"}


def read_archive(path=ARCHIVE):
    """The archive with its ids as text (sync_greco._read_archive's reading)."""
    return pd.read_csv(path, low_memory=False, dtype=pending_rows.TEXT_COLUMNS,
                       float_precision="round_trip")


def load_records(path):
    """Rows of a Sherdog harvest file ([] when it does not exist)."""
    return world_model.load_sherdog(Path(path))


def _day(when):
    """A date as its proleptic ordinal (whole days), None when missing."""
    if when is None or (isinstance(when, float) and np.isnan(when)):
        return None
    try:
        return datetime.date.fromisoformat(str(when)[:10]).toordinal()
    except ValueError:
        when = pd.to_datetime(when, errors="coerce")
        return None if pd.isna(when) else when.toordinal()


def _surname(name):
    parts = [p for p in norm_name(name).split() if p not in _SUFFIX]
    return parts[-1] if parts else ""


class Bout:
    """One professional bout of one fighter; `date` is an ordinal day."""
    __slots__ = ("date", "result", "method", "opp", "event")

    def __init__(self, date, result, method, opp, event):
        self.date, self.result = date, result
        self.method = str(method or "").lower().replace(".", "")
        self.opp, self.event = opp, str(event or "").lower()


def _record_bouts(record):
    """A Sherdog record as Bouts, oldest first (an undated bout is left out
    here; Matcher refuses a record that has one)."""
    out = []
    for b in record.get("record") or []:
        when = _day(b.get("date"))
        if when is None:
            continue
        result = b.get("result")
        result = result if result in ("win", "loss", "draw") else "nc"
        out.append(Bout(when, result, b.get("method"),
                        _surname(b.get("opponent")), b.get("event")))
    out.sort(key=lambda b: b.date)
    return out


def _archive_result(row, corner):
    """win / loss / draw / nc for `corner` of an archive row."""
    other = "b" if corner == "r" else "r"
    winner_id = row.get("winner_id")
    if pd.notna(winner_id):
        if str(winner_id) == str(row.get(f"{corner}_id")):
            return "win"
        if str(winner_id) == str(row.get(f"{other}_id")):
            return "loss"
    winner = row.get("winner")
    if pd.notna(winner):
        if winner == row.get(f"{corner}_name"):
            return "win"
        if winner == row.get(f"{other}_name"):
            return "loss"
        return "nc"
    return "draw" if str(row.get("method", "")).lower().startswith(
        ("decision", "u-dec", "s-dec", "m-dec")) else "nc"


def fighters(archive):
    """({canonical id: {"bouts": [(day, opponent, event, result, method,
    own name)] oldest first, "names": {name: first day carried}}},
    {corner: [canonical id per row]}). Days are ordinals (_day)."""
    canon = pending_rows._canon_ids(archive)
    dates = [_day(d) for d in archive["date"]]
    out = defaultdict(lambda: {"bouts": [], "names": {}})
    ids = {"r": [], "b": []}
    for i, row in enumerate(archive.to_dict("records")):
        for c, o in (("r", "b"), ("b", "r")):
            raw = row.get(f"{c}_id")
            cid = canon.get(raw, raw) if pd.notna(raw) else None
            ids[c].append(cid)
            if cid is None or dates[i] is None:
                continue
            name = row.get(f"{c}_name")
            out[cid]["bouts"].append((dates[i], row.get(f"{o}_name"),
                                      str(row.get("event_name") or ""),
                                      _archive_result(row, c), row.get("method"),
                                      name if pd.notna(name) else None))
    for entry in out.values():
        entry["bouts"].sort(key=lambda b: b[0])
        for b in entry["bouts"]:
            if b[5] is not None:
                entry["names"].setdefault(b[5], b[0])
    return dict(out), ids


def _confirmed_from(record_bouts, archive_bouts, looked, ufc_event):
    """The first day of an archive bout the record must hold and does: by
    opponent surname, or (ufc_event=True) by a UFC event within a day.
    NEVER when there is none."""
    for day, opponent, *_ in archive_bouts:
        if day > looked - LOOKUP_MARGIN_DAYS:
            break
        want = _surname(opponent)
        for b in record_bouts:
            gap = abs(b.date - day)
            if gap > SAME_BOUT_DAYS:
                continue
            if (not ufc_event and want and b.opp == want) or (
                    ufc_event and gap <= UFC_EVENT_DAYS and b.event.startswith("ufc")):
                return day
    return NEVER


class Matcher:
    """Which Sherdog record, if any, is this archive fighter on day d.

    Built once; every question is answered from evidence dated up to d."""

    def __init__(self, archive_fighters, ufc_records, contender_records):
        self.fighters = archive_fighters
        by_target = defaultdict(list)
        for r in ufc_records:
            if r.get("id") and r.get("target"):
                by_target[r["target"]].append(("ufc", r))
        by_norm = defaultdict(list)
        for r in contender_records:
            if r.get("id") and r.get("target"):
                by_norm[norm_name(r["target"])].append(("contender", r))
        # who carried each (normalised) name, and from when
        self.owners = defaultdict(dict)
        for cid, f in archive_fighters.items():
            for name, since in f["names"].items():
                key = norm_name(name)
                self.owners[key][cid] = min(since, self.owners[key].get(cid, NEVER))
        self.skipped = Counter()
        self.candidates = {}
        self.claimants = defaultdict(set)
        for cid, f in archive_fighters.items():
            found = []
            for name, since in f["names"].items():
                for kind, rec in by_target.get(name, []) + by_norm.get(norm_name(name), []):
                    if not rec.get("verified"):
                        self.skipped[f"{kind}_unverified_by_harvest"] += 1
                        continue
                    looked = _day(rec.get("looked_up"))
                    if looked is None:
                        self.skipped[f"{kind}_no_lookup_date"] += 1
                        continue
                    bouts = _record_bouts(rec)
                    if len(bouts) != len(rec.get("record") or []):
                        # A bout that cannot be placed in time could be before
                        # or after any fight: the record is not used at all.
                        self.skipped[f"{kind}_has_undated_bouts"] += 1
                        continue
                    first_bout = f["bouts"][0][0]
                    if kind == "ufc":
                        # The harvest's first_ufc is the first bout under that
                        # NAME, later than the fighter's own debut when the
                        # archive renamed them.
                        firsts = [_day(rec.get("first_ufc")), first_bout]
                    else:
                        firsts = [_day(rec.get("first_contender"))]
                    firsts = [d for d in firsts if d is not None]
                    found.append({
                        "kind": kind, "sherdog_id": rec["id"], "bouts": bouts,
                        "looked_up": looked, "name": name, "name_since": since,
                        "disclosed": min(firsts) if firsts else None,
                        "by_opponent": _confirmed_from(bouts, f["bouts"], looked, False),
                        "by_ufc_event": _confirmed_from(bouts, f["bouts"], looked, True),
                        "first_bout": first_bout})
                    self.claimants[rec["id"]].add(cid)
            self.candidates[cid] = found

    def shared(self, cid, day):
        """Another archive fighter carried one of this fighter's names by day."""
        for name, since in self.fighters[cid]["names"].items():
            if since > day:
                continue
            if any(other != cid and first <= day
                   for other, first in self.owners[norm_name(name)].items()):
                return True
        return False

    def _accepts(self, cand, cid, day, shared):
        """How the candidate is confirmed on `day`, or None."""
        if cand["name_since"] > day:
            return None
        limit = min(day, cand["looked_up"] - LOOKUP_MARGIN_DAYS)
        if cand["by_opponent"] <= limit:
            return "opponent"
        if not shared and cand["by_ufc_event"] <= limit:
            return "ufc_event"
        if cand["kind"] == "ufc" and not shared and cand["first_bout"] > limit:
            return "harvest"
        return None

    def _accepted(self, cid, day):
        shared = self.shared(cid, day)
        out = []
        for cand in self.candidates.get(cid, []):
            how = self._accepts(cand, cid, day, shared)
            if how:
                out.append(dict(cand, how=how))
        return out

    def at(self, cid, day):
        """(source or None, reason). The source is the chosen candidate."""
        if cid not in self.candidates:
            return None, "not in archive"
        if not self.candidates[cid]:
            return None, "no record harvested"
        accepted = self._accepted(cid, day)
        if not accepted:
            return None, "no record confirmed"
        if len({a["sherdog_id"] for a in accepted}) > 1:
            return None, "refused: two Sherdog fighters"
        sid = accepted[0]["sherdog_id"]
        for other in self.claimants[sid] - {cid}:
            if (self.fighters[other]["bouts"][0][0] <= day
                    and any(a["sherdog_id"] == sid for a in self._accepted(other, day))):
                return None, "refused: Sherdog fighter claimed twice"
        best = max(accepted, key=lambda a: a["looked_up"])
        firsts = [a["disclosed"] for a in accepted if a["disclosed"] is not None]
        best["disclosed"] = min(firsts) if firsts else None
        if best["disclosed"] is not None and day < best["disclosed"]:
            return None, "before the record was knowable"
        return best, f"{best['kind']} by {best['how']}"


def _values(src, own_bouts, date, opponent):
    """The corner's columns on `date`, from the record plus the archive's
    bouts after its lookup; and how many archive bouts were added."""
    want = _surname(opponent)
    since = date - SAME_BOUT_DAYS
    prior = [b for b in src["bouts"] if b.date < date
             and not (b.date >= since and want and b.opp == want)]
    added = 0
    if date > src["looked_up"]:
        gap_from = src["looked_up"] - LOOKUP_MARGIN_DAYS
        for when, opp, event, result, method, _ in own_bouts:
            if not gap_from <= when < date:
                continue
            same = [b for b in src["bouts"] if abs(b.date - when) <= SAME_BOUT_DAYS
                    and (b.opp == _surname(opp) or b.event.startswith("ufc"))]
            if same:
                continue                       # already on the page
            prior.append(Bout(when, result, method, _surname(opp), event))
            added += 1
    wins = losses = draws = finishes = ko_losses = 0
    last = None
    for b in prior:
        last = b.date if last is None or b.date > last else last
        if b.result == "win":
            wins += 1
            finishes += any(m in b.method for m in world_model.FINISH)
        elif b.result == "loss":
            losses += 1
            ko_losses += "ko" in b.method
        elif b.result == "draw":
            draws += 1
    bouts = wins + losses + draws
    return {"pre_bouts": float(bouts),
            "pre_winrate": (wins + 2.5) / (bouts + 5),
            "pre_finish_rate": finishes / wins if wins else np.nan,
            "pre_ko_losses": float(ko_losses),
            "pre_days_since": float(date - last) if last is not None else np.nan,
            "pre_known": 1}, added


def build(archive, ufc_records=None, contender_records=None):
    """(columns, report). The records default to the two harvest files."""
    ufc_records = load_records(UFC_RECORDS) if ufc_records is None else ufc_records
    contender_records = (load_records(CONTENDER_RECORDS)
                         if contender_records is None else contender_records)
    found, ids = fighters(archive)
    matcher = Matcher(found, ufc_records, contender_records)
    dates = [_day(d) for d in archive["date"]]
    names = {c: archive[f"{c}_name"].tolist() for c in "rb"}
    unknown = dict({k: np.nan for k in CORNER}, pre_known=0)
    out = {f"{c}_{k}": [] for c in "rb" for k in CORNER + ("pre_known",)}
    reasons = Counter()
    stale = added_bouts = 0
    for i, date in enumerate(dates):
        for c, o in (("r", "b"), ("b", "r")):
            vals = unknown
            cid = ids[c][i]
            if cid is None or date is None:
                reasons["no id or date"] += 1
            else:
                src, why = matcher.at(cid, date)
                reasons[why] += 1
                if src is not None:
                    vals, added = _values(src, found[cid]["bouts"], date, names[o][i])
                    stale += date > src["looked_up"]
                    added_bouts += added
            for k in CORNER + ("pre_known",):
                out[f"{c}_{k}"].append(vals[k])
    frame = pd.DataFrame(out, index=archive.index)
    for c in "rb":
        frame[f"{c}_pre_known"] = frame[f"{c}_pre_known"].astype(int)
    both = (frame["r_pre_known"] == 1) & (frame["b_pre_known"] == 1)
    for k in CORNER:
        frame[f"{k}_diff"] = (frame[f"r_{k}"] - frame[f"b_{k}"]).where(both)
    frame["pre_known_both"] = both.astype(int)
    last_day = {cid: f["bouts"][-1][0] for cid, f in found.items()}
    fighter_outcome = Counter(matcher.at(cid, day)[1] for cid, day in last_day.items())
    report = {"corner_fights": dict(reasons),
              "fighters_at_their_last_bout": dict(fighter_outcome),
              "candidates_skipped": dict(matcher.skipped),
              "stale_corner_fights": int(stale),
              "archive_bouts_added_after_lookup": int(added_bouts),
              "refused": sorted({(cid, tuple(sorted(found[cid]["names"])), why)
                                 for cid, day in last_day.items()
                                 for why in [matcher.at(cid, day)[1]]
                                 if why.startswith("refused")})}
    return frame, report


def columns(archive, ufc_records=None, contender_records=None):
    """The A5 columns on `archive`'s index (see the module docstring)."""
    return build(archive, ufc_records, contender_records)[0]


def debut_flags(archive):
    """{corner: bool array}: the fighter has no archive bout dated before
    this one - a UFC debut, by canonical id."""
    found, ids = fighters(archive)
    dates = [_day(d) for d in archive["date"]]
    starts = {cid: [b[0] for b in f["bouts"]] for cid, f in found.items()}
    out = {}
    for c in "rb":
        out[c] = np.array([date is not None and bisect.bisect_left(
            starts.get(ids[c][i], []), date) == 0 for i, date in enumerate(dates)],
            dtype=bool)
    return out


def coverage(archive, frame, since=SINCE):
    """How many fights have a value. No outcome is read."""
    keep = (pd.to_datetime(archive["date"], errors="coerce") >= since).to_numpy()
    debut = debut_flags(archive)
    r = frame["r_pre_known"].to_numpy() == 1
    b = frame["b_pre_known"].to_numpy() == 1
    corners = np.concatenate([r[keep], b[keep]])
    debut_corner = np.concatenate([debut["r"][keep], debut["b"][keep]])
    any_debut = (debut["r"] | debut["b"])[keep]
    debutants_known = (np.where(debut["r"], r, True) & np.where(debut["b"], b, True))[keep]

    def share(mask):
        return round(float(mask.mean()), 4) if len(mask) else None

    return {"since": since,
            "fights": int(keep.sum()),
            "red_known": share(r[keep]),
            "blue_known": share(b[keep]),
            "both_known": share((r & b)[keep]),
            "corners_known": share(corners),
            "debut_corners": int(debut_corner.sum()),
            "debut_corners_known": share(corners[debut_corner]),
            "fights_with_a_debutant": int(any_debut.sum()),
            "every_debutant_known": share(debutants_known[any_debut]),
            "both_corners_known": share((r & b)[keep][any_debut])}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--archive", default=str(ARCHIVE))
    parser.add_argument("--since", default=SINCE)
    args = parser.parse_args(argv)
    archive = read_archive(args.archive)
    frame, report = build(archive)
    for section in ("corner_fights", "fighters_at_their_last_bout",
                    "candidates_skipped"):
        print(f"  {section.replace('_', ' ')}")
        for key, value in sorted(report[section].items()):
            print(f"    {key:<44}{value:>8}")
    print(f"  stale corner-fights (fight after the lookup)  {report['stale_corner_fights']:>6}")
    print(f"  archive bouts added after a lookup            "
          f"{report['archive_bouts_added_after_lookup']:>6}")
    for cid, names, why in report["refused"]:
        print(f"  {why}: {cid} {list(names)}")
    cov = coverage(archive, frame, args.since)
    print(f"\n  coverage, fights since {cov.pop('since')}")
    for key, value in cov.items():
        print(f"    {key:<44}{value!s:>8}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
