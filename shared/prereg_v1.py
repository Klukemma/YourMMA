"""G1-01: the shared pre-registration helper, version 1.

For tests registered after this file landed (2026-12-23). A test finished
before it keeps its own guards and is never moved onto it: its file must stay
the code that produced its committed result. A change to this file is a new
file (prereg_v2.py), never an edit. Every plan registered on it hashes this
file's bytes together with its own text, so an edited helper makes those
plans refuse to run instead of quietly changing how they run.

A test on it keeps its plan in its module docstring, between "PRE-REGISTERED
PLAN" and "POST-REGISTRATION NOTES", and runs its three steps through main():

    sys.path.insert(0, str(<repo> / "shared"))
    import prereg_v1 as pr
    TEST = pr.Test(__file__, __doc__, inputs={"games": pr.from_git("nfl/data/games.csv.gz")})
    TEST.main(argv, run=judge, dry_run=power)

    python <test>.py --dry-run    the smallest detectable effect; reads no judged outcome
    python <test>.py --register   writes <test>_plan.sha256 - commit and PUSH it, then
    python <test>.py              runs once and writes <test>.json, never overwritten

What register() pins in <test>_plan.sha256:
  sha256         of the plan text followed by this helper's sha256
  helper         {"file": "shared/prereg_v1.py", "sha256": ...}
  inputs         {name: {"path", "sha256", "commit", "from_git"}}: each input's
                 bytes, which must be committed when the plan is registered
                 (commit = HEAD then). A run reads the working copy while it
                 hashes the same. An input wrapped in from_git() - one a
                 workflow rewrites - is then read from git at that commit; any
                 other moved input refuses the run.
  not_before     a forward test's horizon (an ISO date) or null: a run before
                 it refuses, so nothing is decided early
  registered_at
register() refuses a plan that does not state its "Smallest detectable
effect" (G1-03), and a plan that names a parlay and a gate but does not
state each secondary gate's "Null failure rate" at 20% or under (G1-04,
below).

The result, <test>.json, one layout for every test:
  verdict        {"verdict": "PASS" | "FAIL" | "NOT RUN", "pass": true/false/null,
                  "rule": the plan's rule in one sentence, "primary": the numbers
                  the rule read, "reason": why NOT RUN, else null}
  body           everything else the test reports (secondaries, by year, ...)
  plan_sha256, helper_sha256, registered_at, inputs, not_before, generated, plan

G1-04 (b), the rule for secondary gates, from the first plan on this helper:
  * No gate on a parlay profit figure (a ticket's or a profile's return): its
    intervals run to several units, so real gains fail it by chance. A change
    that moves parlay legs is gated instead on the legs' own predictions, as
    non-inferiority in the right direction: the upper bound of (arm minus
    shipped) leg log loss below a margin stated in the plan.
  * Each secondary gate states, before registration, how often it fails when
    nothing real changed - null_failure_rate(), which swaps the arm's and the
    baseline's labels on whole groups (cards, weeks) - in a line beginning
    "Null failure rate". A gate above 20% is rewritten before registering.

G1-19, two reported arms for a feature test, run through the candidate's own
code (never a reason to pass):
  * placebo(): the candidate's values shuffled among the rows that have one,
    keeping exactly which rows are missing. If it gains about as much as the
    real values (placebo_reading), the gain came from who has data.
  * canary_values() / canary_check(): an outcome-derived value is planted in
    the candidate's raw source table, before its join, so it travels the same
    path; its arm must show a large gain, or the run stops as broken.
"""
import argparse
import hashlib
import json
import math
import random
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HELPER = Path(__file__).resolve()
PLAN_START, PLAN_END = "PRE-REGISTERED PLAN", "POST-REGISTRATION NOTES"
MDE_LINE = "Smallest detectable effect"
NULL_LINE = "Null failure rate"
NULL_MAX = 0.20
VERDICTS = ("PASS", "FAIL", "NOT RUN")


class Refused(SystemExit):
    """A guard said no: nothing was run or written."""


class CanaryDidNotFire(SystemExit):
    """G1-19: the planted outcome did not come through the join."""


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def helper_sha256():
    return sha256_bytes(HELPER.read_bytes())


def plan_text(doc):
    """The plan: the docstring from "PRE-REGISTERED PLAN" up to "POST-REGISTRATION NOTES"."""
    if PLAN_START not in doc or PLAN_END not in doc:
        raise Refused(f"the docstring needs a {PLAN_START!r} section ended by {PLAN_END!r}")
    return doc[doc.index(PLAN_START):doc.index(PLAN_END)]


def plan_sha256(doc, helper=None):
    """The plan's text followed by this helper's sha256, hashed together."""
    return sha256_bytes((plan_text(doc) + "\n" + (helper or helper_sha256())).encode())


def from_git(path):
    """An input a workflow rewrites: read at the registration commit once the
    working copy has moved."""
    return {"path": str(path), "from_git": True}


def _now():
    return datetime.now(timezone.utc)


def _stamp(t):
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def _clean(x):
    """JSON-safe: NaN and infinity become null, numpy scalars plain numbers."""
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if hasattr(x, "item") and not isinstance(x, (str, bytes)):
        try:
            x = x.item()
        except (TypeError, ValueError):
            pass
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return None
    return x


def plan_rules(text):
    """Why a plan may not be registered on this helper, or None."""
    if MDE_LINE not in text:
        return f"the plan does not state its {MDE_LINE!r} (G1-03)"
    if re.search(r"parlay", text, re.I) and re.search(r"\bgate", text, re.I):
        rates = [float(m.group(1)) / 100 for line in text.splitlines() if NULL_LINE in line
                 for m in re.finditer(r"(\d+(?:\.\d+)?)\s*%", line)]
        if not rates:
            return f"the plan names a parlay but no secondary gate states its {NULL_LINE!r} (G1-04)"
        if max(rates) > NULL_MAX:
            return (f"a secondary gate fails {max(rates):.0%} of the time when nothing real changed, "
                    f"above {NULL_MAX:.0%}: rewrite it before registering (G1-04)")
    return None


class Test:
    """One pre-registered test: its plan (the module docstring), its pinned
    inputs (name -> repo path, or from_git(path)) and, for a forward test, the
    date before which it may not run."""

    def __init__(self, module_file, doc, inputs=None, not_before=None, root=None):
        self.file = Path(module_file).resolve()
        self.doc = doc
        self.root = Path(root or ROOT)
        self.inputs = {k: (v if isinstance(v, dict) else {"path": str(v), "from_git": False})
                       for k, v in (inputs or {}).items()}
        self.not_before = not_before
        self.sha_file = self.file.with_name(self.file.stem + "_plan.sha256")
        self.out = self.file.with_suffix(".json")

    # ---------------------------------------------------------------- git
    def _git(self, *args):
        return subprocess.run(["git", "-C", str(self.root), *args], capture_output=True)

    def _head(self):
        r = self._git("rev-parse", "HEAD")
        return r.stdout.decode().strip() if r.returncode == 0 else None

    def _blob(self, commit, rel):
        if not commit:
            return None
        r = self._git("show", f"{commit}:{rel}")
        return r.stdout if r.returncode == 0 else None

    # ---------------------------------------------------------------- register
    def register(self, now=None):
        if self.sha_file.exists():
            raise Refused(f"{self.sha_file.name} exists: the plan is registered once")
        text = plan_text(self.doc)
        why = plan_rules(text)
        if why:
            raise Refused(why)
        commit = self._head()
        inputs = {}
        for name, spec in self.inputs.items():
            rel = spec["path"]
            try:
                data = (self.root / rel).read_bytes()
            except OSError:
                raise Refused(f"input {name}: {rel} cannot be read")
            sha = sha256_bytes(data)
            blob = self._blob(commit, rel)
            if blob is None or sha256_bytes(blob) != sha:
                raise Refused(f"input {name}: commit {rel} first - the registered bytes must be in git")
            inputs[name] = {"path": rel, "sha256": sha, "commit": commit, "from_git": spec["from_git"]}
        helper = helper_sha256()
        stored = {"sha256": plan_sha256(self.doc, helper),
                  "helper": {"file": "shared/prereg_v1.py", "sha256": helper},
                  "inputs": inputs, "not_before": self.not_before,
                  "registered_at": _stamp(now or _now()),
                  "note": "sha256 of the plan text and of shared/prereg_v1.py, and of each input, written "
                          "before the run; the run refuses if any has moved"}
        self.sha_file.write_text(json.dumps(stored, indent=1) + "\n")
        return stored

    def stored(self):
        if not self.sha_file.exists():
            raise Refused("not registered: run with --register first, then commit and push the .sha256")
        return json.loads(self.sha_file.read_text())

    # ---------------------------------------------------------------- check
    def check(self, now=None):
        """The registration, after every guard: the helper and the plan are
        the registered bytes, every input can be read as registered, the
        result does not exist yet and a forward test's horizon has passed."""
        stored = self.stored()
        helper = helper_sha256()
        if stored["helper"]["sha256"] != helper:
            raise Refused(f"shared/prereg_v1.py has changed since this plan was registered "
                          f"({stored['helper']['sha256'][:12]} -> {helper[:12]}): a change to the helper "
                          f"is a new file, prereg_v2.py")
        current = plan_sha256(self.doc, helper)
        if stored["sha256"] != current:
            raise Refused(f"the pre-registered plan has changed since {stored['registered_at']}: "
                          f"{stored['sha256'][:12]} -> {current[:12]}")
        if {k: v["path"] for k, v in stored["inputs"].items()} != {k: v["path"] for k, v in self.inputs.items()}:
            raise Refused("the test's inputs are not the registered ones")
        for name in stored["inputs"]:
            self.read(name, stored)
        if self.out.exists():
            raise Refused(f"{self.out.name} exists: this test runs once")
        if stored.get("not_before") and _stamp(now or _now())[:10] < stored["not_before"]:
            raise Refused(f"a forward test: it is judged on or after {stored['not_before']}, not before")
        return stored

    def read(self, name, stored=None):
        """(bytes, where they came from) of a registered input; refuses
        bytes that are not the registered ones."""
        reg = (stored or self.stored())["inputs"][name]
        try:
            data = (self.root / reg["path"]).read_bytes()
        except OSError:
            data = None
        if data is not None and sha256_bytes(data) == reg["sha256"]:
            return data, "working copy"
        if reg.get("from_git"):
            blob = self._blob(reg["commit"], reg["path"])
            if blob is not None and sha256_bytes(blob) == reg["sha256"]:
                return blob, f"git {reg['commit'][:12]}"
            raise Refused(f"input {name}: {reg['path']} has moved and commit "
                          f"{str(reg['commit'])[:12]} cannot supply the registered bytes")
        raise Refused(f"input {name}: {reg['path']} has moved since registration "
                      f"(sha256 {reg['sha256'][:12]})")

    # ---------------------------------------------------------------- result
    def write_result(self, verdict, body, stored=None, now=None):
        """<test>.json in the one layout; never overwrites."""
        if self.out.exists():
            raise Refused(f"{self.out.name} exists: not overwritten")
        if verdict.get("verdict") not in VERDICTS:
            raise ValueError(f"verdict must be one of {VERDICTS}")
        stored = stored or self.stored()
        out = {"verdict": verdict, "body": body,
               "plan_sha256": stored["sha256"], "helper_sha256": stored["helper"]["sha256"],
               "registered_at": stored["registered_at"], "inputs": stored["inputs"],
               "not_before": stored.get("not_before"), "generated": _stamp(now or _now()),
               "plan": plan_text(self.doc)}
        self.out.write_text(json.dumps(_clean(out), indent=1, allow_nan=False) + "\n")
        return self.out

    def main(self, argv=None, run=None, dry_run=None):
        """--register, --dry-run or the one run. run(test, stored) returns
        (verdict, body); dry_run(test) returns what it prints."""
        ap = argparse.ArgumentParser(description=(self.doc or "").split("\n")[0])
        ap.add_argument("--dry-run", action="store_true", help="the power estimate only; reads no judged outcome")
        ap.add_argument("--register", action="store_true", help="hash the plan and inputs (once, before the run)")
        a = ap.parse_args(argv)
        if a.register:
            print(json.dumps(self.register(), indent=1))
            return 0
        if a.dry_run:
            print(json.dumps(_clean(dry_run(self)), indent=1))
            return 0
        stored = self.check()
        verdict, body = run(self, stored)
        print(json.dumps(_clean(verdict), indent=1))
        print("wrote", self.write_result(verdict, body, stored))
        return 0


def verdict(passed, rule, primary):
    """The verdict block of a test that ran."""
    return {"verdict": "PASS" if passed else "FAIL", "pass": bool(passed), "rule": rule,
            "primary": primary, "reason": None}


def not_run(reason, rule, primary=None):
    """The verdict block of a test whose guard (coverage, a broken canary...) stopped it."""
    return {"verdict": "NOT RUN", "pass": None, "rule": rule, "primary": primary, "reason": reason}


# -------------------------------------------------------------------- G1-04

def null_failure_rate(gate, groups, draws=1000, seed=0):
    """How often `gate` fails when nothing real changed. Each draw swaps the
    arm's and the baseline's labels on a random half of `groups` (each group
    - a card, a week - swapped whole, so what its rows share stays
    together); gate(swapped: frozenset of groups) returns True when the gate
    passes on the relabelled rows."""
    rng = random.Random(seed)
    groups = sorted(set(groups), key=str)
    failed = sum(not gate(frozenset(g for g in groups if rng.random() < 0.5)) for _ in range(draws))
    return {"draws": draws, "failed": failed, "rate": failed / draws if draws else None, "seed": seed,
            "groups": len(groups)}


# -------------------------------------------------------------------- G1-19

def placebo(values, seed):
    """A candidate's value columns (a DataFrame) with each column's values
    shuffled among the rows that have one: a row missing a value (NaN or
    infinite) stays missing, so who has data is exactly as before, and the
    values keep their spread but lose any tie to the outcome. Missingness
    flags are not passed in: they stay as they are."""
    import numpy as np
    rng = np.random.default_rng(seed)
    out = values.copy()
    for c in out.columns:
        v = out[c].to_numpy(float, copy=True)
        known = np.isfinite(v)
        v[known] = rng.permutation(v[known])
        out[c] = v
    return out


def placebo_reading(real, placebo_mean, share=0.5):
    """Reported, never a gate. real, placebo_mean: the mean log-loss
    difference (arm minus baseline; below zero is a gain) of the real values
    and of the placebo."""
    if real is None or placebo_mean is None:
        return {"ratio": None, "reading": "not measured"}
    if real >= 0:
        return {"ratio": None, "reading": "the real values gained nothing, so there is no gain to explain"}
    ratio = placebo_mean / real
    if ratio >= share:
        return {"ratio": ratio, "reading": "the placebo gained about as much as the real values: the gain "
                                           "may come from which rows have a value, not from the values"}
    return {"ratio": ratio, "reading": "the placebo gained much less than the real values: the gain is "
                                       "in the values, not in which rows have one"}


def canary_values(outcome, seed, noise=0.5):
    """An outcome-derived value to plant in a candidate's raw source table:
    the outcome (0/1) plus seeded normal noise, so it is strongly, but not
    perfectly, informative."""
    import numpy as np
    rng = np.random.default_rng(seed)
    y = np.asarray(outcome, float)
    return y + rng.normal(0.0, noise, len(y))


def canary_check(mean, hi, min_gain):
    """The canary arm's log-loss difference (arm minus baseline): it must
    gain at least `min_gain` with its upper bound below zero, or the join
    path is broken and nothing the run measured is read."""
    fired = mean is not None and hi is not None and mean <= -min_gain and hi < 0
    out = {"mean": mean, "hi": hi, "min_gain": min_gain, "fired": bool(fired)}
    if not fired:
        raise CanaryDidNotFire(f"the canary did not fire ({mean} with upper bound {hi}, needed a gain of "
                               f"{min_gain} or more): the candidate's join path is broken")
    return out
