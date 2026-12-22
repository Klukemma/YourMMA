"""Which tests read a file their own scheduled run rewrites (F1-17).

The rule: a test that reads a file the run itself rewrites may block that
run only if it guards what the run writes - the file's shape, point-in-time
order, the pick log - never because a number stored in it still reproduces.
A test that checks a stored number is marked `snapshot`: the workflow runs
those after the run, reported and never a gate (nfl.yml and soccer.yml
already do this for the snapshot checks). The NFL outage of December 2026
was this class: a test reading sgp2_backtest.json, which the run's own
replay rewrites, blocked every game-day run.

How it is checked: while the suite runs, Python's audit hook sees every
file a test (or its fixtures) opens for reading. A read of a file under
the paths the suite's workflow commits is allowed in a blocking test only
when the suite's conftest lists that path in READS with the reason it is
safe. Anything else is unclassified: it fails the session when run by
hand, and in GitHub Actions it is a warning annotation - this check must
never be the thing that blocks a game-day run.

`DATA_READS_SURVEY=<file>` writes every read (test, path, classified or
not) to that file as JSON, for review.
"""
import fnmatch
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_paths(workflow):
    """The paths a workflow's run commits, read off its own commit steps:
    every PATHS="..." list and every plain `git add <path>`."""
    text = (ROOT / workflow).read_text()
    paths = set()
    for m in re.finditer(r'PATHS="([^"]+)"', text):
        paths |= set(m.group(1).split())
    for m in re.finditer(r"git add (?!--)([\w./-]+)", text):
        paths.add(m.group(1))
    return sorted(paths)


class Reads:
    """Records reads of run-written files, by the test running them."""

    def __init__(self, workflow, allowed, skip=None):
        self.workflow = workflow
        skip = dict(skip or {})
        self.roots = [(p, os.path.join(str(ROOT), p)) for p in run_paths(workflow) if p not in skip]
        self.allowed = dict(allowed)
        self.current = None
        self.snapshot = False
        self.seen = {}          # (nodeid, relpath) -> snapshot-marked
        self._busy = False

    def hook(self, event, args):
        if event != "open" or self.current is None or self._busy:
            return
        self._busy = True
        try:
            path, mode, flags = (tuple(args) + (None, None, None))[:3]
            if isinstance(path, int) or path is None:
                return
            if isinstance(mode, str) and any(c in mode for c in "wax+"):
                return
            if isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT):
                return
            full = os.path.abspath(os.fsdecode(path))
            if full.endswith((".py", ".pyc")):      # code, not what a run writes
                return
            for rel, root in self.roots:
                if (full.startswith(root) if rel.endswith("/") else full == root):
                    key = (self.current, os.path.relpath(full, str(ROOT)))
                    self.seen[key] = self.seen.get(key, True) and self.snapshot
                    break
        except Exception:     # an audit hook must never break the code it watches
            pass
        finally:
            self._busy = False

    def classified(self, rel):
        return next((why for pat, why in self.allowed.items() if fnmatch.fnmatch(rel, pat)), None)

    def unclassified(self):
        """(test, path) pairs a blocking test read with no reason given."""
        return sorted((t, p) for (t, p), snap in self.seen.items() if not snap and not self.classified(p))


def install(config_module_globals, workflow, allowed, skip=None):
    """Wire the check into a suite's conftest: call at import with the
    conftest's globals(), the workflow that runs the suite and its READS;
    `skip`: {path the workflow commits: why no scheduled run writes it}."""
    reads = Reads(workflow, allowed, skip)
    sys.addaudithook(reads.hook)
    import pytest

    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_protocol(item, nextitem):
        reads.current = item.nodeid
        reads.snapshot = item.get_closest_marker("snapshot") is not None
        yield
        reads.current = None

    # A module that reads a file while it is imported reads it on every run,
    # whatever -m selects, and can break collection: a blocking read.
    @pytest.hookimpl(hookwrapper=True)
    def pytest_make_collect_report(collector):
        outer = reads.current
        reads.current, reads.snapshot = f"{collector.nodeid} (on import)", False
        yield
        reads.current = outer

    def pytest_sessionfinish(session, exitstatus):
        survey = os.environ.get("DATA_READS_SURVEY")
        if survey:
            Path(survey).write_text(json.dumps(
                [{"test": t, "path": p, "snapshot": s, "reason": reads.classified(p)}
                 for (t, p), s in sorted(reads.seen.items())], indent=1) + "\n")
        bad = reads.unclassified()
        if not bad:
            return
        lines = [f"{t} reads {p}" for t, p in bad]
        head = (f"{len(bad)} read(s) of files {workflow} rewrites, by blocking tests, with no reason in READS "
                "(shared/data_reads.py says what to do)")
        if os.environ.get("GITHUB_ACTIONS") == "true":
            print(f"::warning title=Unclassified data reads::{head}: " + "; ".join(lines[:20]))
        else:
            sys.stderr.write("\n" + head + ":\n  " + "\n  ".join(lines) + "\n")
            session.exitstatus = 1

    config_module_globals["pytest_runtest_protocol"] = pytest_runtest_protocol
    config_module_globals["pytest_sessionfinish"] = pytest_sessionfinish
    config_module_globals["pytest_make_collect_report"] = pytest_make_collect_report
    return reads
