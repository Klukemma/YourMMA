"""G1-15: every library is pinned exactly, every workflow installs from the
pinned file, and the canary still runs the newest releases."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_every_requirement_is_pinned_and_every_workflow_installs_it():
    reqs = [l.split("#")[0].strip() for l in (ROOT / "engine/requirements.txt").read_text().splitlines()]
    reqs = [r for r in reqs if r]
    assert reqs and all(re.fullmatch(r"[A-Za-z0-9_.-]+==[0-9][0-9A-Za-z.]*", r) for r in reqs), reqs
    for wf in ("nfl.yml", "soccer.yml", "parlays.yml", "update-dataset.yml", "dispatcher.yml"):
        assert "pip install -r engine/requirements.txt" in (ROOT / ".github/workflows" / wf).read_text(), wf
    canary = (ROOT / ".github/workflows/canary.yml").read_text()
    assert "s/[<>=!~].*$//" in canary and "pip install --upgrade -r newest.txt" in canary


def test_each_sport_says_what_refits_automatically():
    for readme in ("engine", "nfl", "soccer", "parlays"):
        assert "## What refits automatically, and what never does" in (ROOT / readme / "README.md").read_text()
