"""F1-15: a failed run opens one issue (one comment a day after), the app's
status file says what failed, and the next success closes the issue and
clears the file."""
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import runner_alert as ra  # noqa: E402

T0 = datetime(2026, 12, 21, 22, 39, tzinfo=timezone.utc)


class FakeGitHub:
    def __init__(self):
        self.issues, self.comments, self.calls = [], {}, []

    def __call__(self, args, payload=None):
        path, method = args[0], (args[args.index("-X") + 1] if "-X" in args else "GET")
        self.calls.append((method, path))
        if path.endswith("/jobs"):
            return {"jobs": [{"name": "run", "steps": [{"name": "Install", "conclusion": "success"},
                                                       {"name": "Tests", "conclusion": "failure"},
                                                       {"name": "Commit", "conclusion": "skipped"}]}]}
        if "/issues?" in path:
            return [i for i in self.issues if i["state"] == "open"]
        if path.endswith("/issues") and method == "POST":
            n = len(self.issues) + 1
            self.issues.append(dict(payload, number=n, state="open", created_at=self.now))
            self.comments[n] = []
            return self.issues[-1]
        n = int(path.split("/issues/")[1].split("/")[0].split("?")[0])
        if "/comments" in path:
            if method == "POST":
                self.comments[n].append(dict(payload, created_at=self.now))
            return self.comments[n]
        if method == "PATCH":
            self.issues[n - 1].update(payload)
        return {}


def _run(gh, outcome, now, status, monkeypatch):
    gh.now = ra.stamp(now)
    monkeypatch.setenv("GITHUB_REPOSITORY", "owner/repo")
    monkeypatch.setenv("GITHUB_REPOSITORY_OWNER", "owner")
    monkeypatch.setenv("GITHUB_RUN_ID", "42")
    return ra.main([outcome, "--workflow", "NFL", "--status", str(status)], api=gh, now=now)


def test_a_failure_opens_one_issue_then_one_comment_a_day_and_a_success_closes_it(tmp_path, monkeypatch):
    gh, status = FakeGitHub(), tmp_path / "runner.json"
    _run(gh, "failed", T0, status, monkeypatch)
    (issue,) = gh.issues
    assert issue["title"] == "Runner failing: NFL" and issue["body"].startswith("@owner the NFL runner failed")
    assert "`Tests`" in issue["body"] and "/actions/runs/42" in issue["body"]
    assert json.loads(status.read_text()) == {"failing": True, "failed_at": "2026-12-21T22:39:00Z", "step": "Tests",
                                              "workflow": "NFL",
                                              "run_url": "https://github.com/owner/repo/actions/runs/42"}
    _run(gh, "failed", T0 + timedelta(hours=3), status, monkeypatch)          # same day: quiet
    assert len(gh.issues) == 1 and gh.comments[1] == []
    _run(gh, "failed", T0 + timedelta(hours=21), status, monkeypatch)         # next day: one comment
    assert len(gh.comments[1]) == 1 and "Still failing" in gh.comments[1][0]["body"]
    _run(gh, "failed", T0 + timedelta(hours=22), status, monkeypatch)
    assert len(gh.comments[1]) == 1
    _run(gh, "ok", T0 + timedelta(hours=23), status, monkeypatch)
    assert gh.issues[0]["state"] == "closed" and "Recovered" in gh.comments[1][-1]["body"]
    assert json.loads(status.read_text()) == {"failing": False}
    before = status.read_bytes()
    _run(gh, "ok", T0 + timedelta(hours=24), status, monkeypatch)            # nothing new to commit
    assert status.read_bytes() == before and len(gh.issues) == 1


def test_an_alert_never_raises_over_the_failure_it_reports(tmp_path, monkeypatch):
    status = tmp_path / "runner.json"
    assert _run(lambda *a, **k: None, "failed", T0, status, monkeypatch) == 0     # the API answered nothing
    assert json.loads(status.read_text())["step"] is None


def test_every_runner_alerts_on_failure_and_clears_on_success():
    """Each of the four workflows ends with the failure alert, clears the
    status before its commit, and may write issues and read its jobs."""
    for wf, status in (("nfl.yml", "nfl/app/data/runner.json"), ("soccer.yml", "soccer/app/data/runner.json"),
                       ("parlays.yml", "parlays/app/data/runner.json"),
                       ("update-dataset.yml", "app/data/runner.json")):
        text = (ROOT / ".github" / "workflows" / wf).read_text()
        assert "issues: write" in text and "actions: read" in text, wf
        assert f"scripts/runner_alert.py failed" in text and f"--status {status}" in text, wf
        assert text.index("scripts/runner_alert.py ok") < text.rindex("git add"), wf


def test_the_monthly_canary_runs_every_suite_on_the_newest_libraries_and_alerts():
    """F1-17: the newest version of every requirement (the floors dropped),
    all four suites each run whatever the last did, and the F1-15 alert."""
    import subprocess
    text = (ROOT / ".github" / "workflows" / "canary.yml").read_text()
    line = next(l.strip() for l in text.splitlines() if "newest.txt" in l and l.strip().startswith("sed"))
    names = subprocess.run(["bash", "-c", line.replace("> newest.txt", "")], cwd=ROOT, capture_output=True,
                           text=True).stdout.split()
    assert names == ["pandas", "numpy", "scipy", "scikit-learn", "xgboost", "optuna", "requests"]
    for suite in ("engine/tests", "nfl/engine/tests", "soccer/engine/tests", "parlays/engine/tests"):
        assert f"python -m pytest {suite}" in text
    assert text.count("if: always()") >= 4 and "pip install --upgrade -r newest.txt" in text
    assert 'runner_alert.py failed --workflow "Library canary"' in text and "--status" not in text


def test_a_card_change_opens_its_own_issue_and_speaks_again_only_when_it_changes(tmp_path, monkeypatch):
    """F1-11: the fight-week check's flags."""
    gh = FakeGitHub()
    gh.now = ra.stamp(T0)
    monkeypatch.setenv("GITHUB_REPOSITORY", "owner/repo")
    monkeypatch.setenv("GITHUB_REPOSITORY_OWNER", "owner")
    body = tmp_path / "b.md"
    body.write_text("- A vs B: B is listed against **C** (odds list).\n")
    ra.main(["card-change", "--body-file", str(body)], api=gh, now=T0)
    assert [i["title"] for i in gh.issues] == [ra.CARD_TITLE] and gh.issues[0]["body"].startswith("@owner ")
    ra.main(["card-change", "--body-file", str(body)], api=gh, now=T0 + timedelta(days=1))
    assert gh.comments[1] == []                                     # nothing new: silent
    body.write_text("- A vs B: missing from the odds list since 2027-01-20T15:00:00Z.\n")
    ra.main(["card-change", "--body-file", str(body)], api=gh, now=T0 + timedelta(days=2))
    assert len(gh.comments[1]) == 1 and "missing" in gh.comments[1][0]["body"]
