"""Failure alerts the owner sees (F1-15): one GitHub issue per workflow and
a line in the app.

    python scripts/runner_alert.py failed --workflow NFL --status nfl/app/data/runner.json
    python scripts/runner_alert.py ok     --workflow NFL --status nfl/app/data/runner.json

`failed` (a workflow's last step, run only when the run failed):
  - names the step that failed, read from the run's own jobs (Actions API);
  - writes the app's status file, so the app can say "The last update failed
    at 22:39 (Tests)";
  - opens the issue "Runner failing: <workflow>", mentioning the repository
    owner, or comments on the open one - at most one comment a day.
`ok` (before a successful run's commit):
  - writes the status file back to {"failing": false} - the same bytes every
    time, so a run that was already fine commits nothing new;
  - closes the open issue, saying which run recovered.

`card-change --body-file F` (the UFC check-card run, F1-11, when it
flagged a bout): opens the issue "UFC card changed since the prediction",
mentioning the owner, or comments on the open one - only when what it says
has changed since its last word.

GitHub's own failure e-mail goes to whoever last edited the schedule, which
here is an automated author, so failures went unseen for days (the NFL
game-day runs of 2026-12-20 and 12-21). Uses `gh api` (REST) with the run's
GITHUB_TOKEN; needs `issues: write` and `actions: read`.
"""
import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

TITLE = "Runner failing: {}"
OK = {"failing": False}
QUIET = timedelta(hours=20)     # at most one comment a day (a little under, so a daily run still comments)


def gh(args, payload=None):
    """`gh api` with JSON in and out; None when it fails (an alert must not
    raise over the failure it reports)."""
    cmd = ["gh", "api", *args]
    if payload is not None:
        cmd += ["--input", "-"]
    try:
        out = subprocess.run(cmd, input=json.dumps(payload) if payload is not None else None,
                             capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as e:
        print(f"gh api {args[0] if args else ''}: {e}", file=sys.stderr)
        return None
    if out.returncode != 0:
        print(f"gh api {' '.join(args)}: {out.stderr.strip()[:300]}", file=sys.stderr)
        return None
    return json.loads(out.stdout) if out.stdout.strip() else {}


def stamp(t):
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def failed_step(jobs, run_job=None):
    """The first step that failed in this run's jobs (this job's first, when
    named), or None."""
    jobs = sorted((jobs or {}).get("jobs", []), key=lambda j: j.get("name") != run_job)
    for job in jobs:
        for step in job.get("steps") or []:
            if step.get("conclusion") == "failure":
                return step.get("name")
    return None


def open_issue(repo, title, api=gh):
    issues = api([f"repos/{repo}/issues?state=open&per_page=100"]) or []
    return next((i for i in issues if i.get("title") == title and "pull_request" not in i), None)


def last_said(repo, issue, api=gh):
    """When the issue was last spoken in: its newest comment, else its opening."""
    comments = api([f"repos/{repo}/issues/{issue['number']}/comments?per_page=100"]) or []
    times = [c.get("created_at") for c in comments if c.get("created_at")] or [issue.get("created_at")]
    return datetime.strptime(max(times), "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)


def on_failure(repo, workflow, step, run_url, owner, now, api=gh):
    """Open the issue, or comment on it once a day. Returns what was done."""
    title = TITLE.format(workflow)
    what = f"`{step}`" if step else "a step this alert could not name"
    issue = open_issue(repo, title, api)
    if issue is None:
        body = (f"@{owner} the {workflow} runner failed at {stamp(now)} in {what}.\n\n"
                f"Run: {run_url}\n\nThis issue closes itself on the next run that succeeds; "
                "while it is open, the app says its last update failed.")
        api([f"repos/{repo}/issues", "-X", "POST"], {"title": title, "body": body})
        return "opened"
    if now - last_said(repo, issue, api) < QUIET:
        return "quiet"
    api([f"repos/{repo}/issues/{issue['number']}/comments", "-X", "POST"],
        {"body": f"Still failing at {stamp(now)}, in {what}. Run: {run_url}"})
    return "commented"


def on_success(repo, workflow, run_url, now, api=gh):
    issue = open_issue(repo, TITLE.format(workflow), api)
    if issue is None:
        return "none open"
    api([f"repos/{repo}/issues/{issue['number']}/comments", "-X", "POST"],
        {"body": f"Recovered at {stamp(now)}: {run_url}"})
    api([f"repos/{repo}/issues/{issue['number']}", "-X", "PATCH"], {"state": "closed", "state_reason": "completed"})
    return "closed"


CARD_TITLE = "UFC card changed since the prediction"


def on_card_change(repo, body, owner, now, api=gh):
    """F1-11: open the issue, or comment when the flags say something new."""
    issue = open_issue(repo, CARD_TITLE, api)
    if issue is None:
        api([f"repos/{repo}/issues", "-X", "POST"],
            {"title": CARD_TITLE, "body": f"@{owner} {body}\n\nChecked at {stamp(now)}."})
        return "opened"
    comments = api([f"repos/{repo}/issues/{issue['number']}/comments?per_page=100"]) or []
    last = (comments[-1].get("body") if comments else issue.get("body")) or ""
    if body.strip() in last:
        return "unchanged"
    api([f"repos/{repo}/issues/{issue['number']}/comments", "-X", "POST"],
        {"body": f"{body}\n\nChecked at {stamp(now)}."})
    return "commented"


def write_status(path, status):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(status, indent=1, sort_keys=True) + "\n")


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True).returncode == 0


def commit_status(path, message, run=git, tries=3):
    """Commit the status file alone and push it - rebasing onto whatever
    another run pushed meanwhile - so the app hears of the failure even
    though the run's own commit never happened. False when it could not."""
    if run("diff", "--quiet", "--", str(path)) and run("ls-files", "--error-unmatch", str(path)):
        return True          # unchanged: already says so
    run("config", "user.name", "github-actions[bot]")
    run("config", "user.email", "41898282+github-actions[bot]@users.noreply.github.com")
    if not (run("add", "--", str(path)) and run("commit", "-m", message, "--", str(path))):
        return False
    branch = subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], capture_output=True,
                            text=True).stdout.strip() or "main"
    for _ in range(tries):
        if run("push", "origin", f"HEAD:{branch}"):
            return True
        run("pull", "--rebase", "--autostash", "origin", branch)
    return run("push", "origin", f"HEAD:{branch}")


def main(argv=None, api=gh, now=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("outcome", choices=("failed", "ok", "card-change"))
    ap.add_argument("--workflow")
    ap.add_argument("--body-file", help="card-change: the flags, as the issue should say them")
    ap.add_argument("--status", help="the app's status file; omitted for a run that writes no app data")
    ap.add_argument("--commit", action="store_true",
                    help="on failure, commit and push the status file alone (the run's own commit never ran)")
    a = ap.parse_args(argv)
    now = now or datetime.now(timezone.utc)
    repo = os.environ.get("GITHUB_REPOSITORY")
    run_url = f"{os.environ.get('GITHUB_SERVER_URL', 'https://github.com')}/{repo}/actions/runs/{os.environ.get('GITHUB_RUN_ID')}"
    if a.outcome == "card-change":
        body = Path(a.body_file).read_text().strip()
        owner = os.environ.get("GITHUB_REPOSITORY_OWNER") or (repo or "/").split("/")[0]
        print(f"card change: issue {on_card_change(repo, body, owner, now, api) if repo else 'not raised (no repository)'}")
        return 0
    if not a.workflow:
        ap.error("--workflow is required for failed and ok")
    if a.outcome == "ok":
        if a.status:
            write_status(a.status, OK)
        print(f"{a.workflow}: ok; issue {on_success(repo, a.workflow, run_url, now, api) if repo else 'not checked (no repository)'}")
        return 0
    step = failed_step(api([f"repos/{repo}/actions/runs/{os.environ.get('GITHUB_RUN_ID')}/jobs"]) if repo else None,
                       os.environ.get("GITHUB_JOB"))
    if a.status:
        write_status(a.status, {"failing": True, "failed_at": stamp(now), "step": step, "workflow": a.workflow,
                                "run_url": run_url})
    done = on_failure(repo, a.workflow, step, run_url, os.environ.get("GITHUB_REPOSITORY_OWNER") or repo.split("/")[0],
                      now, api) if repo else "not raised (no repository)"
    print(f"{a.workflow}: failed in {step or 'an unnamed step'}; issue {done}")
    if a.status and a.commit and not commit_status(a.status, f"{a.workflow}: the last run failed ({step or 'step unknown'})"):
        print("::warning::the failure status could not be pushed; the issue still says so")
    return 0


if __name__ == "__main__":
    sys.exit(main())
