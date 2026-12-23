"""G1-03: scripts/power_check.py predicts a test's uncertainty from its
predictions alone (scripts/registered/power_prediction_plan.md)."""
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import power_check as pc  # noqa: E402


def test_an_arm_that_moves_nothing_has_no_uncertainty_and_the_predictor_never_reads_outcomes():
    assert pc.predicted_se([0.6, 0.3], [0.6, 0.3], [0.5, 0.5], ["a", "b"]) == 0
    src = (ROOT / "scripts" / "power_check.py").read_text()
    assert 'cols = ["event", "p_market", "p_baseline", arm]        # never "y"' in src


def test_the_prediction_is_the_event_grouped_spread_of_simulated_outcomes():
    """Rows drawn from q, scored many times: the event-grouped standard error
    of the mean difference averages to the prediction (within 5%)."""
    rng = random.Random(3)
    events = [f"e{i // 12}" for i in range(1200)]
    q = [rng.uniform(0.2, 0.8) for _ in events]
    p0 = [min(max(x + rng.gauss(0, 0.05), 0.05), 0.95) for x in q]
    p1 = [min(max(x + rng.gauss(0, 0.04), 0.05), 0.95) for x in p0]
    want = pc.predicted_se(p0, p1, q, events)
    got = []
    for _ in range(300):
        d = []
        for a, b, o in zip(p0, p1, q):
            y = rng.random() < o
            d.append(-math.log(b if y else 1 - b) + math.log(a if y else 1 - a))
        mean = sum(d) / len(d)
        sums = {}
        for g, x in zip(events, d):
            sums[g] = sums.get(g, 0.0) + x - mean
        got.append(math.sqrt(sum(s * s for s in sums.values())) / len(d))
    assert abs(sum(got) / len(got) / want - 1) < 0.05


def test_the_smallest_detectable_effect_is_the_two_sided_z_plus_the_power_z():
    assert math.isclose(pc.mde(0.001, 0.05), (1.959964 + 0.841621) * 0.001, rel_tol=1e-5)


PLAN_DIRS = ("engine/experiments", "nfl/engine/experiments", "soccer/engine/experiments", "parlays/engine/experiments",
             "scripts/registered")


def _plan_text(sha):
    """A registered plan's text: the .md beside its sha256, or the test
    script whose plan string it hashes (name less "_plan")."""
    stem = sha.name[: -len(".sha256")]
    for f in (sha.parent / f"{stem}.md", sha.parent / f"{stem[: -len('_plan')]}.py"):
        if f.exists():
            return f.read_text()
    return ""


def test_every_plan_registered_after_g1_03_states_what_it_can_detect():
    """G1-03's rule from here on: a new plan says its smallest detectable
    effect (scripts/power_check.py --rows ...) and, when it is above its
    kind's yardstick, that a fail is not evidence of no effect."""
    import json
    since = json.loads((ROOT / "scripts/registered/power_prediction_plan.sha256").read_text())["registered_at"]
    late = []
    for d in PLAN_DIRS:
        for sha in sorted((ROOT / d).glob("*_plan.sha256")):
            meta = json.loads(sha.read_text())
            if meta.get("registered_at", "") > since and "Smallest detectable effect" not in _plan_text(sha):
                late.append(str(sha.relative_to(ROOT)))
    assert late == []


def test_the_registry_on_file_is_what_the_result_files_give():
    """scripts/registered/registry.json is rebuilt from the committed result
    files (scripts/test_registry.py) - a test added without rebuilding it
    shows here."""
    import json
    import test_registry as tr
    on_file = json.loads((ROOT / "scripts/registered/registry.json").read_text())
    again = json.loads(json.dumps({"arms": tr.rows(), "kinds": tr.kinds(tr.rows())}, default=str))
    assert on_file["arms"] == again["arms"] and on_file["kinds"] == again["kinds"]
