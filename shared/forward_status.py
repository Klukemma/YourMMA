"""A registered forward test's status for performance.json: its verdict
once run, else when it was registered and the day it is judged on or
after. Read from the test's own files; None when it was never registered."""
import json
from pathlib import Path


def status(script):
    script = Path(script)
    result, plan = script.with_suffix(".json"), script.with_name(f"{script.stem}_plan.sha256")
    try:
        r = json.loads(result.read_text())
        v = r.get("verdict") or {}
        return {"test": script.name, "status": "run", "verdict": v.get("verdict"), "primary": v.get("primary"),
                "reason": v.get("reason"), "generated": r.get("generated")}
    except (OSError, ValueError):
        pass
    try:
        p = json.loads(plan.read_text())
    except (OSError, ValueError):
        return None
    return {"test": script.name, "status": "registered", "registered_at": p.get("registered_at"),
            "judged_on_or_after": p.get("not_before")}
