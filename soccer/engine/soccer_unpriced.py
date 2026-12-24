"""The pick of a match whose price is not posted yet, as the pre-registered
experiments/price_ratings_test.py decided it (registered 2026-12-24, run
once, PASS): the chances read off the market's prices of both clubs'
earlier matches (soccer_price_ratings, the measured module, unchanged), with
the model alone's own gap as a second input - in every league the test
shipped it to. Everything is read from the result file: the chosen
combination, the leagues, the record the app prints. Nothing is typed here.

Where it applies, a row the shipped pick gave the model alone (basis
"model") gets the candidate's home / draw / away and basis "ratings"; a row
the candidate has no chance for (a club with no rating yet) keeps the model
alone. A league the test did not ship to keeps the model alone. Without the
result file, or with a verdict other than PASS, nothing changes.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

import soccer_price_ratings as spr

RESULT = Path(__file__).resolve().parent / "experiments" / "price_ratings_test.json"
BASIS = "ratings"


def read(path=None):
    try:
        return json.loads(Path(path or RESULT).read_text())
    except (OSError, ValueError):
        return None


def shipped_leagues(result):
    if not result or result.get("verdict") != "PASS":
        return []
    return sorted(c for c, ok in (result.get("ships") or {}).items() if ok)


def apply(frame, preds, blended, path=None, log=print):
    """blended (soccer_model.shipped_pick's frame) with the candidate's
    chances on its "model" rows in the shipped leagues; returns (blended,
    info) - info says how many rows changed and from which refit."""
    result = read(path)
    leagues = shipped_leagues(result)
    if not leagues:
        return blended, {"applied": 0, "reason": "the test's result is not on file or did not pass"}
    ch = result["chosen"]
    w = spr.walk(frame, ch["k"], ch["shrink"])
    p, thetas = spr.chances(frame, w, preds, ch["blend"], ch["rest"], warm=spr.first_seasons(frame))
    rows = ((blended["basis"] == "model").to_numpy() & frame["league"].isin(leagues).to_numpy()
            & np.isfinite(p).all(axis=1))
    out = blended.copy()
    out.loc[rows, ["p_h", "p_d", "p_a"]] = p[rows]
    out.loc[rows, "basis"] = BASIS
    last = pd.to_datetime(frame.loc[rows, "date"]).max() if rows.any() and "date" in frame else None
    used = [t for t in thetas if last is not None and pd.Timestamp(t) <= last]
    info = {"applied": int(rows.sum()), "leagues": leagues, "refit": max(used) if used else None}
    log(f"   no price yet: {info['applied']} rows read off the clubs' recent prices (refit {info['refit']})")
    return out, info


def record(result=None):
    """What performance.json carries for the app's Method tab and the live
    record's backtest column: the test's verdict and numbers, per league."""
    r = result if result is not None else read()
    if not r:
        return {"missing_reason": "the test has not been run"}
    keep = ("verdict", "rule", "rows", "log_loss", "pooled", "by_group", "market_rows", "top_outcome_happened",
            "chosen", "dev", "generated", "plan_registered_at")
    out = {k: r.get(k) for k in keep}
    out["test"] = "soccer/engine/experiments/price_ratings_test.py"
    out["leagues"] = shipped_leagues(r)
    out["by_league"] = {c: {"group": v.get("group"), "confirm": v.get("confirm"), "dev": v.get("dev")}
                        for c, v in (r.get("by_league") or {}).items()}
    return out


def backtest_of(league, result=None):
    """(log loss, matches) of the candidate in the league's confirmation
    period, or (None, 0)."""
    r = result if result is not None else read()
    conf = (((r or {}).get("by_league") or {}).get(league) or {}).get("confirm") or {}
    return conf.get("candidate"), conf.get("n") or 0
