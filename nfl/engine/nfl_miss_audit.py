"""G1-09: the data-quality audit of every graded NFL pick, worst miss first.

Two fixed checks on every graded pick (shared/pick_audit.py does the
counting and writes nfl/data/miss_audit.json):

  qb_not_started    the quarterback logged for a side (home_qb / away_qb, its
                    gsis id) is not the starter nflverse's schedule lists for
                    that side once the game is played (home_qb_id / away_qb_id)
  price_far_from_close
                    the logged market price (the home side, cut removed) sits
                    more than PRICE_GAP from the closing price (G1-05's
                    close_prob; from the schedule when the pick has none yet):
                    a wrong line, or late news the price behind the pick missed

A side with no logged id, or a game with no close, is counted as not
checked, never as right. A flag never voids a pick.
"""
import math
import sys
from pathlib import Path

import nfl_close
import nfl_data as nd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "shared"))
import pick_audit  # noqa: E402

OUT = nd.DATA / "miss_audit.json"
PRICE_GAP = 0.10
GAMES = "nfl/data/games.csv.gz"
LOG = "nfl/data/prediction_history.json"
CHECKS = {
    "qb_not_started": "the quarterback logged for a side is not the starter nflverse lists for it",
    "price_far_from_close": f"the logged market price sits more than {PRICE_GAP:.2f} from the closing price "
                            "(cut removed both sides)",
}


def _loss(p):
    q = float(p["pick_prob"]) if p["correct"] else 1.0 - float(p["pick_prob"])
    return -math.log(min(max(q, 1e-12), 1.0))


def rows(log, games):
    starters = {}
    if games is not None and len(games):
        for g in games[games["played"]].itertuples(index=False):
            starters[g.game_id] = {"home": (g.home_qb_id, g.home_qb), "away": (g.away_qb_id, g.away_qb)}
    close = nfl_close.closes(games)
    out = []
    for gid, p in sorted(log.get("picks", {}).items()):
        if p.get("void") or p.get("correct") is None or p.get("pick_prob") is None:
            continue
        flags, unchecked = [], []
        s = starters.get(gid)
        for side in ("home", "away"):
            logged = p.get(f"{side}_qb") or {}
            st = (s or {}).get(side)
            if not logged.get("id") or st is None or not isinstance(st[0], str):
                unchecked.append(f"qb_not_started:{side}")
                continue
            if logged["id"] != st[0]:
                flags.append({"check": "qb_not_started", "side": side, "team": p.get(side),
                              "logged": logged.get("name"), "logged_id": logged["id"],
                              "logged_source": logged.get("source"), "started": st[1], "started_id": st[0],
                              "source": f"{GAMES} game_id={gid} {side}_qb_id; {LOG} picks[{gid}].{side}_qb"})
        if all(f"qb_not_started:{side}" in unchecked for side in ("home", "away")):
            unchecked.append("qb_not_started")
        c = p.get("close_prob")
        c = close.get(gid) if c is None else c
        if c is None or p.get("market_prob") is None:
            unchecked.append("price_far_from_close")
        elif abs(float(p["market_prob"]) - float(c)) > PRICE_GAP:
            flags.append({"check": "price_far_from_close", "logged": float(p["market_prob"]), "close": float(c),
                          "gap": round(abs(float(p["market_prob"]) - float(c)), 6),
                          "price_as_of": (p.get("market") or {}).get("as_of"),
                          "market_source": p.get("market_source"),
                          "source": f"{GAMES} game_id={gid} home_ml/away_ml; {LOG} picks[{gid}].market_prob"})
        out.append({"id": gid, "loss": _loss(p), "missed": not p["correct"], "flags": flags,
                    "unchecked": [u for u in unchecked if ":" not in u],
                    "pick": p.get("pick"), "pick_prob": p.get("pick_prob"), "kickoff": p.get("kickoff"),
                    "final": p.get("final")})
    return out


def audit(log, games, path=OUT):
    """Run the checks and write the audit; returns its payload."""
    rs = rows(log, games)
    through = max((r["kickoff"] for r in rs if r.get("kickoff")), default=None)
    payload = dict(pick_audit.summary(rs, CHECKS, through=through), sport="NFL", log=LOG,
                   checks_sources={"qb_not_started": GAMES, "price_far_from_close": GAMES})
    pick_audit.write(path, payload)
    return payload
