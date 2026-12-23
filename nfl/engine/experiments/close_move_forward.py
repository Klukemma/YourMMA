"""G1-05's NFL forward test: when our raw model disagreed with the price we
first logged, did the price then move toward the model by kickoff?

PRE-REGISTERED PLAN - written 2026-12-23, before any game it judges was
logged. A forward test: it reads only games first logged after this plan
was registered, and it is run once, on or after 2028-01-15 (after the 2027
regular season's last game).

  The games. Every regular-season game (game_type REG) in
  nfl/data/prediction_history.json whose first_logged is at or after this
  plan's registered_at and whose kickoff is on or before 2028-01-12, with a
  `first` block holding model_prob and market_prob (the numbers frozen when
  the game was first logged: the raw model's home chance and the price's
  home chance, cut removed, at market.as_of) and a close_prob (nflverse's
  closing moneyline, cut removed - nfl_close.attach, G1-05's ledger). A game
  without either is left out and counted, with the reason.

  The measure, per game: x = first.model_prob - first.market_prob (how far
  the raw model sat from the price we logged), y = close_prob -
  first.market_prob (how far the price moved by the close). The slope of y
  on x, with an intercept, by least squares; its standard error clustered
  by week (shared/cluster_slope.py). A slope above zero says the price
  moved toward our model: the model held something the market absorbed
  only later.

  The rule. PASS if slope / se > 1.644854 (one-sided, 5%). Also required
  for the verdict to stand: at least 240 of the 2027 regular season's 272
  games have a close (the ledger's coverage target); below that the test
  is reported NOT RUN with the coverage, and nothing is decided.

  What follows. A pass leads to a registered test of a larger model share
  when we price early; a fail makes "pure market for the NFL winner" a
  candidate test. Neither changes a pick by itself. The result goes to
  performance.json (track_record.close_record.forward_test), not the phone.

  What was seen before. On the 2026 season's 143 graded games, with the
  final logged price (the first one was not kept yet), the slope was 0.034
  (se 0.026, correlation 0.15; the brainstorm quoted 0.19). Those games are
  not in this test: they were logged before registration.

  Smallest detectable effect (from --dry-run on those 2026 games, already
  seen and excluded: x from the final logged price, y to the close; the
  week-clustered se, 10 weeks, scaled by sqrt(143 / 300) to the ~300 games
  of the window): se about 0.018, so a slope of (1.644854 + 0.841621) x
  0.018 = 0.044 is caught 80% of the time. The 2026 slope, 0.034, is below
  that: if the first price moves toward the model no more than the final
  one did, this test will likely miss it - underpowered for an effect that
  size: a fail is not evidence of no effect. The first price is older than
  the final one, so its moves to the close are larger, which helps. The
  kind "price moves toward the model" has no past effects in
  scripts/registered/registry.json: no yardstick.

POST-REGISTRATION NOTES - added after registration. Nothing above this line
changes: its sha256 is in close_move_forward_plan.sha256.

    cd nfl/engine && python experiments/close_move_forward.py [--dry-run | --register]
"""
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENGINE = HERE.parent
ROOT = ENGINE.parent.parent
for p in (ENGINE, ROOT / "shared"):
    sys.path.insert(0, str(p))
import cluster_slope  # noqa: E402
import prereg_v1 as pr  # noqa: E402

HORIZON_KICKOFF = "2028-01-12"
NOT_BEFORE = "2028-01-15"
SEASON = 2027
TARGET = 240
GAMES = 272
Z = 1.644854
POWER_Z = 0.841621
WINDOW = 300
LOG = ENGINE.parent / "data" / "prediction_history.json"
TEST = pr.Test(__file__, __doc__, inputs={}, not_before=NOT_BEFORE)


def rows(log, since, through=HORIZON_KICKOFF, first=True):
    """([(x, y, week key)], {reason: count}) of the REG games logged since
    `since` with kickoff on or before `through`."""
    out, left = [], {}
    for p in (log.get("picks") or {}).values():
        if p.get("game_type") != "REG" or str(p.get("first_logged", "")) < since \
                or str(p.get("kickoff", ""))[:10] > through:
            continue
        f = (p.get("first") or {}) if first else p
        m, k, c = f.get("model_prob"), f.get("market_prob"), p.get("close_prob")
        why = None
        if m is None or k is None:
            why = "no first model or market number" if first else "no logged model or market number"
        elif c is None:
            why = p.get("close_reason") or ("not graded yet" if p.get("correct") is None else "no close")
        if why:
            left[why] = left.get(why, 0) + 1
            continue
        out.append((float(m) - float(k), float(c) - float(k), f"{p['season']}-{int(p['week']):02d}"))
    return out, left


def fit(rs):
    return cluster_slope.slope([r[0] for r in rs], [r[1] for r in rs], [r[2] for r in rs])


def dry_run(test):
    import nfl_close
    import nfl_data as nd
    log = json.loads(LOG.read_text())
    seen = [p for p in log["picks"].values() if p.get("season") == 2026]
    copy = {"picks": {p["game_id"]: dict(p) for p in seen}}
    nfl_close.attach(copy, nd.load_games())
    rs, left = rows(copy, "", "2026-12-31", first=False)
    f = fit(rs)
    se_w = f["se"] * math.sqrt(f["n"] / WINDOW) if f["se"] else None
    return {"seen_2026": f, "left_out": left, "se_at_window": se_w, "window": WINDOW,
            "smallest_detectable_slope": (Z + POWER_Z) * se_w if se_w else None}


def judge(test, stored):
    import nfl_close
    import nfl_data as nd
    log = json.loads(LOG.read_text())
    nfl_close.attach(log, nd.load_games())     # a close posted since the last run, on a copy only
    rs, left = rows(log, stored["registered_at"])
    season = [p for p in log["picks"].values() if p.get("season") == SEASON and p.get("game_type") == "REG"]
    with_close = sum(p.get("close_prob") is not None for p in season)
    f = fit(rs)
    rule = (f"PASS if the week-clustered slope of (close - first price) on (first model - first price) is above "
            f"zero, z > {Z} (one-sided 5%), with at least {TARGET} of {GAMES} {SEASON} regular-season games closed")
    primary = {"slope": f["slope"], "se": f["se"], "z": f["z"], "games": f["n"], "weeks": f["clusters"],
               "closed_2027": with_close}
    body = {"fit": f, "left_out": left, "coverage": {"season": SEASON, "games_logged": len(season),
                                                    "with_close": with_close, "target": TARGET, "of": GAMES}}
    if with_close < TARGET or f["z"] is None:
        return pr.not_run(f"coverage {with_close} of {GAMES} closes, below the {TARGET} the plan requires"
                          if with_close < TARGET else "too few games to fit", rule, primary), body
    return pr.verdict(f["z"] > Z, rule, primary), body


if __name__ == "__main__":
    sys.exit(TEST.main(sys.argv[1:], run=judge, dry_run=dry_run))
