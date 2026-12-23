"""C1-01: a same-game ticket chance that knows its legs move together. One
pre-registered test, run once.

PRE-REGISTERED PLAN - written 2026-12-23, before this file fitted anything
or scored any arm.

  The question. A ticket's chance on the phone is the product of its legs'
  chances, as if they were unrelated, and the stake box turns it into "Fair
  odds at the product chance" - the number Stake's quote is set against.
  Legs in one game are linked: a scorer and the OVER land together more
  often than the product says, a scorer and the UNDER less. A small map
  per ticket kind that adjusts the product by which leg pairs the ticket
  holds, leaving every leg's own chance as it is, would make that line
  honest.

  What was seen before. The approved spec's recount on the v2 replay
  (MEDIUM with a pick's-team TD and the OVER hit 24.0% against a product of
  18.4%, n 513; with the UNDER 18.8% against 18.7%, n 356; with the other
  team's TD about 9%) and the per-kind chance bins the app shows (the v1 and
  v2 replays' kindRecord lines). Those cover 2014-2025, so the 2020-2025
  scoring below is not free of prior exposure; 2026's live tickets are.

  The tickets. Built and decided (won or lost) tickets of the four kinds
  (small, medium, large, rookie):
    FIT    nfl/data/sgp_backtest_tickets.csv.gz (v1's replay), seasons
           2014-2019;
    TEST   v1's replay AND nfl/data/sgp2_backtest_tickets.csv.gz (v2's
           replay), seasons 2020-2025, pooled;
    LIVE   every ticket logged before kickoff and graded in nfl/data/
           prediction_history.json (sgp-v1 and sgp-v2), season 2026.
  A ticket's legs come from its keys (TD:<player>, WIN:<team>,
  SPREAD:<team>, TOTAL:OVER|UNDER); a TD leg's team is the player's team
  in that game's box score (nfl/data/player_games.csv.gz; live, the leg's
  own team); a TD leg with no box-score row has no team and counts in no
  team pair.

  The pair counts. n_OVER = (TD legs) if the ticket holds the OVER, else 0;
  n_UNDER likewise; n_OWN = TD legs on the team of the ticket's result leg
  (WIN or SPREAD); n_OTHER = TD legs on the other team (both 0 with no
  result leg); n_TDTD = (TD legs choose 2).

  The arms. Every chance is clipped to [0.001, 0.999] before scoring.
    PROD   the ticket's product chance (`chance`), as shown today.
    BIN    the hit rate of FIT's tickets of the same kind in the same
           product bin (v2's app edges: 0, .025, .05, .10, .15, .20, .25,
           .30, .40, .45, .50, .60, 1), or the kind's FIT hit rate for a bin
           FIT does not reach: the bin line, made out of sample.
    LINKS  per kind, logit p = a + b logit(PROD) + c_OVER n_OVER + c_UNDER
           n_UNDER + c_OWN n_OWN + c_OTHER n_OTHER + c_TDTD n_TDTD, fitted
           once on FIT by logistic regression with an L2 penalty of 1e-4 on
           every coefficient but a (there only so a count that never varies
           in a kind is identified; it moves no prediction measurably).
  The measure: mean log loss per ticket; differences paired ticket by
  ticket, standard errors clustered by game.

  The rule. LINKS SHIPS - the stake box's "Fair odds at the product chance"
  becomes "est. chance with same-game links" and its fair odds - only if
    (a) on TEST, LINKS minus PROD and LINKS minus BIN each have a 95%
        interval (mean +/- 1.959964 SE) wholly below zero, and
    (b) on LIVE, LINKS's mean log loss is not above PROD's nor above BIN's
        (point estimates: about a hundred tickets).
  Otherwise the line stays as it is and the result is written down. The
  ticket's own product chance stays on the card either way.

  Reported, never gating: each arm's log loss by kind on TEST and LIVE;
  the fitted coefficients; the mean chance against the hit rate per arm
  and kind; TEST split into v1's and v2's replays.

  Smallest detectable effect (G1-03, from --dry-run, which fits nothing and
  uses no outcome beyond keeping the decided tickets: power_check.predicted_se of a proxy arm built from the
  spec's own lifts - the product times 1.21 per TD x OVER pair and 0.80 per
  TD x UNDER pair - against PROD on TEST's tickets, the product as the
  outcome chance, clustered by game; 80% power at 1.959964):
    LINKS vs PROD   0.00209 log loss a ticket (predicted SE 0.00075,
                    7,354 tickets, 1,693 games)
  BIN moves chances by about as much, so its line is of the same size. The
  kind "NFL ticket chance log loss" has no past effects in
  scripts/registered/registry.json: no yardstick. A fail smaller than that
  is not evidence that the links do not matter.

  One run; the result file is never overwritten. The plan's text and the
  input files are hashed into sgp_links_test_plan.sha256 at registration,
  and main() refuses to run if either has moved.

POST-REGISTRATION NOTES - added after registration. Nothing above this line
changes: its sha256 is in sgp_links_test_plan.sha256 and main() refuses to
run if it moves.

  Run once, 2026-12-23 (plan sha256 in sgp_links_test_plan.sha256,
  registered at the commit "Register C1-01"). Result in
  sgp_links_test.json. VERDICT: SHIPS.
    TEST (7,354 tickets, 1,693 games; hit 19.7%): log loss PROD 0.43201,
         BIN 0.43395, LINKS 0.42773. LINKS - PROD -0.00428 (SE 0.00121;
         -0.00665 to -0.00190); LINKS - BIN -0.00622 (SE 0.00173; -0.00962
         to -0.00282): both clear zero.
    LIVE (107 tickets, 35 games of 2026): PROD 0.49364, BIN 0.50080, LINKS
         0.49237: not worse than either.
  Reported, never gating: LINKS beat PROD in every kind on TEST and in
  both replays (v1 -0.00465, v2 -0.00290). Mean chance on TEST: PROD
  18.3%, LINKS 19.2%, hit 19.7% - the product reads the tickets low.
  The coefficients' split between the intercept and the team counts is
  not identified where every ticket of a kind has one result leg and one
  TD with a team (SMALL: a -5.73 with c_OWN 5.77, c_OTHER 5.13); the
  predictions are. So the live map (nfl_sgp_links.linked_chance) gives no
  linked chance - the product line, with the reason - for a ticket whose
  TD leg has no team, where those numbers would extrapolate; every logged
  ticket's TD leg carries its team.

    python nfl/engine/experiments/sgp_links_test.py --dry-run    the power line (fits nothing, no result read)
    python nfl/engine/experiments/sgp_links_test.py --register   hash the plan and inputs (once)
    python nfl/engine/experiments/sgp_links_test.py              the test, once
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ENGINE = HERE.parent
ROOT = ENGINE.parents[1]
DATA = ENGINE.parent / "data"
sys.path.insert(0, str(ROOT / "scripts"))

PLAN_FILE = HERE / "sgp_links_test_plan.sha256"
OUT = HERE / "sgp_links_test.json"
PLAN_START, PLAN_END = "PRE-REGISTERED PLAN", "POST-REGISTRATION NOTES"
INPUTS = {"v1_replay": DATA / "sgp_backtest_tickets.csv.gz", "v2_replay": DATA / "sgp2_backtest_tickets.csv.gz",
          "player_games": DATA / "player_games.csv.gz", "prediction_history": DATA / "prediction_history.json"}
KINDS = ("small", "medium", "large", "rookie")
EDGES = (0.0, 0.025, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.45, 0.50, 0.60, 1.0)
PAIRS = ("n_over", "n_under", "n_own", "n_other", "n_tdtd")
FIT, TEST, LIVE = (2014, 2019), (2020, 2025), (2026, 2026)
CLIP = (0.001, 0.999)
L2 = 1e-4
Z, POWER_Z = 1.959964, 0.841621


def plan_text(doc=None):
    doc = __doc__ if doc is None else doc
    return doc[doc.index(PLAN_START):doc.index(PLAN_END)]


def plan_sha256(doc=None):
    return hashlib.sha256(plan_text(doc).encode()).hexdigest()


def input_hashes():
    return {k: hashlib.sha256(Path(p).read_bytes()).hexdigest() for k, p in INPUTS.items()}


def check_plan(path=PLAN_FILE, register=False):
    current, inputs = plan_sha256(), input_hashes()
    if path.exists():
        stored = json.loads(path.read_text())
        if stored["sha256"] != current:
            raise SystemExit(f"the pre-registered plan has changed since {stored['registered_at']}: "
                             f"{stored['sha256'][:12]} -> {current[:12]}")
        moved = [k for k, v in stored["inputs"].items() if inputs.get(k) != v]
        if moved:
            raise SystemExit(f"input files moved since registration: {moved}")
        return stored
    if not register:
        raise SystemExit("not registered: run with --register first, commit and push the .sha256")
    stored = {"sha256": current, "inputs": inputs,
              "registered_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
              "note": "sha256 of sgp_links_test plan_text() and of its input files, written before any fit; "
                      "main() refuses to run if either moves"}
    path.write_text(json.dumps(stored, indent=1) + "\n")
    return stored


# ---------------------------------------------------------------- pair counts

def pair_counts(keys, td_team):
    """The plan's pair counts for one ticket: `keys` its leg keys,
    `td_team` {TD key: team or None}."""
    tds = [k for k in keys if k.startswith("TD:")]
    res = [k.split(":", 1)[1] for k in keys if k.startswith(("WIN:", "SPREAD:"))]
    total = next((k.split(":", 1)[1] for k in keys if k.startswith("TOTAL:")), None)
    team = res[0] if res else None
    n = len(tds)
    return {"n_over": n if total == "OVER" else 0, "n_under": n if total == "UNDER" else 0,
            "n_own": sum(1 for k in tds if team is not None and td_team.get(k) == team),
            "n_other": sum(1 for k in tds if team is not None and td_team.get(k) not in (None, team)),
            "n_tdtd": n * (n - 1) // 2}


def _teams(path=INPUTS["player_games"]):
    pg = pd.read_csv(path, usecols=["player_id", "game_id", "team"])
    return {(r.game_id, r.player_id): r.team for r in pg.itertuples()}


def replay(path, source, teams, seasons):
    d = pd.read_csv(path)
    d = d[(d["built"] == True) & d["result"].isin(["won", "lost"]) & d["season"].between(*seasons)]  # noqa: E712
    out = []
    for r in d.itertuples():
        keys = r.keys.split("|")
        tt = {k: teams.get((r.game_id, k.split(":", 1)[1])) for k in keys if k.startswith("TD:")}
        out.append(dict(game_id=r.game_id, season=int(r.season), kind=r.kind, source=source, prod=float(r.chance),
                        y=int(r.result == "won"), **pair_counts(keys, tt)))
    return out


def live(path=INPUTS["prediction_history"]):
    log = json.loads(Path(path).read_text())
    out = []
    for gid, p in (log.get("picks") or {}).items():
        if int(p.get("season") or 0) != LIVE[0]:
            continue
        for t in p.get("tickets") or []:
            if not t.get("built") or t.get("result") not in ("won", "lost") or t.get("kind") not in KINDS:
                continue
            legs = t.get("legs") or []
            keys = [l["key"] for l in legs]
            tt = {l["key"]: l.get("team") for l in legs if l["key"].startswith("TD:")}
            out.append(dict(game_id=gid, season=LIVE[0], kind=t["kind"], source=t.get("version"),
                            prod=float(t["chance"]), y=int(t["result"] == "won"), **pair_counts(keys, tt)))
    return out


def frames():
    teams = _teams()
    fit = pd.DataFrame(replay(INPUTS["v1_replay"], "v1", teams, FIT))
    test = pd.DataFrame(replay(INPUTS["v1_replay"], "v1", teams, TEST) + replay(INPUTS["v2_replay"], "v2", teams, TEST))
    return fit, test, pd.DataFrame(live())


# ---------------------------------------------------------------- arms

def _clip(p):
    return np.clip(np.asarray(p, float), *CLIP)


def logit(p):
    p = _clip(p)
    return np.log(p / (1 - p))


def design(df):
    return np.column_stack([np.ones(len(df)), logit(df["prod"])] + [df[c].to_numpy(float) for c in PAIRS])


def fit_links(fit):
    from scipy.optimize import minimize
    out = {}
    for k in KINDS:
        f = fit[fit["kind"] == k]
        X, y = design(f), f["y"].to_numpy(float)
        pen = np.r_[0.0, np.full(X.shape[1] - 1, L2)]

        def nll(w):
            z = X @ w
            return float(np.sum(np.logaddexp(0, z) - y * z) + np.sum(pen * w * w))

        def grad(w):
            return X.T @ (1 / (1 + np.exp(-(X @ w))) - y) + 2 * pen * w
        w0 = np.zeros(X.shape[1])
        w0[1] = 1.0
        out[k] = minimize(nll, w0, jac=grad, method="BFGS").x.tolist()
    return out


def links(coef, df):
    p = np.empty(len(df))
    for k in KINDS:
        m = (df["kind"] == k).to_numpy()
        if m.any():
            p[m] = 1 / (1 + np.exp(-(design(df[m]) @ np.asarray(coef[k]))))
    return _clip(p)


def fit_bins(fit):
    out = {}
    for k in KINDS:
        f = fit[fit["kind"] == k]
        rates = []
        for i, (lo, hi) in enumerate(zip(EDGES[:-1], EDGES[1:])):
            g = f[(f["prod"] >= lo) & ((f["prod"] < hi) | ((i == len(EDGES) - 2) & (f["prod"] <= hi)))]
            rates.append(float(g["y"].mean()) if len(g) else None)
        out[k] = {"rates": rates, "kind_rate": float(f["y"].mean())}
    return out


def bins(b, df):
    p = np.empty(len(df))
    for j, r in enumerate(df.itertuples()):
        i = min(int(np.searchsorted(EDGES, r.prod, side="right")) - 1, len(EDGES) - 2)
        rate = b[r.kind]["rates"][i]
        p[j] = b[r.kind]["kind_rate"] if rate is None else rate
    return _clip(p)


def loss(p, y):
    p = _clip(p)
    y = np.asarray(y, float)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def clustered(d, groups):
    d = np.asarray(d, float)
    m = d.mean()
    s = pd.Series(d - m).groupby(np.asarray(groups)).sum().to_numpy()
    return float(m), float(math.sqrt((s ** 2).sum()) / len(d))


def dry_run():
    """The power line: a proxy arm from the spec's lifts against PROD on
    TEST, the product as the outcome chance. Fits nothing; reads no y."""
    import power_check as pc
    teams = _teams()
    test = pd.DataFrame(replay(INPUTS["v1_replay"], "v1", teams, TEST)
                        + replay(INPUTS["v2_replay"], "v2", teams, TEST)).drop(columns="y")
    proxy = _clip(test["prod"] * 1.21 ** test["n_over"] * 0.80 ** test["n_under"])
    se = pc.predicted_se(_clip(test["prod"]).tolist(), proxy.tolist(), _clip(test["prod"]).tolist(),
                         test["game_id"].tolist())
    return {"tickets": int(len(test)), "games": int(test["game_id"].nunique()), "predicted_se": se,
            "smallest_detectable": (Z + POWER_Z) * se}


def score(df, arms):
    out = {"tickets": int(len(df)), "games": int(df["game_id"].nunique()) if len(df) else 0,
           "hit_rate": float(df["y"].mean()) if len(df) else None}
    L = {a: loss(p, df["y"]) for a, p in arms.items()}
    out["log_loss"] = {a: float(v.mean()) for a, v in L.items()}
    out["mean_chance"] = {a: float(np.mean(p)) for a, p in arms.items()}
    for rival in ("PROD", "BIN"):
        m, se = clustered(L["LINKS"] - L[rival], df["game_id"])
        out[f"links_minus_{rival.lower()}"] = {"diff": m, "se": se, "lo": m - Z * se, "hi": m + Z * se}
    out["by_kind"] = {k: {"tickets": int((df["kind"] == k).sum()),
                          **{a: float(v[(df["kind"] == k).to_numpy()].mean()) for a, v in L.items()}}
                      for k in KINDS if (df["kind"] == k).any()}
    return out


def judge():
    fit, test, lv = frames()
    coef, b = fit_links(fit), fit_bins(fit)
    res = {"fit_tickets": int(len(fit)), "coefficients": {k: dict(zip(["a", "b"] + list(PAIRS), v)) for k, v in coef.items()},
           "bins": b}
    arms = lambda df: {"PROD": _clip(df["prod"]), "BIN": bins(b, df), "LINKS": links(coef, df)}  # noqa: E731
    res["test"] = score(test, arms(test))
    res["test_by_replay"] = {s: score(test[test["source"] == s].reset_index(drop=True),
                                      arms(test[test["source"] == s].reset_index(drop=True))) for s in ("v1", "v2")}
    res["live"] = score(lv, arms(lv)) if len(lv) else {"tickets": 0}
    a = all(res["test"][f"links_minus_{r}"]["hi"] < 0 for r in ("prod", "bin"))
    ll = res["live"].get("log_loss") or {}
    bcond = bool(ll) and ll["LINKS"] <= ll["PROD"] and ll["LINKS"] <= ll["BIN"]
    res["verdict"] = {"ships": a and bcond, "test_clears_both": a, "live_not_worse": bcond}
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--register", action="store_true")
    a = ap.parse_args(argv)
    if a.dry_run:
        print(json.dumps(dry_run(), indent=1))
        return
    if a.register:
        print(json.dumps(check_plan(register=True), indent=1))
        return
    stored = check_plan()
    if OUT.exists():
        raise SystemExit(f"{OUT.name} exists: this test runs once")
    res = judge()
    result = {"generated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "z": Z, **res,
              "plan_sha256": stored["sha256"], "plan_registered_at": stored["registered_at"],
              "inputs": stored["inputs"], "plan": plan_text()}
    OUT.write_text(json.dumps(result, indent=1, default=float) + "\n")
    print(json.dumps(res["verdict"]))
    for s in ("test", "live"):
        r = res[s]
        print(s, r.get("tickets"), r.get("log_loss"), {k: (round(r[k]["diff"], 5), round(r[k]["se"], 5))
                                                       for k in ("links_minus_prod", "links_minus_bin") if k in r})


if __name__ == "__main__":
    main()
