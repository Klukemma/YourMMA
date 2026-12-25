"""G1-03: one file listing every past pre-registered test's arms.

    python scripts/test_registry.py      writes scripts/registered/registry.json

Each row: sport, test, arm, kind, the effect with its interval and alpha (or
z), its standard error, the smallest effect it could see 80% of the time
(MDE), and whether its interval cleared no change. Read from the committed
result files beside each plan (*_plan.sha256): the UFC tests' event-bootstrap
"delta" blocks, the NFL tests' game-clustered differences, the wind test's
win rate against break-even, the ticket test's hit-rate difference and the
upsets record's flat returns at the close.

Per kind (three or more effects, over the arms that decided a test - not
the slices reported beside one): the yardstick - the 75th percentile of the
absolute effects of that kind - and how many arms that did not clear could
not have seen an effect that size (MDE above the yardstick): fails that
are not evidence of no effect. "Cleared" is the interval's own reading
(below zero for a loss, above for a rate), not each test's full rule; each
test's verdict is kept beside it.
"""
import json
import sys
from pathlib import Path
from statistics import NormalDist, quantiles

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import power_check as pc  # noqa: E402

OUT = ROOT / "scripts" / "registered" / "registry.json"
UFC = ROOT / "engine" / "experiments"
NFL = ROOT / "nfl" / "engine" / "experiments"
SOCCER = ROOT / "soccer" / "engine" / "experiments"
YARDSTICK_Q = 0.75
SECONDARY = ("secondary", "post_hoc", "reference_pit_weight", "blocks.", "by_year")
MIN_KIND = 3
# (result file stem, arms) of the props tests on experiments/props_design.py.
PROPS_TESTS = [("own_injury_test", ["T_own", "R_own", "C_own", "T_q"]),
               ("returning_test", ["T", "R", "C"]),
               ("last_game_test", ["T", "R", "C"]),
               ("air_yards_test", ["C", "P"]),
               ("draft_prior_test", ["D"]),
               ("opp_defense_test", ["T", "R", "C"]),
               ("qb_change_test", ["T", "R", "C"]),
               ("script_volume_test", ["R", "C", "P"])]


def _z(alpha):
    return NormalDist().inv_cdf(1 - alpha / 2)


def _ufc_rows(test, data):
    """Every arm in a UFC result: a dict with "delta" and "alpha" whose
    log-loss delta carries the event-bootstrap interval."""
    out = []

    def walk(o, path):
        if isinstance(o, dict):
            d = (o.get("delta") or {}).get("log_loss") if isinstance(o.get("delta"), dict) else None
            if d and "event_low" in d and o.get("alpha"):
                blend = any("blend" in p or p in ("S", "P", "SP", "stack", "stack+thin", "stack+FL") for p in path)
                se = pc.observed_se(d, o["alpha"])
                out.append({"sport": "UFC", "test": test, "arm": ".".join(path),
                            "kind": "UFC win log loss, " + ("blend" if blend or test in ("blend_recalibration", "stacked_blend", "market_offset_test") else "model alone"),
                            "n": o.get("n"), "effect": d["mean"], "lo": d["event_low"], "hi": d["event_high"],
                            "alpha": o["alpha"], "se": se, "mde": pc.mde(se, o["alpha"]), "better": "lower"})
                return
            for k, v in o.items():
                if k not in ("baseline", "arm", "shipped", "inputs", "plan"):
                    walk(v, path + [k])

    walk(data, [])
    return out


def _ufc_listed(test, data):
    """A UFC result that lists its own deciding arms under "registry" (the
    D1 tests: {arm, kind, n, effect, lo, hi, alpha, se, better}), or the
    KO/submission split test (D1-12), whose result has one difference."""
    if isinstance(data.get("registry"), list):
        return [dict(sport="UFC", test=test, mde=(pc.mde(a["se"], a["alpha"]) if a.get("se") else None), **a)
                for a in data["registry"]]
    if test == "finish_split_test":
        se = max(data["se_fight"], data["se_event"])
        return [{"sport": "UFC", "test": test, "arm": "estimator minus model, 2021-2024",
                 "kind": "UFC KO vs submission log loss", "n": data["fights"], "effect": data["mean_d"],
                 "lo": data["lo"], "hi": data["hi"], "alpha": 0.05, "se": se, "mde": pc.mde(se, 0.05),
                 "better": "lower"}]
    if test == "stat_robbed_test" and "market" in data:
        # D1-15: the signed residual of robbed / lucky fighters' next fights,
        # two arms at alpha 0.05 / 2; positive means the next price was wrong.
        out = []
        for arm in ("market", "blend"):
            a = data[arm]
            se = pc.observed_se({"event_low": a["event"][0], "event_high": a["event"][1]}, 0.025)
            out.append({"sport": "UFC", "test": test, "arm": arm, "kind": "UFC next-fight signed residual",
                        "n": a["n"], "effect": a["mean"], "lo": a["low"], "hi": a["high"], "alpha": 0.025,
                        "se": se, "mde": pc.mde(se, 0.025), "better": "higher"})
        return out
    return []


def _nfl_clustered(test, data, parts, kind_of):
    z = data["z"]
    alpha = 2 * (1 - NormalDist().cdf(z))
    rows = []
    for k in parts:
        p = (data[k] if k in data else data["results"][k])["pooled"]
        se = p["se_game"]
        rows.append({"sport": "NFL", "test": test, "arm": k, "kind": kind_of(k), "n": p["rows"],
                     "effect": p["diff"], "lo": p["diff"] - z * se, "hi": p["diff"] + z * se, "alpha": alpha,
                     "se": se, "mde": pc.mde(se, alpha), "better": "lower"})
    return rows


def _upset_rows():
    """The upsets filter's past record (engine/experiments/upset_record_test.py,
    prereg_v1's layout): each sport's flat return at the close with its
    cluster-bootstrap 95% interval; soccer at the pre-match best price is its
    secondary. Descriptive - no gate - so its verdict is not a rule on the
    return."""
    f = UFC / "upset_record_test.json"
    if not f.exists():
        return []
    data = json.loads(f.read_text())
    body = data["body"]
    arms = [(s, r, f"{s} underdogs at the close") for s, r in body["by_sport"].items()]
    arms += [("soccer", r, f"{k}, secondary") for k, r in (body.get("secondary") or {}).items()]
    out = []
    for sport, r, arm in arms:
        if r.get("roi_lo") is None:
            continue
        se = (r["roi_hi"] - r["roi_lo"]) / (2 * _z(0.05))
        out.append({"sport": sport, "test": "upset_record_test", "arm": arm,
                    "kind": "underdog flat return at the close", "n": r["picks"], "effect": r["roi"],
                    "lo": r["roi_lo"], "hi": r["roi_hi"], "alpha": 0.05, "se": se, "mde": pc.mde(se, 0.05),
                    "better": "higher", "verdict": data.get("verdict"),
                    "note": "descriptive, no gate: the record ships whatever it says (percentile bootstrap)"})
    return out


def rows():
    out = []
    for plan in sorted(UFC.glob("*_plan.sha256")):
        name = plan.name[: -len("_plan.sha256")]
        f = UFC / f"{name}.json"
        if f.exists():
            data = json.loads(f.read_text())
            got = _ufc_rows(name, data) or _ufc_listed(name, data)
            for r in got:
                r["verdict"] = data.get("verdict")
            out += got
    red = json.loads((NFL / "redzone_td_test.json").read_text())
    got = _nfl_clustered("redzone_td_test", red, ["player_rz", "coach"], lambda k: "NFL touchdown log loss")
    for r in got:
        r["verdict"] = red.get("verdict")
    out += got
    vac = json.loads((NFL / "vacated_usage_test.json").read_text())
    names = {"T": "NFL touchdown log loss", "R": "NFL vacated usage R loss", "C": "NFL vacated usage C loss"}
    got = _nfl_clustered("vacated_usage_test", vac, ["T", "R", "C"], names.get)
    for r in got:
        r["verdict"] = vac.get("verdict")
    out += got
    wind = json.loads((NFL / "wind_totals_test.json").read_text())
    c, be = wind["confirm"], wind["verdict"]["break_even"]
    p, n = c["rate"], c["bets"]
    se = (p * (1 - p) / n) ** 0.5 if n else None
    z = _z(0.05)
    out.append({"sport": "NFL", "test": "wind_totals_test", "arm": f"w={wind['chosen_w']} confirm", "kind": "NFL totals win rate over break-even",
                "n": n, "effect": p - be, "lo": c["wilson_lower"] - be, "hi": None, "alpha": 0.05, "se": se,
                "mde": None if se is None else pc.mde(se, 0.05), "better": "higher", "verdict": wind["verdict"],
                "note": "one-sided: the Wilson lower bound against break-even"})
    # The props tests on the shared vacated design (props_design.py): each
    # arm's game-clustered difference, kind by its model.
    kind = {"T": "NFL touchdown log loss", "R": "NFL rushing yards MAE", "C": "NFL receiving yards MAE",
            "P": "NFL passing yards MAE", "D": "NFL touchdown log loss"}
    for name, arms in PROPS_TESTS:
        f = NFL / f"{name}.json"
        if not f.exists():
            continue
        data = json.loads(f.read_text())
        scored = [a for a in arms if (data.get(a) or {}).get("scored")]
        got = _nfl_clustered(name, data, scored, lambda k: kind[k[0]])
        for r in got:
            r["verdict"] = data.get("verdict")
        out += got
    mm = NFL / "median_map_test.json"
    if mm.exists():
        m = json.loads(mm.read_text())
        for stat in ("rec", "rush", "pass"):
            x = m.get(stat) or {}
            if not x.get("scored"):
                continue
            p = x["pooled"]
            out.append({"sport": "NFL", "test": "median_map_test", "arm": stat, "kind": "NFL yards median map MAE",
                        "n": p["rows"], "effect": p["diff"], "lo": p["diff"] - z * p["se_game"],
                        "hi": p["diff"] + z * p["se_game"], "alpha": 0.05, "se": p["se_game"],
                        "mde": pc.mde(p["se_game"], 0.05), "better": "lower", "verdict": m.get("verdict"),
                        "note": "a non-inferiority guard (+0.05 yards); the rule is the shown over-share"})
    wp = NFL / "wind_pass_yards_test.json"
    if wp.exists():
        w = json.loads(wp.read_text())
        j = w["judged"]
        out.append({"sport": "NFL", "test": "wind_pass_yards_test", "arm": "wind, 2016-2025", "kind": "NFL passing yards MAE",
                    "n": j["rows"], "effect": j["diff"], "lo": j["lo"], "hi": j["hi"], "alpha": 0.05, "se": j["se_game"],
                    "mde": pc.mde(j["se_game"], 0.05), "better": "lower", "verdict": w["verdict"],
                    "note": "recorded game wind: an upper bound on a forecast; week-clustered"})
    # The game-day weather tests (2026-12-25): the total and the yards on
    # the forecast issued the day before (Bonferroni over three arms), and
    # the touchdown chances; week-clustered.
    wt = NFL / "weather_test.json"
    if wt.exists():
        w = json.loads(wt.read_text())
        alpha = 2 * (1 - NormalDist().cdf(w["z"]))
        names = {"total": "NFL game total MAE", "rec": "NFL receiving yards MAE", "rush": "NFL rushing yards MAE"}
        for arm, a in w["arms"].items():
            j = a["judged"]
            out.append({"sport": "NFL", "test": "weather_test", "arm": f"{arm}, 2024-2026 forecast", "kind": names[arm],
                        "n": j["rows"], "effect": j["diff"], "lo": j["lo"], "hi": j["hi"], "alpha": alpha,
                        "se": j["se_game"], "mde": pc.mde(j["se_game"], alpha), "better": "lower",
                        "verdict": a["verdict"], "note": "the day-ahead forecast; week-clustered; family of three"})
    wtd = NFL / "weather_td_test2.json"
    if wtd.exists():
        w = json.loads(wtd.read_text())
        j = w["judged"]
        out.append({"sport": "NFL", "test": "weather_td_test2", "arm": "weather, 2024-2026 forecast", "kind": "NFL touchdown log loss",
                    "n": j["rows"], "effect": j["diff"], "lo": j["lo"], "hi": j["hi"], "alpha": 0.05, "se": j["se_game"],
                    "mde": pc.mde(j["se_game"], 0.05), "better": "lower", "verdict": w["verdict"],
                    "note": "the day-ahead forecast; week-clustered"})
    pair = json.loads((NFL / "sgp2_pair_test.json").read_text())
    d = pair["pooled_small_hit_diff"]
    se = (d["hi"] - d["lo"]) / (2 * z)
    out.append({"sport": "NFL", "test": "sgp2_pair_test", "arm": "challenger minus incumbent, SMALL", "kind": "NFL ticket hit rate",
                "n": None, "effect": d["point"], "lo": d["lo"], "hi": d["hi"], "alpha": 0.05, "se": se,
                "mde": pc.mde(se, 0.05), "better": "higher", "verdict": pair["verdict"],
                "note": "report-only bootstrap interval (the pair was chosen by the test's own rule)"})
    # The first-touchdown test: its two arms against the constant home
    # share, as its result lists them (a game bootstrap, alpha 0.025 each).
    ftd = NFL / "first_td_test.json"
    if ftd.exists():
        f = json.loads(ftd.read_text())
        for a in f["registry"]:
            out.append(dict(sport="NFL", test="first_td_test", mde=pc.mde(a["se"], a["alpha"]), verdict=f["verdict"],
                            note="game bootstrap percentiles; family of two", **a))
    # The soccer tests that list their own deciding arms under "registry"
    # ({arm, kind, n, effect, lo, hi, alpha, se, better}): the first goal and
    # the likeliest scorers (soccer_goals).
    for plan in sorted(SOCCER.glob("*_plan.sha256")):
        name = plan.name[: -len("_plan.sha256")]
        f = SOCCER / f"{name}.json"
        if not f.exists():
            continue
        data = json.loads(f.read_text())
        for a in data.get("registry") or []:
            out.append(dict(sport="Soccer", test=name, mde=(pc.mde(a["se"], a["alpha"]) if a.get("se") else None),
                            verdict=data.get("verdict"), **a))
    out += _upset_rows()
    for r in out:
        # A slice reported beside a test's decision (a year, debutants,
        # five-rounders, a post-hoc or reference look) did not decide it.
        r["role"] = "secondary" if any(w in r["arm"] for w in SECONDARY) else "primary"
        r["cleared"] = (r["hi"] is not None and r["hi"] < 0) if r["better"] == "lower" else (r["lo"] is not None and r["lo"] > 0)
    return out


def kinds(table):
    """Per kind, over the arms that decided a test (role primary)."""
    out = {}
    for k in sorted({r["kind"] for r in table}):
        rs = [r for r in table if r["kind"] == k and r["role"] == "primary"]
        eff = [abs(r["effect"]) for r in rs]
        if len(eff) < MIN_KIND:
            out[k] = {"arms": len(rs), "yardstick": None, "reason": f"fewer than {MIN_KIND} past effects of this kind"}
            continue
        yard = quantiles(eff, n=100, method="inclusive")[int(YARDSTICK_Q * 100) - 1]
        fails = [r for r in rs if not r["cleared"]]
        blind = [r for r in fails if r["mde"] is not None and r["mde"] > yard]
        out[k] = {"arms": len(rs), "yardstick": yard, "not_cleared": len(fails), "could_not_see_the_yardstick": len(blind),
                  "those": [f"{r['test']} {r['arm']}" for r in blind]}
    return out


def main():
    table = rows()
    out = {"note": __doc__.split("\n\n")[1].replace("\n", " "), "yardstick_quantile": YARDSTICK_Q,
           "arms": table, "kinds": kinds(table)}
    OUT.write_text(json.dumps(out, indent=1, default=str) + "\n")
    for k, v in out["kinds"].items():
        print(k, json.dumps(v)[:300])
    print(f"wrote {OUT} ({len(table)} arms)")


if __name__ == "__main__":
    main()
