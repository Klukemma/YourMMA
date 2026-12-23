"""The upsets filter's past record: how did the high-paying underdogs it
would have shown do, over past seasons the apps did not log?

PRE-REGISTERED PLAN - written 2026-12-23, before this file computed any
outcome of any pick it judges.

  The filter. The owner asked for "a filter of high paying underdogs with a
  decent chance to pull an upset". The three apps' quick bar (shared/
  desk.js, "Upsets") shows a side when
    (a) the market prices it at decimal 2.5 or more (+150 or more), at the
        best price on file, and
    (b) the chance our app shows for it is 0.3 or more;
    in soccer the home or the away side only, never the draw.
  The chance shown: NFL the blend (week.json home_prob, 1 - it for the away
  side); soccer the shipped pick's p_h / p_a; MMA win_prob for the pick,
  1 - win_prob for the other corner. This test replays the filter over past
  seasons, from the chances each app shows, so each app can show beside it
  how such underdogs actually did.

  The price: THE CLOSING PRICE, in every sport. The live filter sees
  pre-match prices, earlier and usually softer than the close; the record
  is the filter's at the market's last word, and each app's line says it is
  the closing price.

  The units, per sport (each side that passes (a) and (b) is one pick):
    NFL     every played game of the seasons 2016-2025 (nfl_backtest.CONFIRM;
            regular season and playoffs) with both closing moneylines in
            nflverse's schedule (nfl/data/games.csv.gz: one closing price per
            side, not a best of books), less the games that ended tied (a
            moneyline bet on one is refunded). Chance: nfl_model.walk_forward's
            blend_prob (models fitted on earlier seasons) for the home side,
            1 - it for the away side. The NFL app logged its first pick on
            2026-10-18, in the 2026 season.
    UFC     the shipped blend, market_blend.blend(p_model, market_blend.devig
            (closing pair)), on the fights of experiments/
            model_compare_baseline_symmetric.csv (the shipped recipe's
            walk-forward) dated before 2025-12-14, the first event the MMA app
            logged: in effect 2011-2024 (no 2025 closing line is on file; the
            cache's 2026 fights are left out because the app logged them).
            Closing pairs from engine/data/odds.csv (one closing price per
            fighter), matched as blend_recalibration.raw_pairs matches them.
            Chance: the blend for the red corner, 1 - it for blue.
    soccer  soccer_model.shipped_pick's p_h and p_a (each league on its own
            measured rule) on the 37 leagues the app carries: E0 SP1 I1 D1 F1
            E1 SP2 I2 D2 F2 E2 E3 EC SC0 SC1 SC2 SC3 N1 B1 P1 T1 G1 ARG AUT BRA
            CHN DNK FIN IRL JPN MEX NOR POL ROU SWE SWZ USA, each league's
            confirmation seasons (soccer_backtest.periods_for) from 2019 on -
            2019-2025 in every league - on matches with a result and all three
            closing averages. Price: football-data.co.uk's CLOSING MARKET
            AVERAGE (AvgC*, soccer_data's avgc_*: on file in the main divisions
            from 2019-20, in the extra leagues every season). The app's filter
            reads the best pre-match price; football-data's best closing price
            (MaxC*) is not kept on file, so the average is used, and it pays
            less than the best price would have. A match can give two picks
            (home and away). The soccer app logged its first pick on
            2026-12-03.
  The model frames are built from the pinned inputs below only, as G1-20's
  replay (experiments/expected_range_replay.py) builds them; soccer's from
  the season files of 2025 and before.

  The measures, per sport, 1 unit staked on each pick at the price used:
    picks; won;
    the mean shown chance against the share that won - the shown chance's
      calibration in this zone - and their gap (share won minus mean shown
      chance) with its interval;
    the market's no-vig chance (the cut removed proportionally from the
      price set's own pair or triple: NFL the two closing moneylines, UFC
      market_blend.devig of the closing pair, soccer the three closing
      averages), its mean against the share that won, and that gap with its
      interval;
    the flat return: (the sum of the decimal price over the picks that won,
      less the picks) / picks, with its bootstrap 95% interval.
  The intervals: 10,000 draws of a cluster bootstrap, percentile, numpy
  default_rng seeded 20261223 (NFL), 20261224 (UFC), 20261225 (soccer);
  clusters are NFL weeks (season and week), UFC events (event and date) and
  soccer calendar days (every league's matches on one date together, so a
  match's two picks share theirs).

  What ships - descriptive, no gate. Each app's data carries its sport's
  line (shared/upset_record.py: picks, won, mean shown chance, market chance,
  the return with its interval, the scope and one sentence built from those
  numbers) whatever the numbers say. The return is always shown with its
  interval, and the line always keeps "The market is hard to beat." The
  sentence words the return by its interval alone: wholly below zero "a
  loss beyond chance", spanning zero "no profit or loss shown beyond
  chance", wholly above zero "a profit beyond chance over those seasons,
  which is not a promise for the next".
  The verdict field (shared/prereg_v1.py requires one) reads PASS when each
  sport has at least 30 picks, so each line carries a return; FAIL when a
  sport has fewer - that sport's line then ships its count with the reason
  "too few past picks to measure a return" instead. It never says whether
  the underdogs paid.

  Secondary, reported in the result and never the line: each sport's picks,
  won and return by season; the return the shown chances implied (the mean
  of chance x price - 1) and the one the market's no-vig chances implied
  (the cut's cost); and, closest to what the live filter sees, soccer's 22
  main divisions over their confirmation seasons 2016-2025 at the PRE-MATCH
  BEST price (football-data's Max*, soccer_data's max_*: the "best" price
  the soccer app shows), the condition (a) read at that price and the market
  chance from the pre-match averages, with the same measures and interval
  (seed 20261226, calendar days).

  What was seen before. No return of this zone - these thresholds, these
  sides - was computed before registration. The apps publish other flat
  returns (the NFL backtest's edge bets at the closing moneyline, soccer's
  edge bets at the best pre-match price, the UFC strategies' returns) and
  G1-20's replay of the count right per season; none selects by price and
  chance like this. Known: the shipped UFC blend is underconfident
  (blend_recalibration, slope 1.33), which predicts UFC underdogs shown at
  30% or more winning less often than shown; and the favourite-longshot
  bias, documented in many betting markets, predicts a return below the
  cut's cost at long prices.

  Smallest detectable effect (from --dry-run, which reads the prices and the
  shown chances and no outcome; its counts include the few tied NFL games
  the run leaves out). For each sport, the interval's half-width and the
  smallest true return the 95% interval tells from zero 80% of the time are
  1.96 and 2.80 standard errors of the return, the standard error from the
  market's no-vig chances (sqrt(sum m(1-m)d^2) / picks; clusters ignored),
  in points of return:
    NFL     774 picks (201 weeks), mean price 2.80: standard error 4.8,
            half-width 9.4, smallest detectable 13.4
    UFC     2,105 picks (538 events), mean price 2.95: 3.0, 5.9, 8.5
    soccer  30,893 picks (2,155 days), mean price 2.83: 0.76, 1.5, 2.1
    soccer at the pre-match best (secondary): 36,112 picks (2,298 days),
            mean price 2.85: 0.71, 1.4, 2.0
  and for the calibration gap (share won minus mean shown chance), 2.80 x
  sqrt(sum c(1-c)) / picks: NFL 4.8, UFC 2.9, soccer 0.75 points (0.70 at
  the pre-match best). The returns the market's no-vig chances imply - the
  cut's cost at these prices - are NFL -3.0%, UFC -3.1%, soccer -6.1% at the
  closing average (-1.3% at the pre-match best); the shown chances imply
  -1.7%, +6.0%, -3.8% (-1.5%). So the NFL's interval is wide - about 9
  points either side - and a return inside it is not evidence of none; the
  UFC's is about 6 points either side; soccer's pins the return to about
  1.5. The kind "underdog flat return at the close" has no past effects
  (scripts/registered/registry.json): no yardstick to compare with.

  Inputs, pinned by shared/prereg_v1.py and each read from git at the
  registration commit once its working copy moves (workflows rewrite them):
  nfl/data/games.csv.gz, team_games.csv.gz and qb_games.csv.gz;
  engine/data/odds.csv; the UFC cache; every soccer/data/matches season
  file of 2025 or before (38 leagues: RUS too, which the model trains on).
  The run writes those registered bytes to a scratch folder and reads only
  them. One run; the result is never overwritten.

POST-REGISTRATION NOTES - added after registration. Nothing above this line
changes: its sha256 is in upset_record_test_plan.sha256.

  2026-12-23, run once (upset_record_test.json): PASS - every sport has 30
  picks or more, so each line carries a return; not a statement that the
  underdogs paid. At the closing price:
    NFL     772 picks (2016-2025; the dry run's 774 held two tied games),
            287 won (37.2%) against a mean shown chance of 35.3% and the
            market's 34.8%. Flat return +3.4% (95% interval -5.7% to
            +12.5%): no profit or loss shown beyond chance.
    UFC     2,105 picks (2011-2024), 720 won (34.2%) against 36.2% shown and
            33.3% from the market. Return -0.3% (-6.2% to +5.7%): no profit
            or loss shown beyond chance. Share won minus shown chance -2.0
            points (-4.0 to +0.0): the shown chance ran about 2 points high
            in this zone, as the blend's known underconfidence predicted,
            the interval's top edge at zero.
    soccer  30,893 picks (37 leagues, 2019-2025), 10,159 won (32.9%) against
            34.2% shown and 33.4% from the market. Return at the closing
            average -7.8% (-9.1% to -6.5%): a loss beyond chance, deeper
            than the cut's -6.1%. The shown chance ran 1.3 points high (-1.8
            to -0.9) and the market's 0.6 (-1.0 to -0.1): long prices won
            less often than priced, the favourite-longshot pattern.
  Secondary: soccer's 22 main divisions at the pre-match best price, the
  closest to what the live filter sees: 36,112 picks, 12,390 won (34.3%)
  against 34.8% shown and 34.9% from the market; return -2.9% (-4.0% to
  -1.8%), also a loss beyond chance. By season the NFL's return ran from
  -41.6% (2024) to +23.9% (2025) and the UFC's from -29.6% (2023) to +29.5%
  (2015): one season says little. As the plan says, each app's line ships
  these numbers whatever they say (shared/upset_record.py builds it): the
  NFL's and the UFC's read no profit or loss beyond chance, soccer's a loss
  beyond chance, and every line keeps "The market is hard to beat."

    python engine/experiments/upset_record_test.py [--dry-run | --register]
"""
import contextlib
import math
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

ENGINE = Path(__file__).resolve().parents[1]
ROOT = ENGINE.parent
for p in (ENGINE, ROOT / "shared", ROOT / "nfl" / "engine"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import prereg_v1 as pr  # noqa: E402
from experiments import expected_range_replay as g120  # noqa: E402  (G1-20's loaders and soccer path guard)

MIN_DECIMAL = 2.5
MIN_CHANCE = 0.3
EPS = 1e-9
MIN_PICKS = 30
DRAWS = 10_000
CHUNK = 250
LEVEL = 0.95
Z = 1.959964
POWER_Z = 0.841621
SEEDS = {"NFL": 20261223, "UFC": 20261224, "soccer": 20261225, "soccer_pre_best": 20261226}
NFL_SEASONS = (2016, 2025)
UFC_BEFORE = "2025-12-14"
SOCCER_FROM = 2019
SOCCER_LAST = 2025
SOCCER_LEAGUES = list(g120.SOCCER_LEAGUES)
MAIN_DIVISIONS = "E0 SP1 I1 D1 F1 E1 SP2 I2 D2 F2 E2 E3 EC SC0 SC1 SC2 SC3 N1 B1 P1 T1 G1".split()
UFC_CACHE = g120.UFC_CACHE
MATCHES = ROOT / "soccer" / "data" / "matches"
SCOPE = {
    "NFL": "NFL seasons 2016-2025, at nflverse's closing moneyline (one price per side); "
           "the filter sees pre-match prices",
    "UFC": "UFC fights 2011-2024, at the closing moneyline on file (one price per fighter); "
           "the filter sees pre-match prices",
    "soccer": "37 leagues, seasons 2019-2025, at the closing market average (the best closing price is "
              "not on file); the filter sees the best pre-match price",
    "soccer_pre_best": "22 European divisions, seasons 2016-2025, at the best pre-match price",
}
SEASONS = {"NFL": "2016-2025", "UFC": "2011-2024", "soccer": "2019-2025", "soccer_pre_best": "2016-2025"}


def _soccer_files():
    out = []
    for p in sorted(MATCHES.glob("*/*.csv.gz")):
        stem = p.name.split(".")[0]
        if stem.isdigit() and int(stem) <= SOCCER_LAST:
            out.append(str(p.relative_to(ROOT)))
    return out


NFL_INPUTS = {"nfl_games": "nfl/data/games.csv.gz", "nfl_team_games": "nfl/data/team_games.csv.gz",
              "nfl_qb_games": "nfl/data/qb_games.csv.gz"}
UFC_INPUTS = {"ufc_odds": "engine/data/odds.csv", "ufc_cache": UFC_CACHE}
INPUTS = {k: pr.from_git(v) for k, v in {**NFL_INPUTS, **UFC_INPUTS}.items()}
INPUTS.update({f"soccer:{f.split('matches/')[1]}": pr.from_git(f) for f in _soccer_files()})
TEST = pr.Test(__file__, __doc__, inputs=INPUTS)


# ------------------------------------------------------------------ inputs

@contextlib.contextmanager
def materialized(read):
    """A scratch folder holding every input at its repo path; read(name) ->
    its bytes (the registered ones when judging, the working copy in the dry
    run). Removed afterwards."""
    tmp = Path(tempfile.mkdtemp(prefix="upset_record_"))
    try:
        for name, spec in INPUTS.items():
            dest = tmp / spec["path"]
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(read(name))
        yield tmp
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def decimal_from_american(a):
    """Decimal price of American odds; NaN where there is none (missing, or
    strictly between -100 and +100)."""
    a = np.asarray(a, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        d = np.where(a >= 100, 1 + a / 100.0, np.where(a <= -100, 1 + 100.0 / -a, np.nan))
    return d


# ------------------------------------------------------------------ the sides

def sides(frame, chance_cols, price_cols, market_cols, won_cols=None):
    """One row per side that passes the filter: (a) price >= MIN_DECIMAL,
    (b) chance >= MIN_CHANCE. frame: one row per game with, per side, its
    chance, decimal price, market no-vig chance and (judging only) whether
    it won; the columns named in the same order for each side. Keeps the
    frame's "cluster" and "season" columns."""
    parts = []
    for k, (c, d, m) in enumerate(zip(chance_cols, price_cols, market_cols)):
        ch, pr_, mk = (frame[x].to_numpy(float) for x in (c, d, m))
        ok = np.isfinite(ch) & np.isfinite(pr_) & np.isfinite(mk)
        ok &= (pr_ >= MIN_DECIMAL - EPS) & (ch >= MIN_CHANCE - EPS)
        part = pd.DataFrame({"cluster": frame["cluster"].to_numpy()[ok], "season": frame["season"].to_numpy()[ok],
                             "side": c, "chance": ch[ok], "decimal": pr_[ok], "market": mk[ok]})
        if won_cols is not None:
            part["won"] = frame[won_cols[k]].to_numpy(bool)[ok]
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def nfl_frame(root, judge):
    """Per game: the home and away sides' shown chance, closing decimal price
    and no-vig chance; won only when judging (ties left out then)."""
    import nfl_backtest as bt
    import nfl_data as nd
    import nfl_features as nf
    import nfl_model as nm
    games = nd.load_games(root / NFL_INPUTS["nfl_games"])
    frame, _ = nf.build_with_state(games, nd.load_team_games(root / NFL_INPUTS["nfl_team_games"]),
                                   nd.load_qb_games(root / NFL_INPUTS["nfl_qb_games"]), nm.ELO)
    frame["market_prob"] = bt.market_prob(frame)
    f = frame.join(nm.walk_forward(frame, end=NFL_SEASONS[1])[["blend_prob"]])
    f = f[f["season"].between(*NFL_SEASONS) & f["played"] & f["blend_prob"].notna()].copy()
    if judge:
        f = f[f["home_score"] != f["away_score"]].copy()
    b = f["blend_prob"].to_numpy(float)
    dh, da = decimal_from_american(f["home_ml"]), decimal_from_american(f["away_ml"])
    ih, ia = 1 / dh, 1 / da
    out = pd.DataFrame({"cluster": f["season"].astype(int).astype(str) + "-" + f["week"].astype(int).astype(str),
                        "season": f["season"].astype(int).to_numpy(), "c_h": b, "c_a": 1 - b, "d_h": dh, "d_a": da,
                        "m_h": ih / (ih + ia), "m_a": ia / (ih + ia)}, index=f.index)
    if judge:
        out["w_h"] = (f["home_score"] > f["away_score"]).to_numpy()
        out["w_a"] = ~out["w_h"].to_numpy()
    return out


def ufc_frame(root, judge):
    import market_blend
    from experiments import blend_recalibration as br
    from experiments import model_compare as mc
    f = pd.read_csv(root / UFC_CACHE, parse_dates=["date"])
    f = f[f["date"] < pd.Timestamp(UFC_BEFORE)].reset_index(drop=True)
    red, blue = br.raw_pairs(f, mc.load_prices(root / UFC_INPUTS["ufc_odds"], columns=("odds_a", "odds_b")))
    mk = br._devig_rows(red, blue, market_blend.devig)
    p = br._blend_rows(f["p_model"].to_numpy(), mk)
    ok = np.isfinite(p)
    f, p, mk, red, blue = f[ok], p[ok], mk[ok], red[ok], blue[ok]
    out = pd.DataFrame({"cluster": f["event"].astype(str) + " " + f["date"].dt.strftime("%Y-%m-%d"),
                        "season": f["date"].dt.year.to_numpy(), "c_r": p, "c_b": 1 - p,
                        "d_r": decimal_from_american(red), "d_b": decimal_from_american(blue),
                        "m_r": mk, "m_b": 1 - mk}, index=f.index)
    if judge:
        out["w_r"] = (f["y"].to_numpy() == 1)
        out["w_b"] = ~out["w_r"].to_numpy()
    return out


def _soccer_model(root):
    """(matches, the shipped pick's chances), each league's confirmation
    period beside each match - built from the pinned season files only."""
    with g120._soccer_engine():
        import soccer_backtest as sbt
        import soccer_data as sd
        import soccer_leagues as slg
        import soccer_model as smod
        m = sd.load_matches(root / "soccer" / "data" / "matches", leagues="all")
        preds = smod.predict(m, leagues=slg.MODEL_LEAGUES)
        bl, _ = smod.shipped_pick(m, preds, SOCCER_LEAGUES)
        conf = np.array([sbt.periods_for(lg)[1] for lg in m["league"]])
    return m, bl, conf


def soccer_frames(root, judge):
    """(the closing-average frame, the pre-match-best frame of the main
    divisions): per match, home and away chance, price and no-vig chance."""
    m, bl, conf = _soccer_model(root)
    q = bl[["p_h", "p_d", "p_a"]].to_numpy(float)
    season = m["season"].to_numpy(float)
    base = (np.isfinite(q).all(axis=1) & m["result"].isin(("H", "D", "A")).to_numpy()
            & m["league"].isin(SOCCER_LEAGUES).to_numpy() & (season >= conf[:, 0]) & (season <= conf[:, 1]))

    def frame(keep, price, novig):
        d = m.loc[keep, [f"{price}_h", f"{price}_d", f"{price}_a"]].to_numpy(float)
        v = 1 / m.loc[keep, [f"{novig}_h", f"{novig}_d", f"{novig}_a"]].to_numpy(float)
        v = v / v.sum(axis=1, keepdims=True)
        out = pd.DataFrame({"cluster": m.loc[keep, "date"].astype(str).to_numpy(),
                            "season": m.loc[keep, "season"].astype(int).to_numpy(),
                            "league": m.loc[keep, "league"].to_numpy(),
                            "c_h": q[keep, 0], "c_a": q[keep, 2], "d_h": d[:, 0], "d_a": d[:, 2],
                            "m_h": v[:, 0], "m_a": v[:, 2]})
        if judge:
            res = m.loc[keep, "result"].to_numpy()
            out["w_h"], out["w_a"] = res == "H", res == "A"
        return out

    def priced(cols):
        x = m[cols].to_numpy(float)
        return (np.isfinite(x) & (x > 1)).all(axis=1)

    close = base & (season >= SOCCER_FROM) & priced(["avgc_h", "avgc_d", "avgc_a"])
    pre = (base & m["league"].isin(MAIN_DIVISIONS).to_numpy() & priced(["max_h", "max_d", "max_a"])
           & priced(["avg_h", "avg_d", "avg_a"]))
    return frame(close, "avgc", "avgc"), frame(pre, "max", "avg")


def all_sides(root, judge):
    """{arm: the picks}, and the seconds it took."""
    t0 = time.time()
    won = (lambda a, b: [a, b]) if judge else (lambda a, b: None)
    nfl = nfl_frame(root, judge)
    ufc = ufc_frame(root, judge)
    close, pre = soccer_frames(root, judge)
    out = {"NFL": sides(nfl, ["c_h", "c_a"], ["d_h", "d_a"], ["m_h", "m_a"], won("w_h", "w_a")),
           "UFC": sides(ufc, ["c_r", "c_b"], ["d_r", "d_b"], ["m_r", "m_b"], won("w_r", "w_b")),
           "soccer": sides(close, ["c_h", "c_a"], ["d_h", "d_a"], ["m_h", "m_a"], won("w_h", "w_a")),
           "soccer_pre_best": sides(pre, ["c_h", "c_a"], ["d_h", "d_a"], ["m_h", "m_a"], won("w_h", "w_a"))}
    return out, round(time.time() - t0, 1)


# ------------------------------------------------------------------ measures

def precision(picks):
    """What the dry run can say without an outcome: the return's standard
    error under the market's chances and the calibration gap's under ours."""
    n = len(picks)
    if not n:
        return {"picks": 0}
    c, d, m = (picks[k].to_numpy(float) for k in ("chance", "decimal", "market"))
    se = math.sqrt(float((m * (1 - m) * d * d).sum())) / n
    se_cal = math.sqrt(float((c * (1 - c)).sum())) / n
    return {"picks": n, "clusters": int(picks["cluster"].nunique()), "mean_decimal": float(d.mean()),
            "mean_chance": float(c.mean()), "market_chance": float(m.mean()),
            "implied_roi_shown": float((c * d - 1).mean()), "implied_roi_market": float((m * d - 1).mean()),
            "roi_se": se, "roi_half_width": Z * se, "roi_mde": (Z + POWER_Z) * se,
            "calibration_se": se_cal, "calibration_mde": (Z + POWER_Z) * se_cal}


def cluster_bootstrap(cluster, values, draws=DRAWS, seed=0, level=LEVEL):
    """{name: (lo, hi)}: the percentile interval of sum(value) / rows, the
    clusters resampled whole with replacement. values: {name: per-row array}."""
    _, inv = np.unique(np.asarray(cluster), return_inverse=True)
    k = int(inv.max()) + 1
    count = np.bincount(inv, minlength=k).astype(float)
    sums = {n: np.bincount(inv, weights=np.asarray(v, float), minlength=k) for n, v in values.items()}
    rng = np.random.default_rng(seed)
    got = {n: [] for n in values}
    for start in range(0, draws, CHUNK):
        idx = rng.integers(0, k, size=(min(CHUNK, draws - start), k))
        rows = count[idx].sum(axis=1)
        for n in values:
            got[n].append(sums[n][idx].sum(axis=1) / rows)
    tail = (1 - level) / 2 * 100
    return {n: tuple(float(x) for x in np.percentile(np.concatenate(g), [tail, 100 - tail])) for n, g in got.items()}


def record(picks, seed):
    """The measures of one arm's picks (judging)."""
    out = precision(picks)
    n = len(picks)
    if not n:
        return dict(out, won=0, reason="no past pick passed the filter")
    w = picks["won"].to_numpy(bool)
    c, d, m = (picks[k].to_numpy(float) for k in ("chance", "decimal", "market"))
    profit = np.where(w, d - 1, -1.0)
    out.update(won=int(w.sum()), share_won=float(w.mean()), roi=float(profit.mean()),
               gap_chance=float(w.mean() - c.mean()), gap_market=float(w.mean() - m.mean()))
    ci = cluster_bootstrap(picks["cluster"], {"roi": profit, "gap_chance": w - c, "gap_market": w - m},
                           seed=seed)
    for k, (lo, hi) in ci.items():
        out[f"{k}_lo"], out[f"{k}_hi"] = lo, hi
    out["bootstrap"] = {"draws": DRAWS, "seed": seed, "level": LEVEL, "clusters": out["clusters"]}
    if n < MIN_PICKS:
        out["reason"] = "too few past picks to measure a return"
    return out


def by_season(picks):
    rows = []
    for s, g in picks.groupby("season", sort=True):
        w = g["won"].to_numpy(bool)
        d = g["decimal"].to_numpy(float)
        rows.append({"season": int(s), "picks": int(len(g)), "won": int(w.sum()),
                     "roi": float(np.where(w, d - 1, -1.0).mean())})
    return rows


# ------------------------------------------------------------------ the run

def dry_run(test):
    with materialized(lambda name: (ROOT / INPUTS[name]["path"]).read_bytes()) as root:
        arms, secs = all_sides(root, judge=False)
    return {"definition": definition(), **{k: precision(v) for k, v in arms.items()}, "seconds": secs}


def definition():
    return {"min_decimal": MIN_DECIMAL, "min_chance": MIN_CHANCE, "draw": "never (soccer: home or away only)",
            "price": "closing", "min_picks": MIN_PICKS}


def judge(test, stored):
    with materialized(lambda name: test.read(name, stored)[0]) as root:
        arms, secs = all_sides(root, judge=True)
    by_sport, seasons = {}, {}
    for arm, picks in arms.items():
        r = record(picks, SEEDS[arm])
        r.update(scope=SCOPE[arm], seasons=SEASONS[arm])
        by_sport[arm] = r
        seasons[arm] = by_season(picks)
    lines = {s: by_sport[s] for s in ("NFL", "UFC", "soccer")}
    ok = all(r["picks"] >= MIN_PICKS for r in lines.values())
    rule = ("Descriptive, no gate: the record ships whatever it says. PASS when each sport has at least "
            f"{MIN_PICKS} picks, so each app's line carries a return; never a statement that the underdogs paid")
    primary = {s: {k: r.get(k) for k in ("picks", "won", "mean_chance", "market_chance", "roi", "roi_lo", "roi_hi")}
               for s, r in lines.items()}
    v = pr.verdict(ok, rule, primary)
    secondary = {"soccer_pre_best": by_sport.pop("soccer_pre_best")}
    return v, {"definition": definition(), "by_sport": by_sport, "secondary": secondary, "by_season": seasons,
               "seconds": secs}


if __name__ == "__main__":
    sys.exit(TEST.main(sys.argv[1:], run=judge, dry_run=dry_run))
