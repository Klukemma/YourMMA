"""Plan item 11: does a recalibration of the shipped MMA blend beat it?

The app's headline MMA probability is market_blend.blend: 0.25 * model +
0.75 * the closing line de-vigged in proportion (market_blend.devig),
clipped to [0.01, 0.99]. The audit of 2026-12-07 found that number
UNDERCONFIDENT: on 3,186 priced 2018+ walk-forward fights its calibration
slope is 1.33 [1.21, 1.44], and picks it rated 75-80% won 88.3% (n=239).
Two mechanisms could produce that, and they are tested here as one family.
Averaging two forecasts in probability space pulls every number toward a
half, which a slope on the logit undoes after the fact. And a proportional
de-vig leaves the favourite-longshot bias in the market term, which a power
de-vig removes by taking more of the margin from the longshot.

PRE-REGISTERED PLAN - written 2026-12-08, before the first run, and reported
unchanged.

What the audit already saw. This is a re-test of results the audit has
already looked at, not an independent discovery, and is read as such:
  * a slope on the shipped blend, p' = sigmoid(b * logit(p)), with b
    refitted YEARLY on earlier priced fights: -0.0045 [-0.0075, -0.0014]
    log loss against the shipped blend on 2018+ priced fights (95%,
    event-resampled), family-wise over the audit's 10 candidates
    [-0.0090, -0.0001]; -0.0054 on 2020+ and -0.0077 on 2023+; b between
    1.31 and 1.35 every year since 2016;
  * the market alone with a power de-vig: -0.0041 [-0.0069, -0.0013]
    against the shipped blend on the same fights. The power-de-vigged
    market INSIDE the blend (arms P and SP below) was not scored;
  * live, weakly the other way: +0.021 [-0.006, +0.056] for the slope on 63
    current-engine blended picks, during an upset-heavy run. Live is not a
    bar here: confirming a 0.0045 effect live needs about 2,650 fights;
  * the blend scores +0.0167 [+0.0110, +0.0225] worse log loss on opening
    lines than on closing lines (2,239 fights), and the live card prices
    from a line fetched days before the bell.
What is new here: b refitted PER EVENT instead of per year, the power-de-vig
arms, the family-wise bar on the wider of two bootstrap intervals, and the
three secondary gates.

Rows. experiments/model_compare_baseline_symmetric.csv, the shipped
recipe's walk-forward (year Y predicted by models fitted on fights of
earlier years only; 7,184 decided fights, 2011-01-01 to 2026-08-08, fitted
2026-10-02), read from the CSV as experiments/parlay_legs.py reads it: the
cache is the measured artefact, and model_compare.predictions() would
re-hash the feature matrix and refit sixteen years after any archive
change. No model is fitted in this file. The closing line is odds.csv,
matched exactly as model_compare.market_probabilities matches it
(normalised names, exact date, either corner order); the opening line is
opening_odds.csv (open_a/open_b), matched the same way. The sha256 of the
cache, odds.csv and opening_odds.csv at registration are recorded in
blend_recalibration_shadow.json; a run on different bytes says so.

Baseline arm (the shipped blend). p0 = market_blend.blend(p_model,
market_blend.devig(red price, blue price)), weight 0.75, clipped to
[0.01, 0.99]. Nothing is fitted.

Candidate arms - a family of three, so alpha = 0.05 / 3:

  S   slope        p = clip(sigmoid(b_e * logit(p0)), 0.01, 0.99)
  P   power        p = market_blend.blend(p_model, power(red price,
                   blue price)), weight 0.75, clipped as shipped
  SP  power+slope  p = clip(sigmoid(b'_e * logit(P's p)), 0.01, 0.99)

power(): the implied probabilities of the two prices (margin included,
market_blend.implied_probability) are ia and ib; k > 0 solves
ia**k + ib**k = 1 (brentq) and the red corner's chance is ia**k. It refuses
exactly the pairs market_blend.devig refuses (a missing side, a total
implied probability <= 0, a margin above market_blend.MAX_MARGIN), so every
arm and the baseline are scored on the same fights. logit() clips to
[0.001, 0.999] first (model_compare's EPS); the blend's own [0.01, 0.99]
range means the clip never binds on p0.

Fitting b - walk-forward PER EVENT. For an event dated d, b_e (arm S) and
b'_e (arm SP) minimise the mean Bernoulli log loss of sigmoid(b *
logit(p)) on every closing-priced fight in the cache dated STRICTLY before d
(expanding window from 2011), p being the arm's pre-slope probability (p0
for S, P's p for SP), with y the red corner's result. No intercept: a slope
alone keeps p(A beats B) = 1 - p(B beats A) under a corner swap. Bounded
scalar search over b in [0.25, 4.0] (scipy minimize_scalar, method
"bounded", xatol 1e-6). At least 200 such fights, or the event has no b and
no arm value. The model probabilities b is fitted on are themselves
walk-forward, so no parameter applied to an event has seen its result.

PRIMARY (i). The decision set (model_compare.decision_set: training sets of
4,000+ fights, 2018 onward) intersected with the closing-priced fights - the
audit counted 3,186. Metric: mean paired log loss, arm minus baseline
(model_compare.log_loss_rows). Bar: model_compare.compare with alpha =
0.05/3, 4,000 draws, seed 0; the wider of the event-resampled and the
fighter-resampled intervals; the arm PASSES (i) only if that interval's
upper bound is below 0. Nothing else is a pass of (i).

Secondary gates. Each is required before an arm may ship; none can rescue an
arm that fails (i).

  (ii)  Opening lines. The fights of the primary set that opening_odds.csv
        also prices with a pair market_blend.devig accepts (the audit
        counted 2,239). The arm is built from the OPENING pair with the
        SAME b_e / b'_e as in (i) - fitted on closing lines, as live would
        have to - and compared with the shipped blend built from the same
        opening pair. Passes if the mean paired log loss
        difference (arm minus baseline) is <= 0.

  (iii) Parlay profiles. experiments/parlay_profiles.py's protocol v2 is
        re-run through its own run() on the committed rows
        (experiments/parlay_legs.csv.gz, the rows behind the committed
        parlay_profiles.json; read, never rewritten), once as shipped and
        once per arm. Under an arm every fight's blended probability is the
        arm's, computed from the card's own snapshot price (the protocol's
        one-snapshot rule: closing or opening) and, for S and SP, the b
        fitted for the card's date exactly as in (i). Under P and SP,
        parlay_profiles.devig is replaced by the power rule for that re-run
        (same refusals: a missing side, an overround below 0 or above
        0.15), so the legs' market chances, edges, favourite flags and the
        market_only control move as a shipped power de-vig would move them.
        A profile is WORSE under an arm when its flat-stake ROI over every
        settled ticket of DEV and WINDOW together is lower than the same
        profile's ROI in the shipped re-run (point estimates; equal is not
        worse). Gated profiles: every one that reads the blended
        probability - steady, risker, risk_lover, risk_lover_method,
        mixed@{steady,risker,risk_lover} and mixed_else@{steady,risker,
        risk_lover}. market_only@* is the control: reported, not gated.
        Passes if no gated profile is worse. These ROIs are noisy (95%
        intervals of +-0.25 to +-3 per profile and period), so a real gain
        can fail this gate by chance; that is accepted, not adjusted.

  (iv)  One de-vig rule. market_blend.devig and failure_model.features must
        use one de-vig rule. Checked on a grid of American price pairs
        (each side from -1000 to -105 and from +100 to +1000 in steps of
        5, every pair market_blend.devig accepts): failure_model's
        market_fair must equal market_blend.devig to 1e-12. Arm S keeps the proportional
        rule, so (iv) holds for S if it holds for the code today. A power
        arm meets (iv) only in a ship commit that moves market_blend.devig
        AND failure_model (and parlay_profiles.devig and edge.devig, so the
        app keeps one rule) to the power rule, with a test; the run reports
        "required at ship" for P and SP.

Verdict. Each arm is reported PASS or FAIL on (i), (ii), (iii) and (iv)
separately. An arm is ELIGIBLE TO SHIP only if it passes (i), (ii) and
(iii) and (iv) is met (or, for a power arm, can only be met at ship). If
more than one is eligible, the one with the lowest primary log loss is
taken.

Reported, never a bar: the same table on every priced fight with a b (all
years), on 2020+ and on 2023+; log loss by year; accuracy and Brier deltas
(a slope never moves a probability across a half, so accuracy cannot move
under S, and under P and SP only where the de-vig flips a side); each arm's
own calibration slope on the primary set; calibration by decile; b_e and b'_e at the first event of each year; a
PER-QUARTER variant of S and SP (b fitted on fights dated before the first
day of the event's calendar quarter) as a robustness check; the 2025 fights
priced by opening lines only (odds.csv has no 2025 closing lines), each arm
against the shipped blend on the opening pair with the per-event b; the
parlay re-runs per period (ROI, hit rate, the tickets' expected hit rate,
tickets per profile) and the market_only control; and whether the shipped
re-run reproduces the committed parlay_profiles.json.

Shadow for UFC 335. Recorded in the plan commit, before any run:
b fitted on every closing-priced fight in the cache before 2026-12-12 (the
cache ends 2026-08-08, so: all of them), for S, and b' for SP, in
blend_recalibration_shadow.json. After the card, the shadow number for each
bout is clip(sigmoid(b * logit(win_prob)), 0.01, 0.99) on the logged
win_prob. It is never shown in the app and never graded as a pick.

Shipping. Nothing in this experiment reaches UFC 335 (Saturday 2026-12-12):
plan item 11 says not before Friday, and an eligible arm would move every
priced number and every parlay days before the card. An ELIGIBLE arm is
implemented in the shipped path (market_blend.py and every place the blend
is applied, failure_model.py if the de-vig changes, the parlay code that
reads the probabilities, app_export.py) behind ONE constant that ships OFF,
with tests; the repo's parlay-profile backtest is re-run (its committed
record must not move while the constant is off - the record with it on is
gate (iii)); and the commit lists each UFC 335 bout's shipped probability
before and after (from app/data/card.json). The production b is the shadow
b above, its fitting range stated, refitted whenever the walk-forward cache
is refitted. Turning the constant on is the owner's decision after review. If no arm is
eligible, the shipped path is not touched and this file says so.

Caveats stated before the run. The harness models are up to a year staler
than production (model_compare docstring), the same for every arm. The 0.75
weight was chosen on the whole priced history, so the baseline is not
point-in-time; that favours the baseline and cannot manufacture a pass. b is
fitted on closing lines, while the live card prices from lines fetched days
earlier - gate (ii) is the check, and it is a point estimate. A pass means
the transform beats the shipped blend in the backtest; it does not mean the
blend beats the market, which it does not (+0.0026 [+0.0002, +0.0048] on
the 2018+ priced fights).

POST-REGISTRATION NOTES - added after the first run; nothing above this line
changed (its sha256 is in blend_recalibration_plan.sha256 and main() refuses
to run if it moves).

  (none yet: the plan, its sha256 and the UFC 335 shadow b were committed
  before the first run)

    nice -n 10 python engine/experiments/blend_recalibration.py
"""

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize_scalar

ENGINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENGINE))

import market_blend  # noqa: E402
from experiments import model_compare as mc  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = Path(__file__).with_suffix(".json")
PLAN_FILE = Path(__file__).with_name("blend_recalibration_plan.sha256")
SHADOW_FILE = Path(__file__).with_name("blend_recalibration_shadow.json")
CACHE = HERE / "model_compare_baseline_symmetric.csv"
ODDS = mc.ODDS_CSV
OPENING = ENGINE / "data" / "opening_odds.csv"

PLAN_START = "PRE-REGISTERED PLAN"
PLAN_END = "POST-REGISTRATION NOTES"
FAMILY = 3
ALPHA = 0.05 / FAMILY
DRAWS = 4000
SEED = 0
MIN_B_TRAIN = 200
B_BOUNDS = (0.25, 4.0)
B_XATOL = 1e-6
CLIP = mc.EPS
LO, HI = 0.01, 0.99          # market_blend.blend's range
SHADOW_CUTOFF = "2026-12-12"  # UFC 335
ARMS = ("S", "P", "SP")
ARM_NAMES = {"S": "slope on the shipped blend",
             "P": "power de-vig inside the blend",
             "SP": "power de-vig, then a slope"}
SLOPE_OF = {"S": "p_ship", "SP": "p_P"}   # the pre-slope probability each slope arm fits on


# --------------------------------------------------------------------------
# the plan
# --------------------------------------------------------------------------

def plan_text(doc=None):
    """The pre-registered section of the docstring, and nothing after it."""
    doc = __doc__ if doc is None else doc
    return doc[doc.index(PLAN_START):doc.index(PLAN_END)]


def plan_sha256(doc=None):
    return hashlib.sha256(plan_text(doc).encode()).hexdigest()


def check_plan(path=PLAN_FILE, doc=None):
    """Register the plan's hash the first time; refuse to run if it has
    moved since. Returns {"sha256", "registered_at", ...}."""
    current = plan_sha256(doc)
    if path.exists():
        stored = json.loads(path.read_text())
        if stored["sha256"] != current:
            raise SystemExit(
                f"the pre-registered plan has changed since it was registered "
                f"({stored['registered_at']}): {stored['sha256'][:12]} -> {current[:12]}. "
                f"Restore the plan, or register a new experiment under a new name.")
        return stored
    stored = {"sha256": current,
              "registered_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    path.write_text(json.dumps(stored, indent=1) + "\n")
    return stored


def file_sha256(path):
    return mc.file_sha256(path)


def input_hashes():
    return {"model_compare_baseline_symmetric.csv": file_sha256(CACHE),
            "odds.csv": file_sha256(ODDS), "opening_odds.csv": file_sha256(OPENING)}


# --------------------------------------------------------------------------
# the transforms
# --------------------------------------------------------------------------

def logit(p):
    p = np.clip(np.asarray(p, float), CLIP, 1 - CLIP)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, float)))


def slope(p, b):
    """clip(sigmoid(b * logit(p)), 0.01, 0.99); NaN where p or b is NaN."""
    return np.clip(sigmoid(np.asarray(b, float) * logit(p)), LO, HI)


def power_from_implied(ia, ib):
    """(pa, pb) with ia**k + ib**k = 1, k > 0; the power de-vig."""
    ia, ib = float(ia), float(ib)
    if not (0.0 < ia < 1.0 and 0.0 < ib < 1.0):
        raise ValueError(f"implied probabilities must lie in (0, 1): {ia}, {ib}")
    if abs(ia + ib - 1.0) < 1e-15:
        return ia, ib
    k = brentq(lambda k: ia ** k + ib ** k - 1.0, 1e-6, 1e3, xtol=1e-14, rtol=1e-14,
               maxiter=500)
    return ia ** k, ib ** k


def power_devig(pick_odds, opponent_odds, *, max_margin=market_blend.MAX_MARGIN):
    """market_blend.devig's contract with the power rule: the pick's chance,
    or None for exactly the pairs devig refuses."""
    mine = market_blend.implied_probability(pick_odds)
    theirs = market_blend.implied_probability(opponent_odds)
    if mine is None or theirs is None:
        return None
    total = mine + theirs
    if total <= 0 or total - 1.0 > max_margin:
        return None
    return power_from_implied(mine, theirs)[0]


def power_devig_decimal(dec_a, dec_b, max_margin=0.15):
    """parlay_profiles.devig's contract (decimal prices, refuses an
    overround below 0 or above max_margin) with the power rule."""
    import parlay_profiles as pp
    if pp.devig(dec_a, dec_b, max_margin=max_margin) is None:
        return None
    return power_from_implied(1.0 / float(dec_a), 1.0 / float(dec_b))


def fit_b(p, y):
    """The no-intercept slope: argmin_b mean log loss of sigmoid(b logit p)."""
    x = logit(p)
    y = np.asarray(y, float)

    def nll(b):
        z = b * x
        return float(np.mean(np.logaddexp(0.0, z) - y * z))

    r = minimize_scalar(nll, bounds=B_BOUNDS, method="bounded", options={"xatol": B_XATOL})
    return float(r.x)


def b_by_cutoff(train_dates, train_p, train_y, cutoffs, min_train=MIN_B_TRAIN):
    """{cutoff: (b, n)} - b fitted on the training rows dated STRICTLY before
    each cutoff; (nan, n) when fewer than min_train rows qualify."""
    dates = pd.to_datetime(pd.Series(train_dates)).to_numpy()
    p = np.asarray(train_p, float)
    y = np.asarray(train_y, float)
    ok = np.isfinite(p)
    out = {}
    for c in sorted(set(pd.to_datetime(pd.Series(list(cutoffs))))):
        m = ok & (dates < np.datetime64(c))
        n = int(m.sum())
        out[pd.Timestamp(c)] = (fit_b(p[m], y[m]) if n >= min_train else float("nan"), n)
    return out


def quarter_start(dates):
    d = pd.to_datetime(pd.Series(dates))
    return d.dt.to_period("Q").dt.start_time


# --------------------------------------------------------------------------
# the rows
# --------------------------------------------------------------------------

def raw_pairs(frame, prices):
    """(red price, blue price) per row, NaN where unpriced - the lookup of
    model_compare.market_probabilities, keeping the prices."""
    red = np.full(len(frame), np.nan)
    blue = np.full(len(frame), np.nan)
    for i, (r, b, date) in enumerate(zip(frame["red_norm"], frame["blue_norm"],
                                         pd.to_datetime(frame["date"]))):
        day = date.date()
        if (r, b, day) in prices:
            red[i], blue[i] = prices[(r, b, day)]
        elif (b, r, day) in prices:
            blue[i], red[i] = prices[(b, r, day)]
    return red, blue


def _devig_rows(red, blue, rule):
    out = np.full(len(red), np.nan)
    for i, (a, b) in enumerate(zip(red, blue)):
        if np.isfinite(a) and np.isfinite(b):
            p = rule(a, b)
            out[i] = np.nan if p is None else p
    return out


def _blend_rows(p_model, p_market):
    out = np.full(len(p_model), np.nan)
    for i, (m, k) in enumerate(zip(p_model, p_market)):
        if np.isfinite(k):
            out[i] = market_blend.blend(m, k)
    return out


def load_frame(cache=CACHE, odds=ODDS, opening=OPENING):
    """The cached walk-forward with both snapshots' raw pairs, both de-vigs
    and the shipped and power blends attached."""
    f = pd.read_csv(cache, parse_dates=["date"])
    for snap, path, cols in (("close", odds, ("odds_a", "odds_b")),
                             ("open", opening, ("open_a", "open_b"))):
        red, blue = raw_pairs(f, mc.load_prices(path, columns=cols))
        f[f"red_{snap}"], f[f"blue_{snap}"] = red, blue
        f[f"mk_prop_{snap}"] = _devig_rows(red, blue, market_blend.devig)
        f[f"mk_pow_{snap}"] = _devig_rows(red, blue, power_devig)
        f[f"ship_{snap}"] = _blend_rows(f["p_model"].to_numpy(), f[f"mk_prop_{snap}"].to_numpy())
        f[f"pow_{snap}"] = _blend_rows(f["p_model"].to_numpy(), f[f"mk_pow_{snap}"].to_numpy())
    # the shipped market, matched as model_compare matches it
    check = mc.market_probabilities(f, mc.load_prices(odds))
    same = np.isfinite(check) == np.isfinite(f["mk_prop_close"].to_numpy())
    if not same.all() or not np.allclose(check[np.isfinite(check)],
                                         f["mk_prop_close"].to_numpy()[np.isfinite(check)],
                                         atol=1e-12):
        raise AssertionError("closing-line match differs from model_compare.market_probabilities")
    f["priced_close"] = np.isfinite(f["ship_close"])
    f["priced_open"] = np.isfinite(f["ship_open"])
    return f


def shadow_b(frame=None, cutoff=SHADOW_CUTOFF):
    """b (arm S) and b' (arm SP) fitted on every closing-priced cached fight
    dated before `cutoff` - the UFC 335 shadow. Fits only; scores nothing."""
    f = load_frame() if frame is None else frame
    pr = f[f["priced_close"] & (f["date"] < pd.Timestamp(cutoff))]
    return {
        "cutoff": cutoff,
        "b_S": fit_b(pr["ship_close"], pr["y"]),
        "b_SP": fit_b(pr["pow_close"], pr["y"]),
        "fitted_on": int(len(pr)),
        "date_range": [str(pr["date"].min().date()), str(pr["date"].max().date())],
    }


def write_shadow(path=SHADOW_FILE):
    """Registration-time record: the shadow b and the input hashes."""
    s = shadow_b()
    s.update({
        "written": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "inputs_sha256": input_hashes(),
        "plan_sha256": plan_sha256(),
        "use": "after UFC 335, shadow p = clip(sigmoid(b_S * logit(logged win_prob)), "
               "0.01, 0.99); never shown in the app, never graded as a pick",
        "note": "fitted at registration, before any walk-forward comparison was run; "
                "a fit, not a test",
    })
    path.write_text(json.dumps(s, indent=1) + "\n")
    return s


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "--register":
    reg = check_plan()
    print(f"plan sha256 {reg['sha256']} registered {reg['registered_at']}")
    print(json.dumps(write_shadow(), indent=1))
