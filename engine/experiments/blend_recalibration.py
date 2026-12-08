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

  * Order. The plan, its sha256 (registered 2026-12-08T17:08:31Z) and the
    UFC 335 shadow (b = 1.3374, b' = 1.2710, fitted on 5,897 closing-priced
    fights 2011-01-01..2026-08-01) were committed before any comparison was
    run. Every run read the registered input bytes (the cache, odds.csv,
    opening_odds.csv: sha256 identical to the shadow file's).
  * The first run crashed. It printed (i) and (ii), then died in gate (iii)
    with a RecursionError: power_devig_decimal asked parlay_profiles.devig
    for the refusal after run_parlays had swapped that function for
    power_devig_decimal itself. The fix captures the proportional function
    at import (_PP_DEVIG); no plan text, metric or gate moved. The complete
    second run printed (i) and (ii) digit for digit as the first. Later
    runs only added the two POST HOC blocks below (the parlay noise, the
    market comparison) and this text; every registered field of the JSON
    is identical to the second run's.

  * RESULT (i), primary, 3,186 decision-set closing-priced fights, 303
    events, 2018-2026; shipped blend 0.6093 log loss, 67.5% accuracy.
    Wider of event/fighter interval at 1 - 0.05/3:
        S   0.6048  -0.0045  [-0.0082, -0.0008]  PASS
        P   0.6075  -0.0018  [-0.0025, -0.0010]  PASS
        SP  0.6046  -0.0047  [-0.0087, -0.0008]  PASS
    (event and fighter intervals: S [-0.0082, -0.0008] / [-0.0071,
    -0.0017]; P [-0.0025, -0.0010] / [-0.0023, -0.0013]; SP [-0.0087,
    -0.0008] / [-0.0075, -0.0018].) Accuracy 67.5% for S, 67.6% for P and
    SP. The per-event slope reproduces the audit's yearly -0.0045; it was
    seen before, and this is a re-test, not a discovery.
  * RESULT (ii), opening lines, 2,239 fights, 248 events; shipped blend on
    the opening pair 0.6298. S -0.0034 [-0.0075, +0.0005], P -0.0013
    [-0.0022, -0.0004], SP -0.0032 [-0.0076, +0.0010]. All three PASS (the
    gate is the point estimate <= 0); the slope arms' intervals cross zero
    here, so on stale prices the gain is not established, only not
    negative.
  * RESULT (iii), parlay profiles: ALL THREE FAIL. The shipped re-run
    reproduces the committed parlay_profiles.json exactly (tickets, wins,
    ROI per profile and period). Pooled DEV+WINDOW ROI, shipped -> arm,
    worse profiles only:
        S   risker +0.120 -> +0.111, risk_lover_method +1.157 -> +0.262,
            mixed@steady (= mixed_else@steady) +0.134 -> +0.123,
            mixed@risker (= mixed_else@risker) +0.092 -> +0.040,
            mixed_else@risk_lover -0.067 -> -0.256   (7 of 10 worse)
        P   risker -> +0.106, risk_lover -0.624 -> -0.671,
            risk_lover_method -> +1.034, mixed@risk_lover +0.546 -> +0.102,
            mixed_else@risk_lover -> -0.342          (5 of 10 worse)
        SP  the same seven profiles as S             (7 of 10 worse)
    The slope moves which legs qualify (the pool thresholds are on the
    blended probability): risk_lover tickets go from 133 to 226 under S.
  * RESULT (iv): 89,380 price pairs; failure_model's market_fair equals
    market_blend.devig exactly (max gap 0), so S keeps one rule. The power
    rule differs from failure_model's by up to 0.154, so P and SP would
    need failure_model, parlay_profiles.devig and edge.devig moved with
    market_blend at ship ("required at ship").

  * VERDICT. S: (i) PASS, (ii) PASS, (iii) FAIL, (iv) met. P: PASS, PASS,
    FAIL, required at ship. SP: PASS, PASS, FAIL, required at ship. NO ARM
    IS ELIGIBLE. market_blend.py, failure_model.py, the parlay code and
    app_export.py are not touched, and nothing reaches UFC 335. The verdict
    is the pre-registered rule applied as written.

  * How to read the failure - post hoc, never a bar. The plan said gate
    (iii) is a point-estimate check on noisy ROIs that a real gain can fail
    by chance. A paired bootstrap over cards (POST HOC block in the JSON)
    says that is what happened for S and SP: every pooled ROI difference's
    95% interval crosses zero (e.g. S risk_lover_method -0.895 [-2.171,
    +0.209], S mixed@risker -0.051 [-0.341, +0.229]). P is different: on
    three long-shot profiles its intervals sit at or below zero
    (risk_lover_method -0.123 [-0.283, -0.022], mixed_else@risk_lover
    -0.275 [-0.827, -0.004], risk_lover -0.047 [-0.167, +0.000]) - weak
    evidence that the power de-vig hurts the long-shot tickets. The
    ticket-level log loss of the combined chance a ticket shows is mixed
    for the slope: better for mixed (steady band 0.5564 -> 0.5513 under S,
    risker band 0.3478 -> 0.3407) and worse for steady (0.4921 -> 0.5228).
    None of this re-decides anything. A slope that ships would need a NEW
    experiment, under a new name, with a parlay criterion written before
    its run (e.g. ticket-level log loss, or a paired interval) - and it
    would be a re-test, because these numbers are now seen.

  * Secondaries (never a bar). Every closing-priced fight with a b (5,694,
    2011-2026): S -0.0040 [-0.0078, +0.0002], P -0.0014 [-0.0019, -0.0008],
    SP -0.0039 [-0.0078, +0.0003]. 2020+ (2,293): S -0.0053, P -0.0019, SP
    -0.0055. 2023+ (939): S -0.0076, P -0.0027, SP -0.0080. Per-quarter b
    on the primary set: S -0.0045, SP -0.0047, the same as per event. 2025
    opening-only fights (217): S -0.0055 [-0.0222, +0.0134], P -0.0024, SP
    -0.0057. By year the slope is worse in 2011, 2014, 2015, 2019 and 2021
    (by at most 0.0021) and better in the other ten priced years.
    Calibration slope on the primary set: shipped 1.329 [1.212, 1.457], S
    0.997, P 1.252, SP 0.985. b at the first event of each year: 1.83 in
    2011, falling to 1.35 by 2016, then 1.31-1.36 every year to 2026.

  * The market is still the benchmark - post hoc, never a bar. On the
    primary set the closing market alone scores 0.6068. Arm minus market
    (95%, wider of event/fighter): shipped +0.0026 [+0.0002, +0.0048], S
    -0.0019 [-0.0051, +0.0012], P +0.0008 [-0.0014, +0.0028], SP -0.0021
    [-0.0053, +0.0011]. A recalibrated blend would be level with the
    market, not measurably better; this experiment did not register that
    comparison and claims nothing from it.
  * What stays. The shipped blend is underconfident (calibration slope
    1.33) and every arm corrects part of that on closing lines; the
    correction is real on the registered bar and fails the parlay gate.
    The UFC 335 shadow b (1.3374) stays recorded for the after-card check
    on the logged win_prob.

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
import parlay_profiles as _pp  # noqa: E402
from experiments import model_compare as mc  # noqa: E402

_PP_DEVIG = _pp.devig   # the proportional decimal de-vig, before any swap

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
    overround below 0 or above max_margin) with the power rule. The refusal
    is decided by the ORIGINAL proportional function, captured at import,
    because run_parlays swaps parlay_profiles.devig for this one."""
    if _PP_DEVIG(dec_a, dec_b, max_margin=max_margin) is None:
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


# --------------------------------------------------------------------------
# the arms
# --------------------------------------------------------------------------

def _pre_slope(arm):
    """The closing-line column a slope arm's b is fitted on."""
    return "ship_close" if arm == "S" else "pow_close"


def attach_arms(f, cadence="event"):
    """b per event (or per quarter) for S and SP, and every arm on both
    snapshots. Returns (frame, {"S": {cutoff: (b, n)}, "SP": {...}})."""
    f = f.copy()
    pool = f[f["priced_close"]]
    dates = pd.to_datetime(f["date"])
    cut = dates if cadence == "event" else quarter_start(dates)
    f["cutoff"] = pd.to_datetime(cut).to_numpy()
    paths = {}
    for arm in SLOPE_OF:
        table = b_by_cutoff(pool["date"], pool[_pre_slope(arm)], pool["y"], f["cutoff"])
        paths[arm] = table
        f[f"b_{arm}"] = [table[pd.Timestamp(c)][0] for c in f["cutoff"]]
    for snap in ("close", "open"):
        f[f"p_ship_{snap}"] = f[f"ship_{snap}"]
        f[f"p_S_{snap}"] = slope(f[f"ship_{snap}"], f["b_S"])
        f[f"p_P_{snap}"] = f[f"pow_{snap}"]
        f[f"p_SP_{snap}"] = slope(f[f"pow_{snap}"], f["b_SP"])
    return f, paths


def _nan_to_none(x):
    if isinstance(x, dict):
        return {str(k): _nan_to_none(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_nan_to_none(v) for v in x]
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, pd.Timestamp):
        return str(x.date())
    return x


def compare_arms(frame, snap, label, arms=ARMS, decides=True, verbose=True, suffix=""):
    """Every arm against the shipped blend on `frame` (one snapshot)."""
    y = frame["y"].to_numpy(float)
    base = frame[f"p_ship_{snap}"].to_numpy(float)
    out = {"label": label, "snapshot": snap, "n": int(len(frame)),
           "events": int(frame["event"].nunique()),
           "years": sorted(int(v) for v in frame["year"].unique()),
           "decides": bool(decides), "shipped": mc.metrics(y, base), "arms": {}}
    if verbose:
        print(f"\n{'=' * 79}\n{label}: {len(frame):,} fights, {out['events']:,} events, "
              f"{snap} line\n{'=' * 79}")
        b = out["shipped"]
        print(f"  {'shipped blend':<16}{b['log_loss']:>9.4f}{'':>10}{'':<32}"
              f"{b['accuracy']:>8.1%}{b['brier']:>8.4f}")
    for arm in arms:
        col = f"p_{arm}{suffix}_{snap}"
        r = mc.compare(y, base, frame[col].to_numpy(float), frame["event"].to_numpy(),
                       red=frame["red_norm"].to_numpy(), blue=frame["blue_norm"].to_numpy(),
                       alpha=ALPHA, draws=DRAWS, seed=SEED, label_base="shipped",
                       label_cand=arm)
        d = r["delta"]["log_loss"]
        r["passes"] = bool(d["high"] < 0) if decides else None
        out["arms"][arm] = r
        if verbose:
            m = r[arm]
            verdict = "" if not decides else ("PASS" if r["passes"] else "FAIL")
            print(f"  {arm + suffix:<16}{m['log_loss']:>9.4f}{d['mean']:>+10.4f}  "
                  f"[{d['low']:+.4f}, {d['high']:+.4f}]{'':<12}{m['accuracy']:>8.1%}"
                  f"{m['brier']:>8.4f}  {verdict}")
            print(f"  {'':<16}{'':>19}  event [{d['event_low']:+.4f}, {d['event_high']:+.4f}]"
                  f"  fighter [{d['fighter_low']:+.4f}, {d['fighter_high']:+.4f}]")
    return out


def calibration_slope(y, p, events, draws=1000, seed=SEED):
    """Logistic slope and intercept of y on logit(p), with a 95% event-
    resampled interval for the slope (reported, never a bar)."""
    from sklearn.linear_model import LogisticRegression
    x = logit(p).reshape(-1, 1)
    y = np.asarray(y, float)
    m = LogisticRegression(C=1e6, max_iter=1000).fit(x, y)
    uniq, inv = np.unique(np.asarray(events), return_inverse=True)
    idx = [np.flatnonzero(inv == i) for i in range(len(uniq))]
    rng = np.random.default_rng(seed)
    sl = []
    for _ in range(draws):
        pick = np.concatenate([idx[i] for i in rng.integers(0, len(uniq), len(uniq))])
        sl.append(LogisticRegression(C=1e6, max_iter=1000).fit(x[pick], y[pick]).coef_[0][0])
    lo, hi = np.percentile(sl, [2.5, 97.5])
    return {"slope": float(m.coef_[0][0]), "intercept": float(m.intercept_[0]),
            "slope_low95": float(lo), "slope_high95": float(hi)}


# --------------------------------------------------------------------------
# gate (iii): the parlay profiles re-run
# --------------------------------------------------------------------------

def parlay_blends(legs, arm, b_tables):
    """{fight_id: red blended probability under `arm`} from each card's own
    snapshot price; fights whose pair the arm's de-vig refuses are left out
    (fight_legs then builds no leg for them, as it does when shipped)."""
    out = {}
    for r in legs.itertuples(index=False):
        pair = (_PP_DEVIG(r.dec_red, r.dec_blue) if arm == "S"
                else power_devig_decimal(r.dec_red, r.dec_blue))
        if pair is None:
            continue
        pb = market_blend.blend(float(r.p_model), pair[0])
        if arm in SLOPE_OF:
            b = b_tables[arm][pd.Timestamp(r.date)][0]
            if not np.isfinite(b):
                continue
            pb = float(slope(pb, b))
        out[r.fight_id] = pb
    return out


def run_parlays(legs, arm, b_tables):
    """experiments/parlay_profiles.run on the committed rows, as shipped or
    under an arm (the blend injected per fight; the power arms also swap
    parlay_profiles.devig for the power rule for the duration)."""
    import parlay_profiles as pp
    from experiments import parlay_profiles as ppx
    if arm == "shipped":
        return ppx.run(legs)
    blends = parlay_blends(legs, arm, b_tables)
    orig_row, orig_devig = ppx.fight_from_row, pp.devig

    def fight_from_row(r):
        f = orig_row(r)
        if r["fight_id"] in blends:
            f["p_blend"] = blends[r["fight_id"]]
        return f

    ppx.fight_from_row = fight_from_row
    if arm in ("P", "SP"):
        pp.devig = power_devig_decimal
    try:
        return ppx.run(legs)
    finally:
        ppx.fight_from_row, pp.devig = orig_row, orig_devig


def pooled_roi(rows, names):
    """{profile: {"tickets", "roi"}} over every settled ticket of DEV and
    WINDOW together (flat 1 unit: ROI = mean profit)."""
    t = pd.DataFrame(rows)
    t = t[t["status"].isin(("won", "lost", "void"))]
    out = {}
    for name in names:
        g = t[t["profile"] == name]
        out[name] = {"tickets": int(len(g)),
                     "roi": float(g["profit"].mean()) if len(g) else None}
    return out


def worse_profiles(arm_pooled, shipped_pooled, gated):
    """Gate (iii)'s rule: the gated profiles whose pooled ROI under the arm
    is LOWER than shipped (equal is not worse; a profile the arm leaves
    without a settled ticket, where shipped had one, counts as worse; one
    shipped never ticketed is not judged)."""
    worse = []
    for name in gated:
        a, s = arm_pooled[name]["roi"], shipped_pooled[name]["roi"]
        if s is not None and (a is None or a < s):
            worse.append(name)
    return worse


def parlay_gate(b_tables, verbose=True):
    from experiments import parlay_legs
    from experiments import parlay_profiles as ppx
    legs = pd.read_csv(parlay_legs.OUT)
    gated = [n for n in ppx.NAMES if not n.startswith("market_only")]
    control = [n for n in ppx.NAMES if n.startswith("market_only")]
    runs = {arm: run_parlays(legs, arm, b_tables) for arm in ("shipped",) + ARMS}
    committed = json.loads(ppx.OUT.read_text())
    reproduces = all(
        committed["results"][p][n].get(k) == runs["shipped"]["results"][p][n].get(k)
        for p in ppx.PERIODS for n in ppx.NAMES for k in ("tickets", "wins", "roi"))
    pooled = {arm: pooled_roi(runs[arm]["rows"], ppx.NAMES) for arm in runs}
    out = {"rows_file": parlay_legs.OUT.name, "rows_sha256": file_sha256(parlay_legs.OUT),
           "shipped_rerun_reproduces_committed_json": bool(reproduces),
           "gated_profiles": gated, "control_profiles": control,
           "pooled": pooled,
           "by_period": {arm: runs[arm]["results"] for arm in runs},
           "cards": {p: int(runs["shipped"]["cards"].get(p, 0)) for p in ppx.PERIODS},
           "window_end": str(runs["shipped"]["window_end"]), "arms": {}}
    for arm in ARMS:
        worse = worse_profiles(pooled[arm], pooled["shipped"], gated)
        out["arms"][arm] = {"worse": worse, "passes": not worse}
    if verbose:
        print(f"\n{'=' * 79}\nGATE (iii) parlay profiles re-run on {parlay_legs.OUT.name}; "
              f"shipped re-run reproduces the committed JSON: {reproduces}\n{'=' * 79}")
        print(f"  {'pooled DEV+WINDOW ROI (tickets)':<36}"
              + "".join(f"{a:>17}" for a in runs))
        for name in ppx.NAMES:
            tag = "" if name in gated else " (control)"
            cells = "".join(
                f"{'n/a':>17}" if pooled[a][name]["roi"] is None
                else f"{pooled[a][name]['roi']:>+11.4f} ({pooled[a][name]['tickets']:>3})"
                for a in runs)
            print(f"  {name + tag:<36}{cells}")
        for arm in ARMS:
            w = out["arms"][arm]["worse"]
            print(f"  {arm}: " + ("PASS (no gated profile worse)" if not w
                                  else f"FAIL - worse: {', '.join(w)}"))
    return out, runs


def parlay_noise(runs, names, draws=DRAWS, seed=SEED):
    """POST HOC, never a bar (added after the first run): how far the pooled
    ROI difference (arm minus shipped) is from noise - a paired bootstrap
    over CARDS (a card gives at most one ticket per profile, so resampling
    cards resamples tickets in pairs), 95%; and each profile's ticket-level
    log loss of the combined chance it shows (won 1 / lost 0, void left
    out), the calibration of the number on the ticket."""
    frames = {}
    for arm, run in runs.items():
        t = pd.DataFrame(run["rows"])
        t = t[t["status"].isin(("won", "lost", "void"))].copy()
        t["card"] = t["event"].astype(str) + "|" + t["date"].astype(str)
        frames[arm] = t
    out = {"note": "post hoc, added after the first run; never a bar", "roi_delta": {},
           "ticket_log_loss": {}}
    rng_seed = seed
    for arm in ARMS:
        out["roi_delta"][arm] = {}
        for name in names:
            a = frames[arm][frames[arm]["profile"] == name].set_index("card")["profit"]
            s = frames["shipped"][frames["shipped"]["profile"] == name].set_index("card")["profit"]
            cards = sorted(set(a.index) | set(s.index))
            if not len(a) or not len(s):
                out["roi_delta"][arm][name] = None
                continue
            pa = a.reindex(cards).to_numpy(float)
            ps = s.reindex(cards).to_numpy(float)
            ha, hs = np.isfinite(pa), np.isfinite(ps)
            pa, ps = np.nan_to_num(pa), np.nan_to_num(ps)
            rng = np.random.default_rng(rng_seed)
            d = np.empty(draws)
            for i in range(draws):
                w = np.bincount(rng.integers(0, len(cards), len(cards)), minlength=len(cards))
                na, ns = (w * ha).sum(), (w * hs).sum()
                d[i] = ((w * pa).sum() / na if na else np.nan) - \
                    ((w * ps).sum() / ns if ns else np.nan)
            d = d[np.isfinite(d)]
            out["roi_delta"][arm][name] = {
                "mean": float(a.mean() - s.mean()),
                "low95": float(np.percentile(d, 2.5)), "high95": float(np.percentile(d, 97.5)),
                "cards": len(cards), "same_ticket_cards": int(_same_tickets(
                    runs[arm]["rows"], runs["shipped"]["rows"], name))}
    for arm, t in frames.items():
        out["ticket_log_loss"][arm] = {}
        for name in names:
            g = t[(t["profile"] == name) & t["status"].isin(("won", "lost"))]
            if not len(g):
                out["ticket_log_loss"][arm][name] = None
                continue
            yy = (g["status"] == "won").to_numpy(float)
            out["ticket_log_loss"][arm][name] = {
                "tickets": int(len(g)), "log_loss": float(mc.log_loss_rows(yy, g["p"]).mean()),
                "hit_rate": float(yy.mean()), "expected": float(g["p"].mean())}
    return out


def _same_tickets(rows_a, rows_b, name):
    """Cards on which the profile's ticket has the same legs in both runs."""
    def legs(rows):
        return {(r["event"], r["date"]): r["legs"] for r in rows
                if r["profile"] == name and r["status"] in ("won", "lost", "void")}
    a, b = legs(rows_a), legs(rows_b)
    return sum(1 for k in a if b.get(k) == a[k])


# --------------------------------------------------------------------------
# gate (iv): one de-vig rule
# --------------------------------------------------------------------------

def devig_grid():
    side = list(range(-1000, -104, 5)) + list(range(100, 1001, 5))
    return [(a, b) for a in side for b in side if market_blend.devig(a, b) is not None]


def failure_model_market(a, b):
    """failure_model.features' market_fair for a pick priced a against b."""
    import failure_model
    from roi import index_odds
    idx = index_odds([("2020-01-01", "Alpha Fighter", "Beta Fighter", a, b)])
    bet = {"pick": "Alpha Fighter", "opponent": "Beta Fighter", "date": "2020-01-01",
           "win_probability": 0.5, "confidence": 0.0}
    return failure_model.features(bet, idx)["market_fair"]


def devig_gate(verbose=True):
    grid = devig_grid()
    fm = np.array([failure_model_market(a, b) for a, b in grid])
    prop = np.array([market_blend.devig(a, b) for a, b in grid])
    powr = np.array([power_devig(a, b) for a, b in grid])
    gap_prop = float(np.max(np.abs(fm - prop)))
    gap_pow = float(np.max(np.abs(fm - powr)))
    today = gap_prop <= 1e-12
    out = {"pairs": len(grid), "max_gap_failure_model_vs_devig": gap_prop,
           "max_gap_failure_model_vs_power": gap_pow,
           "one_rule_in_current_code": bool(today),
           "arms": {"S": {"status": "met" if today else "NOT met", "passes": bool(today)},
                    "P": {"status": "required at ship", "passes": None},
                    "SP": {"status": "required at ship", "passes": None}}}
    if verbose:
        print(f"\nGATE (iv) one de-vig rule: {len(grid):,} price pairs; failure_model vs "
              f"market_blend.devig max gap {gap_prop:.2e}; vs the power rule {gap_pow:.4f}")
        for arm, v in out["arms"].items():
            print(f"  {arm}: {v['status']}")
    return out


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

def year_firsts(paths):
    out = {}
    for arm, table in paths.items():
        by_year = {}
        for c, (b, n) in sorted(table.items()):
            if np.isfinite(b) and c.year not in by_year:
                by_year[c.year] = {"first_cutoff": str(c.date()), "b": b, "fitted_on": n}
        out[arm] = by_year
    return out


def verdicts(res):
    out = {}
    for arm in ARMS:
        g1 = res["primary"]["arms"][arm]["passes"]
        g2 = res["gate_ii_opening"]["arms"][arm]["passes"]
        g3 = res["gate_iii_parlays"]["arms"][arm]["passes"]
        g4 = res["gate_iv_devig"]["arms"][arm]
        g4ok = g4["passes"] if g4["passes"] is not None else True   # met only at ship
        out[arm] = {"i_primary": "PASS" if g1 else "FAIL",
                    "ii_opening": "PASS" if g2 else "FAIL",
                    "iii_parlays": "PASS" if g3 else "FAIL",
                    "iv_one_devig": g4["status"],
                    "eligible_to_ship": bool(g1 and g2 and g3 and g4ok)}
    return out


def main():
    registered = check_plan()
    print(f"plan sha256 {registered['sha256'][:12]} registered {registered['registered_at']}")
    shadow = json.loads(SHADOW_FILE.read_text())
    now_inputs = input_hashes()
    inputs_same = now_inputs == shadow["inputs_sha256"]
    print(f"inputs identical to registration: {inputs_same}")

    base = load_frame()
    f, paths = attach_arms(base, "event")
    fq, paths_q = attach_arms(base, "quarter")
    for arm in SLOPE_OF:
        for snap in ("close", "open"):
            f[f"p_{arm}q_{snap}"] = fq[f"p_{arm}_{snap}"].to_numpy()
    dec = mc.decision_set(f).to_numpy()
    primary = f[dec & f["priced_close"].to_numpy()].reset_index(drop=True)
    if not primary[[f"p_{a}_close" for a in ARMS]].notna().all().all():
        raise AssertionError("an arm has no value on a primary fight")
    print(f"primary set: {len(primary):,} decision-set closing-priced fights, "
          f"{primary['event'].nunique()} events, {primary['year'].min()}-"
          f"{primary['year'].max()}; family {FAMILY}, alpha {ALPHA:.4f}")

    res = {"generated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "plan_sha256": registered["sha256"], "plan_registered_at": registered["registered_at"],
           "inputs_sha256": now_inputs, "inputs_identical_to_registration": inputs_same,
           "family": FAMILY, "alpha": ALPHA, "draws": DRAWS, "arms_described": ARM_NAMES,
           "shadow_ufc335": {k: shadow[k] for k in ("cutoff", "b_S", "b_SP", "fitted_on",
                                                     "date_range")}}
    res["primary"] = compare_arms(primary, "close", "PRIMARY (i) - decision set, closing line")

    # (ii) opening lines: same b, opening pair
    op = primary[primary["priced_open"]].reset_index(drop=True)
    res["gate_ii_opening"] = compare_arms(
        op, "open", "GATE (ii) - primary fights priced at the opening line "
        "(arm on the opening pair, b from closing lines)", decides=False)
    for arm in ARMS:
        m = res["gate_ii_opening"]["arms"][arm]["delta"]["log_loss"]["mean"]
        res["gate_ii_opening"]["arms"][arm]["passes"] = bool(m <= 0)
        print(f"  gate (ii) {arm}: mean {m:+.4f} -> {'PASS' if m <= 0 else 'FAIL'}")

    # (iii) parlays: b for every card date, fitted on earlier closing-priced fights
    card_dates = pd.to_datetime(pd.read_csv(HERE / "parlay_legs.csv.gz",
                                            usecols=["date"])["date"]).unique()
    pool = f[f["priced_close"]]
    b_cards = {arm: b_by_cutoff(pool["date"], pool[_pre_slope(arm)], pool["y"], card_dates)
               for arm in SLOPE_OF}
    res["gate_iii_parlays"], parlay_runs = parlay_gate(b_cards)

    # (iv) one de-vig rule
    res["gate_iv_devig"] = devig_gate()

    # secondaries, never a bar
    allp = f[f["priced_close"] & np.isfinite(f["b_S"]) & np.isfinite(f["b_SP"])].reset_index(
        drop=True)
    sec = {
        "all_priced_years": compare_arms(allp, "close", "SECONDARY - every closing-priced "
                                         "fight with a b", decides=False),
        "2020+": compare_arms(allp[allp["year"] >= 2020].reset_index(drop=True), "close",
                              "SECONDARY - 2020 onward", decides=False),
        "2023+": compare_arms(allp[allp["year"] >= 2023].reset_index(drop=True), "close",
                              "SECONDARY - 2023 onward", decides=False),
        "per_quarter_b_primary": compare_arms(primary, "close", "SECONDARY - per-quarter b "
                                              "(robustness), primary set", arms=("S", "SP"),
                                              decides=False, suffix="q"),
    }
    o25 = f[(f["year"] == 2025) & f["priced_open"] & ~f["priced_close"]].reset_index(drop=True)
    sec["2025_opening_only"] = compare_arms(o25, "open", "SECONDARY - 2025, opening line only",
                                            decides=False)
    sec["log_loss_by_year"] = {
        int(yr): {"n": int(len(g)),
                  **{c: float(mc.log_loss_rows(g["y"], g[f"p_{c}_close"]).mean())
                     for c in ("ship",) + ARMS}}
        for yr, g in allp.groupby("year")}
    y = primary["y"].to_numpy(float)
    sec["calibration_slope_primary"] = {
        c: calibration_slope(y, primary[f"p_{c}_close"], primary["event"])
        for c in ("ship",) + ARMS}
    sec["calibration_by_decile_primary"] = {
        c: mc.calibration_by_decile(y, primary[f"p_{c}_close"].to_numpy())
        for c in ("ship",) + ARMS}
    sec["b_first_event_of_year"] = year_firsts(paths)
    sec["b_first_quarter_of_year"] = year_firsts(paths_q)
    res["secondary"] = sec
    print("\n  log loss by year (closing-priced fights with a b): shipped / S / P / SP")
    for yr, v in sec["log_loss_by_year"].items():
        print(f"    {yr} n={v['n']:>4}  {v['ship']:.4f} / {v['S']:.4f} / {v['P']:.4f} / "
              f"{v['SP']:.4f}")
    print("\n  calibration slope on the primary set (y on logit p, with intercept):")
    for c, v in sec["calibration_slope_primary"].items():
        print(f"    {c:<5} {v['slope']:.3f} [{v['slope_low95']:.3f}, {v['slope_high95']:.3f}] "
              f"intercept {v['intercept']:+.3f}")
    print("  b (S / SP) at the first event of each year: " + "  ".join(
        f"{yr}:{v['b']:.3f}/{sec['b_first_event_of_year']['SP'][yr]['b']:.3f}"
        for yr, v in sec["b_first_event_of_year"]["S"].items()))

    res["verdict"] = verdicts(res)
    eligible = [a for a in ARMS if res["verdict"][a]["eligible_to_ship"]]
    res["eligible"] = eligible
    if eligible:
        best = min(eligible, key=lambda a: res["primary"]["arms"][a][a]["log_loss"])
        res["ship_arm"] = best
        res["summary"] = (f"ELIGIBLE: {', '.join(eligible)}; lowest primary log loss {best}. "
                          "Implemented behind one constant that ships OFF; nothing reaches "
                          "UFC 335.")
    else:
        res["ship_arm"] = None
        res["summary"] = ("NO ARM IS ELIGIBLE: the shipped blend is unchanged; "
                          "market_blend.py and the shipped path are not touched.")
    print("\nVERDICT")
    for arm, v in res["verdict"].items():
        print(f"  {arm:<3} (i) {v['i_primary']}  (ii) {v['ii_opening']}  "
              f"(iii) {v['iii_parlays']}  (iv) {v['iv_one_devig']}  -> "
              f"{'ELIGIBLE' if v['eligible_to_ship'] else 'not eligible'}")
    print(res["summary"])

    # POST HOC (added after the first run; never a bar): the noise in gate (iii)
    gated = res["gate_iii_parlays"]["gated_profiles"]
    res["post_hoc_parlay_noise"] = parlay_noise(parlay_runs, gated)
    print("\nPOST HOC (not a bar): pooled ROI difference, arm minus shipped, paired card "
          "bootstrap 95%; ticket log loss of the shown combined chance")
    for name in gated:
        cells = []
        for arm in ARMS:
            r = res["post_hoc_parlay_noise"]["roi_delta"][arm][name]
            cells.append("n/a" if r is None else
                         f"{arm} {r['mean']:+.3f} [{r['low95']:+.3f}, {r['high95']:+.3f}]")
        tl = res["post_hoc_parlay_noise"]["ticket_log_loss"]
        ll = " ".join("n/a" if tl[a][name] is None else f"{tl[a][name]['log_loss']:.4f}"
                      for a in ("shipped",) + ARMS)
        print(f"  {name:<22}" + "  ".join(cells) + f"   ticket ll ship/S/P/SP {ll}")

    # POST HOC (added after the first run; never a bar): against the market
    # alone. The plan tests the arms against the shipped blend only; this is
    # here so that nobody reads a pass as beating the market.
    mk = primary["mk_prop_close"].to_numpy(float)
    res["post_hoc_vs_market"] = {"note": "post hoc, never a bar; 95%, wider of event/fighter",
                                 "market_close": mc.metrics(y, mk)}
    print(f"\nPOST HOC (not a bar): against the closing market alone on the primary set "
          f"(market {res['post_hoc_vs_market']['market_close']['log_loss']:.4f})")
    for c in ("ship",) + ARMS:
        r = mc.compare(y, mk, primary[f"p_{c}_close"].to_numpy(float),
                       primary["event"].to_numpy(), red=primary["red_norm"].to_numpy(),
                       blue=primary["blue_norm"].to_numpy(), alpha=0.05, draws=DRAWS,
                       seed=SEED, label_base="market", label_cand=c)
        res["post_hoc_vs_market"][c] = r
        d = r["delta"]["log_loss"]
        print(f"  {c:<5} minus market {d['mean']:+.4f} [{d['low']:+.4f}, {d['high']:+.4f}]")
    res["plan"] = __doc__
    OUT.write_text(json.dumps(_nan_to_none(res), indent=1, allow_nan=False) + "\n")
    print(f"wrote {OUT}")
    return res


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--register":
        reg = check_plan()
        print(f"plan sha256 {reg['sha256']} registered {reg['registered_at']}")
        print(json.dumps(write_shadow(), indent=1))
    else:
        main()
