"""D1-01: does the UFC line move toward the model between Monday and fight
day? One pre-registered FORWARD test, run once when its horizon is reached.

PRE-REGISTERED PLAN - written 2026-12-23, before any price it judges exists:
the early-week snapshot it needs is built in the same change (engine/
early_odds.py) and is switched off until the owner turns it on.

  The question. Against the closing line the model shows nothing: its side
  wins 41.7% where the market says 42.6% (experiments/edge_side.json). A
  different question is whether its DISAGREEMENT with an early price is
  information the market only takes in later - whether the line, between
  Monday and fight day, moves the way the model disagreed with Monday's
  price. If it does, "bet early when the model disagrees" becomes a strategy
  worth its own registered test. If not, the README says the model's
  disagreement is not information the market later absorbs.

  What was seen before. On Kaggle's opening lines (opening_odds.csv, one
  upstream source) against its closing lines (odds.csv, another), the line
  moved toward the model on 52.8% of 4,664 fights. Two sources, already
  seen: none of it counts here. Only prices kept by this project's own
  ledger after this plan's registration are judged.

  The prices. engine/data/odds_history/<season>/<day>-lines.csv.gz, the
  ledger every paid UFC answer is appended to (F1-04): one row per book and
  side (market h2h), with the time it was seen (seen_at) and the bout's
  commence_time. A bout is one event_id. Only rows seen after this plan's
  registered_at are read. For one bout:
    EARLY      the earliest seen_at between 48 hours and 9 days before its
               commence_time (Monday's run is about 5 days out);
    FIGHT DAY  the latest seen_at before its commence_time and within 12
               hours of it (the dispatcher's fight-day run).
    A book's chance of the home side at a snapshot is market_blend.devig of
    its home and away prices. The snapshot's chance q is the mean over the
    books that are not odds_provider.SHARP_BOOKS (by title: Pinnacle,
    Betfair) and quoted both sides at BOTH snapshots - one fixed set of US
    books per bout, so a change in which books answered cannot move it. A
    bout with no such book is not judged.

  The model. engine/data/prediction_history.json: for the bout (its two
  fighters, matched to the feed's home and away as odds_cache.find matches
  names, the event date within a day of the commence date), the FIRST
  logged pick whose timestamp is before the fight-day snapshot's seen_at.
  m = that pick's win_prob_model (the model alone, before any market),
  turned into the home side's chance. A bout with no such pick is not
  judged. Caveat stated now: the first pick may be logged after Monday's
  snapshot; the model's inputs are the archive's results, synced on Monday
  before the early fetch, and fight-week news never moves the model
  (predict_card's intel is shown, not applied), so its chance is the one it
  would have given on Monday except for a midweek re-sync of statistics.

  The measure. For each judged bout:
    d    = logit(m) - logit(q_early)         the model's disagreement
    move = logit(q_fight_day) - logit(q_early)
  Ordinary least squares of move on d with an intercept. The slope's
  standard error is clustered by card (the commence date of the card's
  first bout in the ledger: bouts of one card share news and money), CR1:
  sqrt(G / (G - 1)) times the sandwich.

  The horizon. The test runs once, on the first day 800 bouts are judged
  (counted with no move or slope computed: the count reads only which bouts
  have both snapshots and a pick). About 1.5 to 2 years at the rate cards
  are priced today. Never earlier, and never again.

  The rule. One-sided: PASS if slope / SE > 1.644854 (alpha 0.05).
    PASS  earns a registered test of giving the model more weight on early
          prices. Nothing shown changes by this test alone.
    FAIL  the README records: the model's disagreement with the early
          price is not information the market later absorbs (at this
          test's power).

  Secondary, reported and never a reason to pass: the share of bouts whose
  move has the sign of d (|d| > 0); the slope with Pinnacle's own chance in
  place of q at both snapshots on the bouts Pinnacle priced at both (if
  D1-04 was switched on); the slope on main-card bouts (the card's first
  five in the pick log's order) and the rest; the mean |move|.

  Smallest detectable effect (G1-03: from --dry-run, which reads no ledger
  price - there is none yet. It uses Kaggle's already-seen open and close
  on 2018+ priced fights and the walk-forward model (model_compare's
  shipped recipe) only for the spread of d and of the move and for the
  clustering's design effect; no slope is computed):
    on 800 bouts the test sees, 80% of the time, a correlation between d
    and the move of 0.084 (one-sided alpha 0.05; design effect 0.91, from
    2,239 historical fights on 248 cards). In the historical spread that is
    a slope of 0.058 (SD of d 0.586, of the move 0.405): the line making up
    5.8% of the model's disagreement by fight day. Monday to fight day is a
    shorter span than Kaggle's open to close, so the live move will likely
    be smaller and the detectable slope smaller with it; the correlation
    does not depend on that. The historical 52.8% sign agreement
    corresponds to a correlation of about 0.09 - this test is sized to see
    an effect that size and not much smaller. A fail is not evidence that a
    smaller one is absent. The kind "UFC line move toward the model" has no
    past effects in scripts/registered/registry.json: no yardstick to
    compare with.

  One run; the result file is never overwritten. The plan's text is hashed
  into line_move_test_plan.sha256 at registration (there are no input files
  yet: the ledger rows judged are those seen after registration), and the
  runner refuses to run if the plan has moved, if the result exists, or
  before the horizon.

POST-REGISTRATION NOTES - added after registration. Nothing above this line
changes: its sha256 is in line_move_test_plan.sha256 and main() refuses to
run if it moves.

    python engine/experiments/line_move_test.py [--dry-run | --register | --count]
"""
import argparse
import hashlib
import json
import math
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ENGINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENGINE))
sys.path.insert(0, str(ENGINE.parent / "shared"))

import market_blend  # noqa: E402
import odds_cache  # noqa: E402
import odds_provider  # noqa: E402

PLAN_FILE = Path(__file__).with_name("line_move_test_plan.sha256")
OUT = Path(__file__).with_suffix(".json")
PLAN_START, PLAN_END = "PRE-REGISTERED PLAN", "POST-REGISTRATION NOTES"
HISTORY = ENGINE / "data" / "odds_history"
PICKS = ENGINE / "data" / "prediction_history.json"
HORIZON = 800
EARLY = (timedelta(hours=48), timedelta(days=9))
FIGHT_DAY = timedelta(hours=12)
Z_ONE_SIDED = 1.644854
POWER_Z = 0.841621
SHARP_TITLES = ("pinnacle", "betfair")


def plan_text(doc=None):
    doc = __doc__ if doc is None else doc
    return doc[doc.index(PLAN_START):doc.index(PLAN_END)]


def plan_sha256(doc=None):
    return hashlib.sha256(plan_text(doc).encode()).hexdigest()


def check_plan(path=None, register=False):
    path = Path(path or PLAN_FILE)
    current = plan_sha256()
    if path.exists():
        stored = json.loads(path.read_text())
        if stored["sha256"] != current:
            raise SystemExit(f"the pre-registered plan has changed since {stored['registered_at']}: "
                             f"{stored['sha256'][:12]} -> {current[:12]}")
        return stored
    if not register:
        raise SystemExit("not registered: run with --register first, commit and push the .sha256")
    stored = {"sha256": current, "inputs": {},
              "registered_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
              "note": "sha256 of line_move_test plan_text(), written before any judged price existed; "
                      "the judged prices are the ledger rows seen after registered_at"}
    path.write_text(json.dumps(stored, indent=1) + "\n")
    return stored


def _logit(p):
    p = min(max(float(p), 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def _utc(s):
    return odds_cache._utc(s)


def _is_sharp(title):
    t = str(title or "").strip().lower()
    return any(t.startswith(k) for k in SHARP_TITLES) or odds_provider.is_sharp(t)


# ---------------------------------------------------------------- snapshots

def ledger(root=HISTORY, since=None):
    """Every h2h ledger row (all seasons), seen after `since`."""
    files = sorted(Path(root).glob("*/*-lines.csv.gz"))
    if not files:
        return pd.DataFrame(columns=["seen_at", "event_id", "commence_time", "home", "away", "book",
                                     "market", "side", "point", "price"])
    t = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    t = t[t["market"] == "h2h"]
    if since:
        t = t[t["seen_at"] > since]
    return t


def _book_chances(rows):
    """{book: home chance} at one fetch, books that quoted both sides."""
    out = {}
    for book, g in rows.groupby("book"):
        price = dict(zip(g["side"], g["price"]))
        if "home" in price and "away" in price:
            q = market_blend.devig(float(price["home"]), float(price["away"]))
            if q is not None:
                out[book] = q
    return out


def snapshots(rows):
    """One record per bout with both snapshots: event_id, home, away,
    commence, early_at, fight_at, q_early, q_fight (common non-sharp books),
    books, and Pinnacle's q at both when it priced both."""
    out = []
    for eid, g in rows.groupby("event_id"):
        commence = _utc(g["commence_time"].iloc[-1])
        times = sorted(set(g["seen_at"]))
        early = [t for t in times if EARLY[0] <= commence - _utc(t) <= EARLY[1]]
        late = [t for t in times if timedelta(0) < commence - _utc(t) <= FIGHT_DAY]
        if not early or not late:
            continue
        e_at, f_at = early[0], late[-1]
        e = _book_chances(g[g["seen_at"] == e_at])
        f = _book_chances(g[g["seen_at"] == f_at])
        common = sorted(b for b in set(e) & set(f) if not _is_sharp(b))
        if not common:
            continue
        pin = [b for b in set(e) & set(f) if str(b).strip().lower().startswith("pinnacle")]
        out.append({"event_id": eid, "home": g["home"].iloc[-1], "away": g["away"].iloc[-1],
                    "commence": commence, "early_at": e_at, "fight_at": f_at,
                    "q_early": float(np.mean([e[b] for b in common])),
                    "q_fight": float(np.mean([f[b] for b in common])), "books": len(common),
                    "pin_early": e[pin[0]] if pin else None, "pin_fight": f[pin[0]] if pin else None})
    return out


# ---------------------------------------------------------------- the model

def first_picks(path=PICKS):
    rows = json.loads(Path(path).read_text()).get("predictions") or []
    return sorted(rows, key=lambda r: str(r.get("timestamp") or ""))


def _same(a, b):
    return odds_cache._core(a) == odds_cache._core(b) or \
        odds_cache._initial_and_surname(a) == odds_cache._initial_and_surname(b)


def model_home(snap, picks):
    """(home chance by the model alone, card order key) from the first pick
    logged for the bout before the fight-day snapshot, or None."""
    day = snap["commence"].date()
    for i, p in enumerate(picks):
        try:
            when = datetime.strptime(str(p.get("event_date"))[:10], "%Y-%m-%d").date()
        except ValueError:
            continue
        if abs((when - day).days) > 1 or p.get("win_prob_model") is None:
            continue
        red, blue = p.get("red_corner") or "", p.get("blue_corner") or ""
        if not ((_same(red, snap["home"]) and _same(blue, snap["away"]))
                or (_same(red, snap["away"]) and _same(blue, snap["home"]))):
            continue
        stamp = str(p.get("timestamp") or "")
        try:
            logged = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
        except ValueError:
            continue
        logged = logged if logged.tzinfo else logged.replace(tzinfo=timezone.utc)
        if logged >= _utc(snap["fight_at"]):
            continue
        m = float(p["win_prob_model"])           # the predicted winner's chance
        winner = p.get("predicted_winner") or ""
        return m if _same(winner, snap["home"]) else 1.0 - m
    return None


def judged(rows, picks):
    out = []
    for s in snapshots(rows):
        m = model_home(s, picks)
        if m is None:
            continue
        out.append({**s, "m": m, "d": _logit(m) - _logit(s["q_early"]),
                    "move": _logit(s["q_fight"]) - _logit(s["q_early"]),
                    "card": s["commence"].date().isoformat()})
    t = pd.DataFrame(out)
    if len(t):
        # A card is the bouts within a day of its first bout in the ledger.
        first = {}
        for c in sorted(t["card"]):
            day = datetime.strptime(c, "%Y-%m-%d").date()
            prev = [k for k in first if abs((day - k).days) <= 1]
            first[day] = first[prev[0]] if prev else day
        t["card"] = [first[datetime.strptime(c, "%Y-%m-%d").date()].isoformat() for c in t["card"]]
    return t


# ---------------------------------------------------------------- the slope

def clustered_slope(x, y, groups):
    """(slope, CR1 standard error, clusters) of OLS y ~ 1 + x."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    X = np.column_stack([np.ones_like(x), x])
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    u = y - X @ beta
    meat = np.zeros((2, 2))
    groups = np.asarray(groups)
    labels = np.unique(groups)
    for g in labels:
        s = X[groups == g].T @ u[groups == g]
        meat += np.outer(s, s)
    G = len(labels)
    V = XtX_inv @ meat @ XtX_inv * (G / (G - 1) if G > 1 else float("nan"))
    return float(beta[1]), float(math.sqrt(V[1, 1])), G


def judge(t):
    slope, se, G = clustered_slope(t["d"], t["move"], t["card"])
    out = {"bouts": int(len(t)), "cards": int(G), "slope": slope, "se": se, "z": slope / se,
           "pass": bool(slope / se > Z_ONE_SIDED)}
    nz = t[t["d"] != 0]
    out["sign_agreement"] = float((np.sign(nz["d"]) == np.sign(nz["move"])).mean()) if len(nz) else None
    out["mean_abs_move"] = float(t["move"].abs().mean())
    pin = t.dropna(subset=["pin_early", "pin_fight"])
    if len(pin) > 10:
        d = [(_logit(m) - _logit(a)) for m, a in zip(pin["m"], pin["pin_early"])]
        mv = [(_logit(b) - _logit(a)) for a, b in zip(pin["pin_early"], pin["pin_fight"])]
        s, e, g = clustered_slope(d, mv, pin["card"])
        out["pinnacle"] = {"bouts": int(len(pin)), "slope": s, "se": e}
    return out


# ---------------------------------------------------------------- power

def dry_run(n=HORIZON):
    """The plan's smallest detectable effect: historical spreads only."""
    from experiments import model_compare as mc
    frame = mc.predictions(verbose=False)
    frame = frame[frame["year"] >= 2018].copy()
    close = frame["p_market"].to_numpy()
    opens = mc.market_probabilities(frame, mc.load_prices(ENGINE / "data" / "opening_odds.csv",
                                                          columns=("open_a", "open_b")))
    keep = np.isfinite(close) & np.isfinite(opens)
    f = frame[keep]
    lo = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))   # noqa: E731
    d = lo(f["p_model"].to_numpy()) - lo(opens[keep])
    move = lo(close[keep]) - lo(opens[keep])
    score = (d - d.mean()) * (move - move.mean())
    by = pd.Series(score - score.mean()).groupby(f["event"].to_numpy()).sum()
    naive = score.std(ddof=1) * math.sqrt(len(score))
    deff = float((by ** 2).sum() / naive ** 2)
    r = (Z_ONE_SIDED + POWER_Z) * math.sqrt(deff / n)
    return {"historical_fights": int(len(d)), "events": int(f["event"].nunique()),
            "sd_d": float(d.std(ddof=1)), "sd_move": float(move.std(ddof=1)), "design_effect": deff,
            "horizon": n, "smallest_detectable_correlation": r,
            "smallest_detectable_slope": r * float(move.std(ddof=1)) / float(d.std(ddof=1))}


def count(since, root=HISTORY, picks_path=PICKS):
    """How many bouts are judged so far - which bouts have both snapshots
    and a pick; no move or slope is computed."""
    rows = ledger(root, since)
    if not len(rows) or not Path(picks_path).exists():
        return 0
    picks = first_picks(picks_path)
    return sum(1 for s in snapshots(rows) if model_home(s, picks) is not None)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="the power estimate; reads no ledger price")
    ap.add_argument("--register", action="store_true", help="hash the plan (once, before any judged price)")
    ap.add_argument("--count", action="store_true", help="bouts judged so far (no outcome computed)")
    a = ap.parse_args(argv)
    if a.register:
        print(json.dumps(check_plan(register=True), indent=1))
        return 0
    if a.dry_run:
        print(json.dumps(dry_run(), indent=1))
        return 0
    stored = check_plan()
    n = count(stored["registered_at"])
    if a.count:
        print(f"{n} of {HORIZON} bouts judged so far")
        return 0
    if OUT.exists():
        raise SystemExit(f"{OUT.name} exists: this test runs once")
    if n < HORIZON:
        raise SystemExit(f"{n} of {HORIZON} bouts judged: the horizon is not reached")
    t = judged(ledger(HISTORY, stored["registered_at"]), first_picks(PICKS))
    result = {"generated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
              "plan_sha256": stored["sha256"], "plan_registered_at": stored["registered_at"]}
    result.update(judge(t))
    result["verdict"] = "PASS" if result["pass"] else "FAIL"
    result["plan"] = plan_text()
    OUT.write_text(json.dumps(result, indent=1, default=float) + "\n")
    print(result["verdict"], round(result["slope"], 4), round(result["se"], 4))
    return 0


if __name__ == "__main__":
    sys.exit(main())
