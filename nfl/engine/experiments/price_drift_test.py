"""C1-11: does the pick's price drift between our first price and kickoff?
(When to place the bet.) One pre-registered test, run once - when the games
are there.

PRE-REGISTERED PLAN - written 2026-12-23, before this file computed any
drift between a first price and a close.

  The question. When to bet is the one lever the owner controls for free.
  If the pick's price usually shortens through the week, betting early
  paid more; if it usually drifts out, waiting did. This needs no edge and
  no result of any game, only prices, so every game counts. It is not a
  closing-line-value claim (the pick is mostly the market's, so beating
  the close is not expected) and the prices are the books' consensus, not
  Stake's: Stake's lines broadly follow the market, so any sentence this
  test allows is marked est.

  What was seen before. The A1-03 first block (nfl_predict.first_numbers)
  and the F1-04 price ledger keep the first prices; no drift has been
  computed from them. In 2026 the pick backed the market favourite in 142
  of 143 games (A1-03's spec).

  The rows. One per NFL game (regular season and playoffs) of season 2026
  or later with
    a first price: the EARLIEST consensus moneyline on file for the game,
      from any of: the game's `first` block in prediction_history.json
      (A1-03: market_prob with its price_as_of), the F1-04 ledger
      (nfl/data/odds_history/<season>/*-lines.csv.gz, h2h rows: each side's
      median price across the books at the earliest seen_at), and the
      recovered cache versions (nfl/data/odds_history/recovered/lines.csv.gz:
      home_ml / away_ml) - each with the time it was seen;
    seen at least EARLY_H = 24 hours before kickoff (a game whose first
      price is later is left out and counted: it offers no early bet);
    a close: nflverse's closing moneylines (games.csv.gz home_moneyline /
      away_moneyline).
  Both prices lose their margin proportionally (C1-18 kept proportional).
  The SIDE is the logged pick - the first block's pick, else the last
  logged pick - and, for a game with no logged pick, the side the first
  price favours (a game level at the first price is left out).

  The measure. Per row, drift = the side's no-vig chance at the close
  minus at the first price (positive: the price shortened by kickoff, so
  placing early paid more). The mean drift over the rows, with a standard
  error clustered by week (season and week).

  The rule. The test runs once, the first time at least MIN_GAMES = 250
  rows exist (main() refuses with fewer, and says how many). If the mean
  drift's 95% interval (mean +/- 1.959964 SE) lies above zero, the app may
  say "the pick's price has usually shortened by kickoff: placing early
  paid more"; below zero, "the pick's price has usually drifted out by
  kickoff: waiting paid more"; otherwise "no drift shown: the pick's price
  moved both ways". Every number beside it is the result file's, marked
  est. Nothing here changes a pick or a ticket.

  Reported, never gating: the mean drift in decimal-price terms (first
  over close, less 1, on the side); the spread line's move on the side, in
  points; how far before kickoff the first prices were (median hours);
  the drift by how early the first price was (24-72 h, over 72 h); the
  rows by source; the games left out and why. Touchdown legs have no
  closing price on file, so their drift is not part of this test.

  Smallest detectable effect (G1-03). The drift's spread is the judged
  data, so it is not computed before the run; the run reports it beside
  the verdict. With 250 rows in about 16 weeks and a drift standard
  deviation s, the week-clustered SE is about s / sqrt(250) x sqrt(the
  design effect); at 80% power and a two-sided 0.05 the smallest
  detectable mean drift is about 2.80 s / sqrt(250) = 0.177 s unclustered.
  For s = 0.03 (three points of chance, a typical week's move) that is
  0.0053 - about half a point - before clustering. The kind "NFL price
  drift" has no past effects (scripts/registered/registry.json): no
  yardstick. A "no drift shown" smaller than that is not evidence that
  the price never drifts.

  One run; the result file is never overwritten. The plan's text is
  hashed into price_drift_test_plan.sha256 at registration (the inputs
  grow every week until the run, so the run records their hashes in the
  result instead), and main() refuses to run if the plan has moved.

POST-REGISTRATION NOTES - added after registration. Nothing above this line
changes: its sha256 is in price_drift_test_plan.sha256 and main() refuses
to run if it moves.

    python nfl/engine/experiments/price_drift_test.py --count      rows ready, no drift computed
    python nfl/engine/experiments/price_drift_test.py --register   hash the plan (once)
    python nfl/engine/experiments/price_drift_test.py              the test, once, at 250 rows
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
sys.path.insert(0, str(ROOT / "shared"))

PLAN_FILE = HERE / "price_drift_test_plan.sha256"
OUT = HERE / "price_drift_test.json"
PLAN_START, PLAN_END = "PRE-REGISTERED PLAN", "POST-REGISTRATION NOTES"
LOG = DATA / "prediction_history.json"
GAMES = DATA / "games.csv.gz"
LEDGER = DATA / "odds_history"
RECOVERED = LEDGER / "recovered" / "lines.csv.gz"
FIRST_SEASON = 2026
EARLY_H = 24
MIN_GAMES = 250
Z = 1.959964
MATCH_H = 36          # a price's commence_time within this many hours of nflverse's kickoff is that game's


def plan_text(doc=None):
    doc = __doc__ if doc is None else doc
    return doc[doc.index(PLAN_START):doc.index(PLAN_END)]


def plan_sha256(doc=None):
    return hashlib.sha256(plan_text(doc).encode()).hexdigest()


def check_plan(path=PLAN_FILE, register=False):
    current = plan_sha256()
    if path.exists():
        stored = json.loads(path.read_text())
        if stored["sha256"] != current:
            raise SystemExit(f"the pre-registered plan has changed since {stored['registered_at']}: "
                             f"{stored['sha256'][:12]} -> {current[:12]}")
        return stored
    if not register:
        raise SystemExit("not registered: run with --register first, commit and push the .sha256")
    stored = {"sha256": current, "registered_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
              "note": "sha256 of price_drift_test plan_text(), written before any drift was computed; the "
                      "inputs grow until the run, which records their hashes; main() refuses to run if the "
                      "plan moves"}
    path.write_text(json.dumps(stored, indent=1) + "\n")
    return stored


# ---------------------------------------------------------------- prices

def american_to_decimal(a):
    a = float(a)
    return 1.0 + (a / 100.0 if a > 0 else 100.0 / -a)


def no_vig_home(home_dec, away_dec):
    ih, ia = 1.0 / home_dec, 1.0 / away_dec
    return ih / (ih + ia)


def _utc(x):
    t = pd.Timestamp(x)
    return t.tz_convert("UTC").tz_localize(None) if t.tzinfo else t


def games_frame(path=GAMES):
    g = pd.read_csv(path)
    g = g[g["season"] >= FIRST_SEASON].copy()
    et = pd.to_datetime(g["gameday"] + " " + g["gametime"].fillna("13:00"))
    g["kickoff"] = et.dt.tz_localize("America/New_York").dt.tz_convert("UTC").dt.tz_localize(None)
    return g


def _match(g, home, away, commence):
    c = _utc(commence)
    m = g[(g["home_team"] == home) & (g["away_team"] == away)]
    m = m[(m["kickoff"] - c).abs() <= pd.Timedelta(hours=MATCH_H)]
    return m["game_id"].iloc[0] if len(m) else None


def first_prices(g, log, ledger_root=LEDGER, recovered=RECOVERED):
    """Every early price on file per game: {game_id: [(seen, home no-vig,
    home decimal, away decimal, source)]}."""
    out = {}

    def add(gid, seen, hd, ad, source):
        if gid is None or not (hd and ad) or hd <= 1 or ad <= 1:
            return
        out.setdefault(gid, []).append((_utc(seen), no_vig_home(hd, ad), hd, ad, source))

    for gid, p in (log.get("picks") or {}).items():
        f = p.get("first") or {}
        if f.get("market_prob") is not None and f.get("price_as_of"):
            fp = f.get("first_prices") or {}
            hd = american_to_decimal(fp["home_ml"]) if fp.get("home_ml") else None
            ad = american_to_decimal(fp["away_ml"]) if fp.get("away_ml") else None
            if hd and ad:
                add(gid, f["price_as_of"], hd, ad, "first block")
            else:
                out.setdefault(gid, []).append((_utc(f["price_as_of"]), float(f["market_prob"]), None, None,
                                                 "first block"))
    if Path(recovered).exists():
        r = pd.read_csv(recovered)
        for x in r.itertuples():
            if pd.notna(x.home_ml) and pd.notna(x.away_ml):
                add(_match(g, x.home, x.away, x.commence_time), x.seen_at, american_to_decimal(x.home_ml),
                    american_to_decimal(x.away_ml), "recovered")
    import odds_history as oh
    for season in sorted(g["season"].unique()):
        led = oh.season_frame(ledger_root, int(season), "lines")
        if not len(led):
            continue
        led = led[led["market"] == "h2h"]
        for (ev, seen), x in led.groupby(["event_id", "seen_at"]):
            h = x[x["side"] == "home"]["price"]
            a = x[x["side"] == "away"]["price"]
            if not len(h) or not len(a):
                continue
            gid = _match(g, x["home"].iloc[0], x["away"].iloc[0], x["commence_time"].iloc[0])
            add(gid, seen, american_to_decimal(float(np.median(h))), american_to_decimal(float(np.median(a))),
                "ledger")
    return out


def rows(with_close=True, games_path=GAMES, log_path=LOG, ledger_root=LEDGER, recovered=RECOVERED):
    """The plan's rows and the games left out with why. with_close=False
    (--count) never reads the closing moneylines' values beyond whether
    they exist, and computes no drift."""
    g = games_frame(games_path)
    log = json.loads(Path(log_path).read_text()) if Path(log_path).exists() else {"picks": {}}
    early = first_prices(g, log, ledger_root, recovered)
    picks = log.get("picks") or {}
    out, left = [], {}
    for x in g.itertuples():
        if x.game_id not in early:
            continue
        if pd.isna(x.home_moneyline) or pd.isna(x.away_moneyline):
            left["no close yet"] = left.get("no close yet", 0) + 1
            continue
        seen, home_q, hd, ad, source = min(early[x.game_id], key=lambda e: e[0])
        hours = (x.kickoff - seen).total_seconds() / 3600
        if hours < EARLY_H:
            left[f"first price under {EARLY_H} h before kickoff"] = left.get(
                f"first price under {EARLY_H} h before kickoff", 0) + 1
            continue
        p = picks.get(x.game_id) or {}
        side = (p.get("first") or {}).get("pick") or p.get("pick")
        side_from = "logged pick"
        if side not in (x.home_team, x.away_team):
            if home_q == 0.5:
                left["level at the first price, no logged pick"] = left.get(
                    "level at the first price, no logged pick", 0) + 1
                continue
            side, side_from = (x.home_team if home_q > 0.5 else x.away_team), "first price's favourite"
        r = {"game_id": x.game_id, "season": int(x.season), "week": int(x.week), "hours": hours, "source": source,
             "side": side, "side_from": side_from}
        if with_close:
            home = side == x.home_team
            close_q = no_vig_home(american_to_decimal(x.home_moneyline), american_to_decimal(x.away_moneyline))
            r["first_q"] = home_q if home else 1 - home_q
            r["close_q"] = close_q if home else 1 - close_q
            r["drift"] = r["close_q"] - r["first_q"]
            fd = (hd if home else ad) if hd else None
            cd = american_to_decimal(x.home_moneyline if home else x.away_moneyline)
            r["price_ratio"] = (fd / cd - 1) if fd else None
            if not pd.isna(x.spread_line):
                # nflverse spread_line: the home side's points (positive = home favoured)
                first_spread = (p.get("first") or {}).get("market_spread")
                if first_spread is not None:
                    move = float(x.spread_line) - float(first_spread)
                    r["spread_move"] = move if home else -move
        out.append(r)
    return pd.DataFrame(out), left


def clustered(d, groups):
    d = np.asarray(d, float)
    m = d.mean()
    s = pd.Series(d - m).groupby(np.asarray(groups)).sum().to_numpy()
    return float(m), float(math.sqrt((s ** 2).sum()) / len(d))


def word(lo, hi):
    if lo > 0:
        return "shortened"
    if hi < 0:
        return "drifted out"
    return "no drift shown"


def judge(r, left):
    mean, se = clustered(r["drift"], r["season"].astype(str) + "-" + r["week"].astype(str))
    lo, hi = mean - Z * se, mean + Z * se
    early = r["hours"] > 72
    sub = {}
    for name, k in (("24-72 h", ~early), ("over 72 h", early)):
        if k.sum():
            sub[name] = {"rows": int(k.sum()), "mean_drift": float(r.loc[k, "drift"].mean())}
    pr = r["price_ratio"].dropna()
    sm = r["spread_move"].dropna() if "spread_move" in r else pd.Series(dtype=float)
    return {"rows": int(len(r)), "weeks": int((r["season"].astype(str) + r["week"].astype(str)).nunique()),
            "mean_drift": mean, "se_week": se, "lo": lo, "hi": hi, "word": word(lo, hi),
            "sd_drift": float(r["drift"].std(ddof=1)), "share_shortened": float((r["drift"] > 0).mean()),
            "mean_price_ratio": float(pr.mean()) if len(pr) else None, "price_ratio_rows": int(len(pr)),
            "mean_spread_move": float(sm.mean()) if len(sm) else None, "spread_rows": int(len(sm)),
            "median_hours": float(r["hours"].median()), "by_hours": sub,
            "by_source": {k: int(v) for k, v in r["source"].value_counts().items()},
            "by_side_from": {k: int(v) for k, v in r["side_from"].value_counts().items()},
            "left_out": left}


# The app's words for each verdict (the numbers beside them are the result's).
WORDS = {"shortened": "The pick's price has usually shortened by kickoff: placing early paid more",
         "drifted out": "The pick's price has usually drifted out by kickoff: waiting paid more",
         "no drift shown": "No drift shown: the pick's price moved both ways between our first price and kickoff"}
NOT_STAKE = "est. - the books' consensus, not Stake's price; Stake's lines follow the market but are not it"


def _pts(x):
    return f"{x * 100:+.1f}"


def status(out=OUT, **paths):
    """What the app may say now, as data: the result's verdict and its
    sentence once the test has run, else how many rows are ready (counted,
    no drift computed) and that it waits for MIN_GAMES."""
    if Path(out).exists():
        r = json.loads(Path(out).read_text())["result"]
        text = (f"{WORDS[r['word']]} ({NOT_STAKE}). On the pick's side the no-vig chance moved "
                f"{_pts(r['mean_drift'])} points on average from our first price to the close "
                f"({_pts(r['lo'])} to {_pts(r['hi'])}, 95%), over {r['rows']} games; it shortened in "
                f"{r['share_shortened'] * 100:.0f}% of them.")
        return {"state": "run", "word": r["word"], "rows": r["rows"], "needed": MIN_GAMES, "text": text}
    try:
        n = int(len(rows(with_close=False, **paths)[0]))
    except Exception as e:      # a count that fails says why, never 0
        return {"state": "waiting", "rows": None, "needed": MIN_GAMES,
                "text": f"When to place the bet: not measured yet - the games could not be counted "
                        f"({type(e).__name__})."}
    return {"state": "waiting", "rows": n, "needed": MIN_GAMES,
            "text": f"When to place the bet: not measured yet - {n} of the {MIN_GAMES} games the pre-registered "
                    "check needs have an early price and a close. Until then the app says nothing about "
                    "betting early or late."}


def _hashes():
    files = [GAMES, LOG, RECOVERED] + sorted(LEDGER.glob("*/*-lines.csv.gz"))
    return {str(Path(f).relative_to(ROOT)): hashlib.sha256(Path(f).read_bytes()).hexdigest()
            for f in files if Path(f).exists()}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", action="store_true", help="rows ready (no drift computed)")
    ap.add_argument("--register", action="store_true", help="hash the plan (once, before any drift)")
    a = ap.parse_args(argv)
    if a.count:
        r, left = rows(with_close=False)
        print(json.dumps({"rows": int(len(r)), "needed": MIN_GAMES, "left_out": left,
                          "by_source": r["source"].value_counts().to_dict() if len(r) else {}}, indent=1))
        return
    if a.register:
        print(json.dumps(check_plan(register=True), indent=1))
        return
    stored = check_plan()
    if OUT.exists():
        raise SystemExit(f"{OUT.name} exists: this test runs once")
    r, left = rows(with_close=False)
    if len(r) < MIN_GAMES:
        raise SystemExit(f"{len(r)} rows of the {MIN_GAMES} the plan needs: not run")
    r, left = rows()
    result = {"generated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "z": Z,
              "result": judge(r, left), "plan_sha256": stored["sha256"],
              "plan_registered_at": stored["registered_at"], "inputs": _hashes(), "plan": plan_text()}
    OUT.write_text(json.dumps(result, indent=1, default=float) + "\n")
    print(json.dumps({k: v for k, v in result["result"].items() if k not in ("by_hours",)}, default=float))


if __name__ == "__main__":
    main()
