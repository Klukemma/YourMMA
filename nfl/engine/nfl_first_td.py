"""First touchdown: which side scored each game's first touchdown, read from
nflverse's play-by-play, and a chance of each side scoring it computed from
what is known before kickoff. Whether that chance is shown is decided by a
pre-registered test (experiments/first_td_test.py), never here.

    python nfl/engine/nfl_first_td.py            # this season
    python nfl/engine/nfl_first_td.py --full     # every season since 1999
    python nfl/engine/nfl_first_td.py 2024 2025  # those seasons

THE SOURCE. nflverse's play_by_play_{season}.csv.gz, the file nfl_approach
reads (~18 MB a season, 1999 on). Only the columns in NEED are read; a
season is read, reduced to one row a game and dropped before the next.

THE ROW. One per game, keyed game_id (season and week beside it):
  first_td_side   "home" or "away" - the schedule's sides, as games.csv
                  has them (a neutral-site game keeps its listed home) -
                  or "" when nobody scored a touchdown;
  first_td_team   that side's franchise code (nfl_data.franchise: OAK ->
                  LV, SD -> LAC, STL -> LA), "" when none;
  first_td_qtr    the quarter it came in (5 = overtime), "" when none.
The first touchdown is the first play in the game's play order
(order_sequence, else play_id) with touchdown == 1 and a td_team: offence,
defence or special teams alike, as a "first team to score a touchdown" bet
is settled. A two-point return is not a touchdown.

A GAME IS KEPT ONLY WHEN IT CHECKS OUT (`extract`):
  - it is over: it reached the 4th quarter and the last play's running
    score (total_home_score, total_away_score) is the final (home_score,
    away_score);
  - the first touchdown's side is the side whose running score first rose
    by 6 or more on one play (a game with no touchdown has no such play);
  - the touchdown's td_team is one of the game's two teams.
A game that fails is left out, with its reason in the sync's log; it is
read again at the next sync. On the first build (2026-12-23: 1999 through
2026 week 15, 7,497 games) every game checked out.

THE SNAPSHOT. nfl/data/first_td.csv.gz, one row per game (COLUMNS). A
season's rows are replaced only when its download reads and every game on
file for it is still there and checks out; otherwise the rows on file stay.
The file is written whole or not at all (nfl_approach._write_text).

THE MODEL. For a game with expected total T and expected home margin D
(the market's closing total and spread in the test; the live inputs of
whichever arm the test ships):
  home points  h = max((T + D) / 2, 1),  away points  a = max((T - D) / 2, 1)
  P(no TD)              = exp(-k * T), clipped to [0.0001, 0.5]
  P(home first | a TD)  = 1 / (1 + exp(-(a0 + a1 * log(h / a))))
  P(home) = (1 - P(no TD)) * P(home first | a TD), P(away) the rest.
k, a0 and a1 by maximum likelihood on the training games (`fit`, kind
"points"). If both teams scored touchdowns at steady rates in proportion to
their expected points, a0 = 0 and a1 = 1 exactly; the fit lets home field
and the opening possession bend it. The constant model (kind "constant"):
P(no TD) the training share of games with none, P(home first | a TD) the
training share of home firsts, the same for every game.
"""

import gzip
import io
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import nfl_data as nd
import nfl_approach as nap

PATH = nd.DATA / "first_td.csv.gz"
URL = nap.URL
FIRST_SEASON = nd.FIRST_SEASON
COLUMNS = ["game_id", "season", "week", "first_td_side", "first_td_team", "first_td_qtr"]
TEXT = {"game_id", "first_td_side", "first_td_team"}
INTS = {"season", "week", "first_td_qtr"}
SORT = ["season", "week", "game_id"]
TABLE = nap._Table(COLUMNS, TEXT, INTS, {}, SORT)
TEXT_IN = ["game_id", "home_team", "away_team", "td_team"]
NUMBER_IN = ["season", "week", "play_id", "order_sequence", "qtr", "touchdown", "total_home_score",
             "total_away_score", "home_score", "away_score"]
NEED = set(TEXT_IN) | set(NUMBER_IN)
REQUIRED = NEED - {"order_sequence"}
TD_POINTS = 6

# The model (THE MODEL above).
TRAIN_FROM = 2003          # nfl_model's first out-of-sample season: every arm trains on the same games
MIN_POINTS = 1.0
NONE_CLIP = (1e-4, 0.5)
KINDS = ("constant", "points")


# ---------------------------------------------------------------- the games

def _num(raw, name):
    if name in raw:
        return pd.to_numeric(raw[name], errors="coerce").astype(float)
    return pd.Series(np.nan, index=raw.index, dtype=float)


def _txt(raw, name):
    if name in raw:
        return raw[name].astype(object).where(raw[name].notna(), None)
    return pd.Series(None, index=raw.index, dtype=object)


def extract(raw):
    """A season's plays -> (rows, dropped): one row per game that checks out
    (COLUMNS, typed), and {game_id: reason} for each that does not."""
    f = pd.DataFrame({**{c: _num(raw, c) for c in NUMBER_IN}, **{c: _txt(raw, c) for c in TEXT_IN}},
                     index=raw.index)
    f["_order"] = f["order_sequence"].fillna(f["play_id"])
    f["_row"] = np.arange(len(f))
    f = f.sort_values(["game_id", "_order", "_row"], kind="mergesort").reset_index(drop=True)
    rows, dropped = [], {}
    for gid, g in f.groupby("game_id", sort=True):
        home, away = g["home_team"].iloc[0], g["away_team"].iloc[0]
        h = g["total_home_score"].ffill().fillna(0).to_numpy(float)
        a = g["total_away_score"].ffill().fillna(0).to_numpy(float)
        fh, fa = g["home_score"].iloc[-1], g["away_score"].iloc[-1]
        if not (g["qtr"].max() >= 4 and np.isfinite(fh) and np.isfinite(fa) and h[-1] == fh and a[-1] == fa):
            dropped[gid] = "not over, or the running score does not reach the final"
            continue
        up_h, up_a = np.diff(np.r_[0.0, h]), np.diff(np.r_[0.0, a])
        jumps = np.flatnonzero((up_h >= TD_POINTS) | (up_a >= TD_POINTS))
        jump_side = "" if not len(jumps) else ("home" if up_h[jumps[0]] >= TD_POINTS else "away")
        td = g[(g["touchdown"] == 1) & g["td_team"].notna()]
        side, team, qtr = "", "", None
        if len(td):
            first = td.iloc[0]
            if first["td_team"] == home:
                side = "home"
            elif first["td_team"] == away:
                side = "away"
            else:
                dropped[gid] = f"td_team {first['td_team']} is neither {home} nor {away}"
                continue
            team, qtr = nap.team_code(first["td_team"]), int(first["qtr"])
        if side != jump_side:
            dropped[gid] = f"first touchdown {side or 'none'}, first six-point jump {jump_side or 'none'}"
            continue
        rows.append({"game_id": gid, "season": int(g["season"].iloc[0]), "week": int(g["week"].iloc[0]),
                     "first_td_side": side, "first_td_team": team, "first_td_qtr": qtr})
    out = pd.DataFrame(rows, columns=COLUMNS)
    return out, dropped


def read_season(body):
    """One season's file -> the columns read. A cut or corrupt gzip raises."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", pd.errors.DtypeWarning)
            raw = pd.read_csv(io.BytesIO(body), compression="gzip", low_memory=True,
                              usecols=lambda c: c in NEED, dtype={c: str for c in TEXT_IN})
    except (EOFError, OSError, gzip.BadGzipFile, UnicodeDecodeError, pd.errors.ParserError) as err:
        raise nap.Incomplete(f"not a whole gzip csv ({type(err).__name__}: {str(err)[:80]})") from err
    missing = REQUIRED - set(raw.columns)
    if missing:
        raise nap.Incomplete(f"columns missing: {sorted(missing)}")
    return raw


def season_rows(body, season, on_file=()):
    """A season's body -> (rows, dropped), or Incomplete (keep the file):
    every game on file (`on_file`) must still check out."""
    raw = read_season(body)
    seasons = set(pd.to_numeric(raw["season"], errors="coerce").dropna().astype(int))
    if seasons and seasons != {season}:
        raise nap.Incomplete(f"file holds seasons {sorted(seasons)}")
    rows, dropped = extract(raw)
    if not len(rows):
        raise nap.Incomplete("no game checks out")
    lost = sorted(set(on_file) - set(rows["game_id"]))
    if lost:
        raise nap.Incomplete(f"{len(lost)} games on file do not check out in the download ({', '.join(lost[:4])}"
                             + (", ..." if len(lost) > 4 else "") + ")")
    return rows, dropped


def as_text(frame):
    return nap.as_text(frame, TABLE)


def write(frame, path=PATH):
    return nap._write_text(nap._sort_text(as_text(frame), TABLE), path, TABLE)


def load(path=PATH):
    """The rows, typed (first_td_side and first_td_team "" when no
    touchdown). Empty, with the columns, before the first sync."""
    path = Path(path)
    if not path.exists():
        return pd.DataFrame({c: pd.Series(dtype=object if c in TEXT else float) for c in COLUMNS})
    t = pd.read_csv(path, dtype={c: str for c in TEXT}, keep_default_na=False, na_values={"first_td_qtr": [""]})
    for c in ("season", "week"):
        t[c] = t[c].astype(int)
    t["first_td_qtr"] = pd.to_numeric(t["first_td_qtr"], errors="coerce")
    return t[COLUMNS].sort_values(SORT, kind="mergesort").reset_index(drop=True)


def sync(seasons=None, full=False, log=print, fetch=None, path=PATH, now=None):
    """Refresh the snapshot from nflverse's play-by-play, season by season
    (THE SNAPSHOT). `seasons` defaults to the current one; `full` means
    every season since 1999."""
    fetch = fetch or nap._fetch
    now = now if now is not None else nd.current_season()
    seasons = list(range(FIRST_SEASON, now + 1)) if full else list(seasons or [now])
    old = nap._read_text(path, TABLE)
    old_season = pd.to_numeric(old["season"], errors="coerce")
    merged, changed, kept = old, [], {}
    for season in seasons:
        on_file = old[old_season == season]
        try:
            rows, dropped = season_rows(fetch(URL.format(season=season)), season, set(on_file["game_id"]))
        except Exception as err:   # a missing, cut or short file: keep the rows on file
            kept[season] = str(err)[:200]
            log(f"   first TD {season}: kept {len(on_file):,} rows on file ({kept[season]})")
            continue
        for gid, why in sorted(dropped.items())[:5]:
            log(f"   first TD {season}: left out {gid} ({why})")
        fresh = nap._sort_text(as_text(rows), TABLE)
        if len(fresh) == len(on_file) and fresh.equals(nap._sort_text(on_file, TABLE).astype(object)):
            log(f"   first TD {season}: {len(fresh)} games, unchanged")
            continue
        merged = pd.concat([merged[pd.to_numeric(merged["season"], errors="coerce") != season], fresh],
                           ignore_index=True)
        changed.append(season)
        log(f"   first TD {season}: {len(fresh)} games ({len(dropped)} left out)")
    if changed:
        nap._write_text(nap._sort_text(merged, TABLE), path, TABLE)
    log(f"   first TD: {len(changed)} seasons rewritten, {len(kept)} kept on file")
    return {"seasons": seasons, "changed": changed, "kept": kept, "rows": len(merged), "written": bool(changed)}


# ---------------------------------------------------------------- the model

def implied(total, spread):
    """(home points, away points) from the expected total and the expected
    home margin, each at least MIN_POINTS."""
    t, d = np.asarray(total, float), np.asarray(spread, float)
    return np.maximum((t + d) / 2, MIN_POINTS), np.maximum((t - d) / 2, MIN_POINTS)


def _logit_fit(x, y, iters=100, tol=1e-12):
    """(a0, a1) of P(y = 1) = 1 / (1 + exp(-(a0 + a1 x))), maximum
    likelihood by Newton's method; x None fits the intercept alone (a1 = 0)."""
    y = np.asarray(y, float)
    X = np.ones((len(y), 1)) if x is None else np.column_stack([np.ones(len(y)), np.asarray(x, float)])
    beta = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(X @ beta)))
        step = np.linalg.solve((X * (p * (1 - p))[:, None]).T @ X, X.T @ (y - p))
        beta = beta + step
        if np.max(np.abs(step)) < tol:
            break
    return (float(beta[0]), 0.0) if x is None else (float(beta[0]), float(beta[1]))


def _none_rate_fit(total, none, lo=1e-4, hi=1.0):
    """k of P(no TD) = exp(-k T) by maximum likelihood: bisection on the
    score, which falls as k rises. With no game without a touchdown, hi."""
    T, y = np.asarray(total, float), np.asarray(none, float)

    def score(k):
        e = np.exp(-k * T)
        return float(np.sum(-y * T + (1 - y) * T * e / (1 - e)))

    if score(hi) >= 0:
        return hi
    if score(lo) <= 0:
        return lo
    for _ in range(200):
        mid = (lo + hi) / 2
        if score(mid) > 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


class FirstTd:
    """A fitted first-touchdown model (THE MODEL)."""

    def __init__(self, kind, params, games):
        self.kind, self.params, self.games = kind, dict(params), int(games)

    def predict(self, total, spread):
        """(home, away, none) chances, arrays, for expected totals and home
        margins (the constant model ignores both)."""
        t = np.atleast_1d(np.asarray(total, float))
        if self.kind == "constant":
            none = np.full(len(t), self.params["none"])
            home_td = np.full(len(t), self.params["home_share"])
        else:
            none = np.exp(-self.params["k"] * t)
            h, a = implied(t, np.atleast_1d(np.asarray(spread, float)))
            home_td = 1 / (1 + np.exp(-(self.params["a0"] + self.params["a1"] * np.log(h / a))))
        none = np.clip(none, *NONE_CLIP)
        return (1 - none) * home_td, (1 - none) * (1 - home_td), none

    def to_dict(self):
        return {"kind": self.kind, "params": self.params, "games": self.games}


def labelled(frame):
    """Rows whose first touchdown is on file ("" is a game with none)."""
    return frame["first_td_side"].isin(["home", "away", ""])


def fit(rows, kind, total="total_line", spread="spread_line"):
    """A FirstTd fitted on `rows` (first_td_side, and the two input columns
    for kind "points")."""
    side = rows["first_td_side"].to_numpy(object)
    none = side == ""
    td = ~none
    home = side == "home"
    if kind == "constant":
        return FirstTd(kind, {"none": float(none.mean()), "home_share": float(home[td].mean())}, len(rows))
    if kind != "points":
        raise ValueError(kind)
    t = rows[total].to_numpy(float)
    h, a = implied(t, rows[spread].to_numpy(float))
    a0, a1 = _logit_fit(np.log(h / a)[td], home[td])
    return FirstTd(kind, {"k": _none_rate_fit(t, none), "a0": a0, "a1": a1}, len(rows))


def walk_forward(frame, kind, total="total_line", spread="spread_line", start=2006, end=None,
                 train_from=TRAIN_FROM, usable=None):
    """Season S's (p_home, p_away, p_none) from a model fitted on the
    labelled, usable rows of seasons train_from to S - 1. `usable`: a
    boolean mask of rows with every arm's inputs (default: this arm's)."""
    end = end or int(frame["season"].max())
    if usable is None:
        usable = frame[total].notna() & (kind == "constant" or frame[spread].notna())
    usable = pd.Series(np.asarray(usable, bool), index=frame.index)
    out = pd.DataFrame(np.nan, index=frame.index, columns=["p_home", "p_away", "p_none"])
    models = {}
    for season in range(start, end + 1):
        test = (frame["season"] == season) & usable
        train = frame[labelled(frame) & usable & frame["season"].between(train_from, season - 1)]
        if not test.any() or not len(train):
            continue
        m = fit(train, kind, total, spread)
        ph, pa, pn = m.predict(frame.loc[test, total], frame.loc[test, spread])
        out.loc[test, "p_home"], out.loc[test, "p_away"], out.loc[test, "p_none"] = ph, pa, pn
        models[season] = m
    out.attrs["models"] = models
    return out


def log_loss(p_home, p_away, p_none, side):
    """Per-game log loss of the three chances against the side that scored
    first ("home", "away" or "" for none)."""
    side = np.asarray(side, object)
    p = np.where(side == "home", p_home, np.where(side == "away", p_away, p_none)).astype(float)
    return -np.log(np.clip(p, 1e-15, 1.0))



# ---------------------------------------------------------------- live (shipped by the test)

RESULT = Path(__file__).resolve().parent / "experiments" / "first_td_test.json"
# arm: (kind, the game's total key, its home-margin key in week.json, the
# test's training columns for the same two)
ARM_INPUTS = {"M": ("points", "market_total", "market_spread", "total_line", "spread_line"),
              "O": ("points", "model_total", "model_spread", "total_pred", "margin")}
BASIS = {"M": "the market's spread and total", "O": "our model's margin and total"}
TEST_INPUTS = ["spread_line", "total_line", "margin", "total_pred"]
NO_LINES = {"M": "no market spread and total on file for this game",
            "O": "no model margin and total for this game"}
NOT_ON_FILE = "the game's play-by-play is not on file yet"
NO_PICK = "no pick was logged before kickoff"


def load_result(path=RESULT):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else {}


class Live:
    """The shipped arm's model for one season: fitted as the test's
    walk-forward fits season S, on the first touchdowns of seasons
    TRAIN_FROM to S - 1 with every arm's inputs - the very object the
    test's season S used."""

    def __init__(self, arm, model, season):
        self.arm, self.model, self.season = arm, model, int(season)


def training_frame(frame, preds, path=PATH):
    """The test's table from a run's own feature frame and nfl_model
    walk-forward: closing lines, the model's total and margin, the side."""
    out = frame[["game_id", "season", "spread_line", "total_line"]].copy()
    out["margin"] = pd.to_numeric(preds["margin"], errors="coerce").astype(float)
    out["total_pred"] = pd.to_numeric(preds["total_pred"], errors="coerce").astype(float)
    side = load(path).set_index("game_id")["first_td_side"]
    out["first_td_side"] = out["game_id"].map(side).astype(object)
    return out


def live(frame, preds, season, result=None, path=PATH):
    """Live for `season`, or None when the test shipped no arm."""
    result = load_result() if result is None else result
    arm = (result.get("verdict") or {}).get("ship")
    if arm not in ARM_INPUTS:
        return None
    kind, _, _, total, spread = ARM_INPUTS[arm]
    t = training_frame(frame, preds, path)
    use = t[TEST_INPUTS].notna().all(axis=1) & labelled(t) & t["season"].between(TRAIN_FROM, season - 1)
    return Live(arm, fit(t[use], kind, total, spread), season)


def for_game(lv, game):
    """week.json's first_td for one game, from the game's own numbers (for
    a game to come, the run's; once it has started, those logged before
    kickoff). None when no arm shipped; the chances None, with the
    reason, when the game lacks the arm's two numbers."""
    if lv is None:
        return None
    _, total_key, spread_key, _, _ = ARM_INPUTS[lv.arm]
    total, spread = game.get(total_key), game.get(spread_key)
    base = {"arm": lv.arm, "basis": BASIS[lv.arm], "fitted_on": f"{TRAIN_FROM}-{lv.season - 1}"}
    if total is None or spread is None or not (np.isfinite(float(total)) and np.isfinite(float(spread))):
        return dict(base, home=None, away=None, none=None, likelier=None, reason=NO_LINES[lv.arm])
    ph, pa, pn = (float(x[0]) for x in lv.model.predict([float(total)], [float(spread)]))
    return dict(base, home=ph, away=pa, none=pn, likelier=game["home"] if ph >= pa else game["away"],
                total=float(total), spread=float(spread))


def sides(path=PATH):
    """{game_id: "home" | "away" | ""} for every game on file."""
    t = load(path)
    return dict(zip(t["game_id"], t["first_td_side"]))


def attach(game, lv, logged=None, on_file=None):
    """Set game["first_td"]: the logged one for a game under way or over
    (else computed from its logged lines), the run's for a game to come;
    a final game's is graded against the play-by-play on file."""
    started = game.get("status") != "upcoming"
    entry = (logged or {}).get("first_td") if started else None
    game["first_td"] = dict(entry) if entry else for_game(lv, game)
    if started and not logged and game["first_td"] is not None:
        game["first_td"].update(home=None, away=None, none=None, likelier=None, reason=NO_PICK)
    ft = game["first_td"]
    if ft is not None and game.get("status") == "final" and ft.get("home") is not None:
        side = (on_file or {}).get(game["game_id"])
        if side is None:
            ft.update(scored_first=None, scored_reason=NOT_ON_FILE)
        else:
            scored = {"home": game["home"], "away": game["away"]}.get(side)
            ft.update(scored_first=scored or "none", likelier_scored=scored == ft["likelier"])
    return game


def record(result=None):
    """week.json's "first_td": the test's verdict and the shipped arm's
    measured record, read from the result file - every number the app
    prints beside a chance."""
    r = load_result() if result is None else result
    if not r:
        return {"shipped": None, "reason": "the first-touchdown test has not run"}
    test = {"test": "nfl/engine/experiments/first_td_test.py", "registered": r.get("plan_registered_at"),
            "judged": r.get("judged"), "games": r.get("rows")}
    arm = (r.get("verdict") or {}).get("ship")
    if arm not in ARM_INPUTS:
        return dict(test, shipped=None, reason="the pre-registered test failed, so no chance is shown")
    res, cal = r["results"][arm], r["calibration"][arm]
    late = (r.get("season_2026_calibration") or {}).get(arm) or {}
    return dict(test, shipped=arm, basis=BASIS[arm],
                log_loss=res["log_loss"], log_loss_constant=r["log_loss"]["A"],
                interval=[res["pooled"]["lo"], res["pooled"]["hi"]],
                likelier=cal["likelier_overall"], likelier_bins=cal["likelier"], none=cal["none"],
                season_2026={"through": r.get("cut"), **(late.get("likelier_overall") or {})})


if __name__ == "__main__":
    full = "--full" in sys.argv
    picked = [int(a) for a in sys.argv[1:] if a.isdigit()] or None
    print("Syncing nflverse play-by-play -> first touchdowns" + (" (every season)" if full else ""))
    sync(seasons=picked, full=full)
