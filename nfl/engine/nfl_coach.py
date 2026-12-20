"""The coach's goal-line habits against this defence: the touchdown model's
coach features (COACH_FEATURES), shipped by experiments/redzone_td_test.py
(pre-registered, run once on 2026-12-20: -0.00035 log loss per player-game
pooled over 2020-2026, -0.00050 in 2026 alone, both against the model
without them).

The code is experiments/coach_td.py's, cut to what COACH_FEATURES read; that
file keeps the measurement, the parameter grid and the point-in-time
scramble test. tests/test_nfl_coach.py requires the two to give the same
features on every row of the snapshot.

THE STATE. One pass over the schedule in kickoff order, the engine's rule
(nfl_features.build_with_state):

  coach (own)     keyed by his name (nfl_approach.coach_names applied): the
                  offence rows of every game he was head coach, for any team;
  defence (own)   keyed by the franchise: the same rows from the defence's
                  side (what it allowed);
  league (SHARED) the same sums over every team-game, folded only once its
                  kickoff + nfl_features.FINAL_AFTER is at or before the
                  reading game's kickoff.

Each keeps exponentially weighted sums (numerator, denominator) per rate -
half-life in its own games, an offseason keep - and reads value = (num + k x
league) / (den + k), k = prior_games x the league's mean denominator per
team-game. A coach with no game on file reads the league. The rates per
team-game: rushing TDs / offensive TDs (the split), red-zone and goal-to-go
run rates, red-zone trips and conversions, TDs per drive, drives, EPA per
run and per dropback, pace, and each position's share of the team's rushing
and receiving TDs (box score) and red-zone carries and targets
(approach_players).

THE MATCHUP. For a rate, logit(expected) = logit(coach) + logit(defence
allowed) - logit(league); for an additive one, coach + defence - league.

THE FEATURES (T = the team's implied points / 7; s = the matchup's
expected rushing share of its TDs):
  xtd_e, log_xtd_e      T x (s x carry share + (1 - s) x target share) -
                        nfl_td's xtd with s in place of its fixed 0.34 -
                        and its log;
  log_xtd_e_rush, log_xtd_e_rec   the two halves, logged;
  rush_lift, rec_lift   log(the matchup's expected share of the team's
                        rushing / receiving TDs that go to the player's
                        position / the league's);
  rz_car_lift, rz_tgt_lift        the same for red-zone carries and targets.

POINT IN TIME. A game's team row is read before the game is folded in, and
a game is folded only once the schedule calls it played; the league waits
for FINAL_AFTER. Upcoming games get a row too - what the live list reads.
"""

import math
from collections import deque
from dataclasses import dataclass

import numpy as np
import pandas as pd

import nfl_approach as na
import nfl_features as nf

POS = ("QB", "RB", "FB", "WR", "TE")     # nfl_data.OFFENSE_POSITIONS


@dataclass(frozen=True)
class CoachParams:
    half_life: float = 16.0        # in the entity's own games (chosen on DEV 2014-2019)
    offseason_keep: float = 0.9    # share of the weight carried into a new season
    prior_games: float = 16.0      # k, in games' worth of the league's mean count
    league_half_life: float = 544.0   # team-games (about one season)


CHOSEN = CoachParams()

LOGIT_RATES = ["rz_rush", "gtg_rush", "td_rush", "rz_trip", "rz_conv", "td_drive"]
ADDITIVE = ["drives", "rush_epa", "pass_epa", "pace"]
SPLITS = ("rush_td", "rec_td", "rz_car", "rz_tgt")
SPLIT_RATES = [f"{s}_{p}" for s in SPLITS for p in POS]
RATES = LOGIT_RATES + ADDITIVE + SPLIT_RATES
IDX = {r: i for i, r in enumerate(RATES)}
LOGIT_SET = set(LOGIT_RATES) | set(SPLIT_RATES)
# What a league with no game yet reads (1999 week 1 only).
DEFAULTS = {"rz_rush": 0.45, "gtg_rush": 0.55, "td_rush": 0.37, "rz_trip": 0.29, "rz_conv": 0.54,
            "td_drive": 0.21, "drives": 11.2, "rush_epa": -0.1, "pass_epa": 0.0, "pace": 31.7}
DEFAULT_SPLIT = {"rush_td": {"QB": 0.12, "RB": 0.82, "FB": 0.03, "WR": 0.02, "TE": 0.01},
                 "rec_td": {"QB": 0.0, "RB": 0.10, "FB": 0.02, "WR": 0.62, "TE": 0.26},
                 "rz_car": {"QB": 0.12, "RB": 0.82, "FB": 0.03, "WR": 0.02, "TE": 0.01},
                 "rz_tgt": {"QB": 0.0, "RB": 0.14, "FB": 0.02, "WR": 0.52, "TE": 0.32}}
EPS = 1e-4
POINTS_PER_TD = 7.0                  # nfl_td.POINTS_PER_TD

TEAM_COLUMNS = ["game_id", "team"] + [f"e_{r}" for r in RATES] + [f"L_{r}" for r in RATES]
LIFTS = ["rush_lift", "rec_lift", "rz_car_lift", "rz_tgt_lift"]
COACH_FEATURES = ["xtd_e", "log_xtd_e", "log_xtd_e_rush", "log_xtd_e_rec"] + LIFTS


def _logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def team_game_vectors(approach, lines, players):
    """{(game_id, team): (num, den)} - the RATES of one offence in one game.
    `lines` is nfl_td.player_lines(); `players` is approach_players with a
    `position` column (player_positions())."""
    a = approach
    n = len(a)
    num = np.zeros((n, len(RATES)))
    den = np.zeros((n, len(RATES)))
    f = lambda c: a[c].fillna(0).to_numpy(float)   # noqa: E731

    def put(rate, x, d):
        num[:, IDX[rate]], den[:, IDX[rate]] = x, d

    rz, gtg = f("rz_plays"), f("gtg_plays")
    put("rz_rush", f("rz_rush_rate") * rz, rz)
    put("gtg_rush", f("gtg_rush_rate") * gtg, gtg)
    tds = f("rush_td") + f("pass_td")
    put("td_rush", f("rush_td"), tds)
    put("rz_trip", f("rz_drives"), f("drives"))
    put("rz_conv", f("rz_td_drives"), f("rz_drives"))
    put("td_drive", tds, f("drives"))
    put("drives", f("drives"), np.ones(n))
    put("rush_epa", f("rush_epa_play") * f("rush_plays") * a["rush_epa_play"].notna(),
        f("rush_plays") * a["rush_epa_play"].notna())
    put("pass_epa", f("pass_epa_play") * f("pass_plays") * a["pass_epa_play"].notna(),
        f("pass_plays") * a["pass_epa_play"].notna())
    put("pace", f("pace_sec") * f("pace_snaps") * a["pace_sec"].notna(),
        f("pace_snaps") * a["pace_sec"].notna())

    key = pd.MultiIndex.from_frame(a[["game_id", "team"]])
    bl = lines[lines["position"].isin(POS) & lines["team"].notna()]
    box = bl.groupby(["game_id", "team", "position"])[["rushing_tds", "receiving_tds"]].sum()
    for stat, col in (("rush_td", "rushing_tds"), ("rec_td", "receiving_tds")):
        wide = box[col].unstack("position").reindex(columns=list(POS)).fillna(0.0)
        wide = wide.reindex(key).fillna(0.0).to_numpy(float)
        total = wide.sum(axis=1)
        for j, p in enumerate(POS):
            put(f"{stat}_{p}", wide[:, j], total)
    pl = players[players["position"].isin(POS)]
    rzp = pl.groupby(["game_id", "team", "position"])[["rz_carries", "rz_targets"]].sum()
    for stat, col in (("rz_car", "rz_carries"), ("rz_tgt", "rz_targets")):
        wide = rzp[col].unstack("position").reindex(columns=list(POS)).fillna(0.0)
        wide = wide.reindex(key).fillna(0.0).to_numpy(float)
        total = wide.sum(axis=1)
        for j, p in enumerate(POS):
            put(f"{stat}_{p}", wide[:, j], total)
    return {k: (num[i], den[i]) for i, k in enumerate(zip(a["game_id"], a["team"]))}


def player_positions(players, lines):
    """approach_players with each row's position: his listing in the game's
    line (nfl_td.player_lines), else his most common listing, else None."""
    game_pos = lines.dropna(subset=["position"]).drop_duplicates(["game_id", "gsis_id"]).set_index(
        ["game_id", "gsis_id"])["position"]
    usual = lines.dropna(subset=["position"]).groupby("gsis_id")["position"].agg(
        lambda s: s.value_counts().index[0])
    out = players.copy()
    idx = pd.MultiIndex.from_frame(out[["game_id", "player_id"]])
    out["position"] = game_pos.reindex(idx).to_numpy()
    miss = out["position"].isna()
    out.loc[miss, "position"] = out.loc[miss, "player_id"].map(usual)
    return out


def load_inputs(lines):
    """(approach, approach_players with positions) of the snapshot on file."""
    return na.load_approach(), player_positions(na.load_players(), lines)


class _Sums:
    """Exponentially weighted (numerator, denominator) per rate, in the
    entity's own games, cut to `keep` at a new season."""

    __slots__ = ("num", "den", "games", "season")

    def __init__(self):
        self.num = np.zeros(len(RATES))
        self.den = np.zeros(len(RATES))
        self.games = 0
        self.season = None

    def add(self, season, num, den, decay, keep):
        if self.season is not None and self.season != season:
            self.num *= keep
            self.den *= keep
        self.season = season
        self.num = (1 - decay) * self.num + num
        self.den = (1 - decay) * self.den + den
        self.games += 1


class _League:
    """The league's sums: SHARED, so a game's rows wait in `pending` until
    its kickoff + FINAL_AFTER is at or before the reading kickoff."""

    def __init__(self, decay):
        self.decay = decay
        self.num = np.zeros(len(RATES))
        self.den = np.zeros(len(RATES))
        self.n = 0.0
        self.pending = deque()
        d = np.zeros(len(RATES))
        for r, v in DEFAULTS.items():
            d[IDX[r]] = v
        for s, by in DEFAULT_SPLIT.items():
            for p, v in by.items():
                d[IDX[f"{s}_{p}"]] = v
        self.default = d

    def release(self, kickoff):
        while self.pending and self.pending[0][0] + nf.FINAL_AFTER <= kickoff:
            _, num, den = self.pending.popleft()
            self.num = (1 - self.decay) * self.num + num
            self.den = (1 - self.decay) * self.den + den
            self.n = (1 - self.decay) * self.n + 1.0

    def value(self):
        with np.errstate(invalid="ignore", divide="ignore"):
            v = self.num / self.den
        return np.where(self.den > 0, v, self.default)

    def per_game(self):
        """The league's mean denominator per team-game (k's unit)."""
        if self.n <= 0:
            return np.ones(len(RATES))
        return np.maximum(self.den / self.n, 1e-3)


def _shrunk(sums, league_value, k):
    if sums is None:
        return league_value.copy()
    return (sums.num + k * league_value) / (sums.den + k)


_LOGIT_MASK = np.array([r in LOGIT_SET for r in RATES])


def _matchup(off, dfn, lg):
    """Expected rates of this offence against this defence: logit-additive
    for a rate, additive for the rest."""
    with np.errstate(over="ignore"):
        logit = _sigmoid(_logit(off) + _logit(dfn) - _logit(lg))
    return np.where(_LOGIT_MASK, logit, off + dfn - lg)


def team_state(games, approach, players, lines, params=CHOSEN):
    """One kickoff-ordered pass: TEAM_COLUMNS, one row per side of every game
    in `games` (upcoming ones too), every value read BEFORE its game is
    folded in."""
    vec = team_game_vectors(approach, lines, players)
    coach_of = {(g, t): c for g, t, c in zip(approach["game_id"], approach["team"], approach["coach"])}
    decay = 1 - 0.5 ** (1 / params.half_life)
    league = _League(1 - 0.5 ** (1 / params.league_half_life))
    offences, defences = {}, {}
    rows = []
    g = games.sort_values(["kickoff", "game_id"], kind="mergesort").copy()
    g["home_coach"] = na.coach_names(g["home_coach"], g["season"])
    g["away_coach"] = na.coach_names(g["away_coach"], g["season"])
    for row in g.itertuples(index=False):
        league.release(row.kickoff)
        lg = league.value()
        k = params.prior_games * league.per_game()
        sides = ((row.home, row.away, row.home_coach), (row.away, row.home, row.away_coach))
        for team, opp, coach in sides:
            e = _matchup(_shrunk(offences.get(coach), lg, k), _shrunk(defences.get(opp), lg, k), lg)
            rows.append([row.game_id, team, *e, *lg])
        if not row.played:
            continue
        for team, opp, _ in sides:
            v = vec.get((row.game_id, team))
            if v is None:
                continue
            num, den = v
            offences.setdefault(coach_of[(row.game_id, team)], _Sums()).add(
                row.season, num, den, decay, params.offseason_keep)
            defences.setdefault(opp, _Sums()).add(row.season, num, den, decay, params.offseason_keep)
            league.pending.append((row.kickoff, num, den))
    return pd.DataFrame(rows, columns=TEAM_COLUMNS)


def add_coach(frame, teams):
    """`frame` (nfl_td's columns: game_id, team, implied, ew_carry_share,
    ew_target_share and the pos_ one-hot) with COACH_FEATURES, from
    team_state()'s rows of the same (game_id, team)."""
    f = frame.merge(teams, on=["game_id", "team"], how="left", validate="many_to_one")
    T = f["implied"] / POINTS_PER_TD
    car, tgt = f["ew_carry_share"], f["ew_target_share"]
    s = f["e_td_rush"].fillna(f["L_td_rush"])
    f["xtd_e"] = T * (s * car + (1 - s) * tgt)
    f["log_xtd_e"] = np.log(f["xtd_e"] + 0.01)
    f["log_xtd_e_rush"] = np.log(T * s * car + 0.01)
    f["log_xtd_e_rec"] = np.log(T * (1 - s) * tgt + 0.01)
    for stat, name in (("rush_td", "rush_lift"), ("rec_td", "rec_lift"), ("rz_car", "rz_car_lift"),
                       ("rz_tgt", "rz_tgt_lift")):
        e = sum(f[f"e_{stat}_{p}"] * f[f"pos_{p}"] for p in POS)
        lg = sum(f[f"L_{stat}_{p}"] * f[f"pos_{p}"] for p in POS)
        f[name] = np.log(np.clip(e, EPS, None) / np.clip(lg, EPS, None))
    return f.drop(columns=TEAM_COLUMNS[2:])


def rows_for(teams, game_id, team):
    """team_state()'s row for one side of one game, as a one-row frame."""
    return teams[(teams["game_id"] == game_id) & (teams["team"] == team)]
