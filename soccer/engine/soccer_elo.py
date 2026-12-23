"""A rating that crosses leagues: one walk-forward Elo over every result on
file - football-data.co.uk's domestic divisions since 2005-06 (every league
of soccer_data.ALL_LEAGUES), ESPN's results of the leagues football-data.co.uk
does not carry, and the European cups, which are where the leagues meet.

WHY. The pick of a league match comes from the league's own ratings and its
own market (soccer_model). A Champions League tie puts a Premier League club
against a Portuguese one: no league's ratings price it, and football-data.co.uk
has no price for it. The European cups link the leagues: a league's clubs
winning their cup ties more than their ratings say lifts the league.

THE RATING. A club's strength is its league's level plus its own standing
in that league: T = L[league] + r[club], on Elo's scale (400 points: ten to
one odds).
  r  moves on every result the club plays: K * G * (W - E), W the result
     (1, 1/2, 0), E Elo's expectation 1 / (1 + 10^(-(T_home + H - T_away)/400)),
     H the home side's edge (none on a neutral ground), G the margin
     (1 for a one-goal game or a draw, 1.5 for two goals, (11 + d) / 8 for
     d of three or more - World Football Elo's), K = K_CLUB.
  L  moves only in a match between clubs of two different leagues (a cup
     tie): by K_LEAGUE * G * (W - E), the home club's league up and the
     away club's down (zero-sum, like r). K_LEAGUE 0 is a plain club Elo.
A league match moves no L: both clubs share it.
  Which league a club is in: the league of its latest domestic result.
     A club that moves (promoted, relegated) keeps its strength: its r is
     re-set so that L + r is what it was. A cup club with no domestic result
     on file yet - a club of a country whose league football-data.co.uk does
     not carry (Ukraine, Croatia, ...), or of one whose file starts later (the
     extra leagues, 2012) - is in its COUNTRY's pseudo-league "C:<country>"
     (the country its home ground is in, by ESPN's venues), whose L its clubs'
     cup results move like any league's.
  Starting values, all fixed before any test:
     a club first seen in a league: r = the league's 20th percentile r of
       the clubs that played in it in the 400 days before (at least 8 of
       them; else 0) - a newcomer is usually a promoted club;
     a club first seen in a cup with no league: r = 0;
     a league first seen: a top division L = its country's pseudo-league's
       L where cup ties have made one, else 0; a division below, its
       country's top division's L less TIER_STEP per tier; a country's
       pseudo-league, UNKNOWN_L (the cups' candidate parameter);
     ESPN's domestic leagues (the Saudi Pro League, ...) start at 0: they
       meet no other league here.

POINT IN TIME. Matches are walked day by day (the UK date, as
football-data.co.uk dates its matches; ESPN's kickoffs converted): every
match of a day is rated from the ratings at the start of that day, and only
then are the day's results applied. A row with no score (a fixture) is
rated and changes nothing.

THE CHANCES. Elo's expectation is not a home / draw / away chance. An
ordered logit maps the rating gap to the three: with x = (T_home -
T_away) / 100 and h = 1 off a neutral ground, z = b * x + c * h,
P(away) = s(t1 - z), P(away or draw) = s(t2 - z), s the logistic function -
fitted (fit_ordered) on earlier matches only, by whoever uses it.

    games  columns day, kind ("domestic" | "cup"), league, home, away, hg,
           ag (None for a fixture), neutral, home_country, away_country,
           tier (1 for a top division)
"""

import math
from collections import defaultdict

import numpy as np

H = 65.0              # the home side's edge, Elo points (none on a neutral ground)
K_CLUB = 20.0
TIER_STEP = 150.0     # a division below starts this far under the one above
NEW_Q = 0.2           # a newcomer's r: this percentile of its league's clubs
ACTIVE_DAYS = 400
MIN_ACTIVE = 8


def margin(gd):
    gd = abs(gd)
    return 1.0 if gd <= 1 else 1.5 if gd == 2 else (11.0 + gd) / 8.0


def expect(diff):
    return 1.0 / (1.0 + 10.0 ** (-diff / 400.0))


def _day_num(day):
    y, m, d = (int(x) for x in str(day)[:10].split("-"))
    # days since 0000-03-01, close enough for "within 400 days"
    m, y = (m + 9) % 12, y - (m < 3)
    return 365 * y + y // 4 - y // 100 + y // 400 + (m * 306 + 5) // 10 + d - 1


class Walk:
    """The ratings, as they stand after the days walked so far."""

    def __init__(self, k_league=0.0, unknown_l=0.0, k_club=K_CLUB, home=H):
        self.k_league, self.unknown_l, self.k_club, self.home = k_league, unknown_l, k_club, home
        self.r = {}                     # club -> standing in its league
        self.L = {}                     # league -> level
        self.league_of = {}             # club -> league (domestic, or "C:<country>")
        self.n = defaultdict(int)       # club -> matches rated
        self.members = defaultdict(dict)  # league -> {club: day number of its latest match in it}
        self.top = {}                   # country -> its top division's league id

    # --------------------------------------------------------------- leagues
    def _league_level(self, league, kind, tier, country):
        if league in self.L:
            return
        if league.startswith("C:"):
            self.L[league] = self.unknown_l
        elif kind == "espn":
            self.L[league] = 0.0
        elif tier <= 1:
            self.L[league] = self.L.get(f"C:{country}", 0.0)
            self.top.setdefault(country, league)
        else:
            above = self.top.get(country)
            self.L[league] = (self.L[above] if above else 0.0) - TIER_STEP * (tier - 1)

    def _newcomer_r(self, league, today):
        rs = [self.r[c] for c, d in self.members[league].items() if today - d <= ACTIVE_DAYS]
        return float(np.quantile(rs, NEW_Q)) if len(rs) >= MIN_ACTIVE else 0.0

    def _place(self, club, league, kind, tier, country, today, domestic):
        """Put `club` where it plays today; returns its league id."""
        if domestic:
            self._league_level(league, kind, tier, country)
            was = self.league_of.get(club)
            if was is None:
                self.r[club] = self._newcomer_r(league, today) if club not in self.r else self.r[club]
            elif was != league:
                self.r[club] = self.L[was] + self.r[club] - self.L[league]
            self.league_of[club] = league
            return league
        if club not in self.league_of:
            pseudo = f"C:{country if isinstance(country, str) and country else '?'}"
            self._league_level(pseudo, "cup", 1, country)
            self.league_of[club] = pseudo
            self.r.setdefault(club, 0.0)
        return self.league_of[club]

    def strength(self, club):
        lg = self.league_of.get(club)
        if lg is None:
            return None
        return self.L[lg] + self.r[club]

    # --------------------------------------------------------------- one day
    def day(self, rows):
        """rows: dicts of one day (keys as the module's `games`). Returns
        [(t_home, t_away, n_home, n_away, league_home, league_away)] in the
        rows' order, all from the ratings at the start of the day; then the
        day's results are applied."""
        if not rows:
            return []
        today = _day_num(rows[0]["day"])
        out, todo = [], []
        for g in rows:
            dom = g["kind"] != "cup"
            kind = "espn" if g["kind"] == "espn" else g["kind"]
            lh = self._place(g["home"], g["league"], kind, g.get("tier") or 1, g.get("home_country"), today, dom)
            la = self._place(g["away"], g["league"], kind, g.get("tier") or 1, g.get("away_country"), today, dom)
            th, ta = self.L[lh] + self.r[g["home"]], self.L[la] + self.r[g["away"]]
            out.append((th, ta, self.n[g["home"]], self.n[g["away"]], lh, la))
            if g.get("hg") is not None and g.get("ag") is not None and not _nan(g["hg"]) and not _nan(g["ag"]):
                todo.append((g, th, ta, lh, la, dom))
        for g, th, ta, lh, la, dom in todo:
            hg, ag = int(g["hg"]), int(g["ag"])
            w = 1.0 if hg > ag else 0.5 if hg == ag else 0.0
            e = expect(th - ta + (0.0 if g.get("neutral") else self.home))
            delta = margin(hg - ag) * (w - e)
            self.r[g["home"]] += self.k_club * delta
            self.r[g["away"]] -= self.k_club * delta
            if not dom and lh != la and self.k_league:
                self.L[lh] += self.k_league * delta
                self.L[la] -= self.k_league * delta
            self.n[g["home"]] += 1
            self.n[g["away"]] += 1
            if dom:
                self.members[g["league"]][g["home"]] = today
                self.members[g["league"]][g["away"]] = today
        return out


def _nan(x):
    return isinstance(x, float) and math.isnan(x)


def walk(games, k_league=0.0, unknown_l=0.0, k_club=K_CLUB, home=H):
    """Rate every row of `games` (a DataFrame, the module's columns) from the
    ratings at the start of its day. Returns (DataFrame indexed like games:
    t_home, t_away, n_home, n_away, league_home, league_away; the Walk)."""
    import pandas as pd
    w = Walk(k_league, unknown_l, k_club, home)
    order = games.sort_values("day", kind="stable")
    recs = order.to_dict("records")
    idx = list(order.index)
    out = [None] * len(recs)
    i = 0
    while i < len(recs):
        j = i
        while j < len(recs) and recs[j]["day"] == recs[i]["day"]:
            j += 1
        for k, v in zip(range(i, j), w.day(recs[i:j])):
            out[k] = v
        i = j
    res = pd.DataFrame(out, index=idx, columns=["t_home", "t_away", "n_home", "n_away", "league_home", "league_away"])
    return res.reindex(games.index), w


# ------------------------------------------------------------------ the chances

def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def ordered_probs(params, x, h):
    """(n, 3) home, draw, away chances for gaps x (/100) and home flags h."""
    b, c, t1, t2 = params
    z = b * np.asarray(x, float) + c * np.asarray(h, float)
    pa = _sig(t1 - z)
    pad = _sig(t2 - z)
    out = np.column_stack([1.0 - pad, pad - pa, pa])
    return np.clip(out, 1e-9, 1.0)


def fit_ordered(x, h, y, with_gap=True):
    """Maximum likelihood (b, c, t1, t2) of the ordered logit on outcomes y
    (0 home, 1 draw, 2 away). with_gap False fits b = 0: the home edge
    alone (the plain home-advantage baseline). t2 > t1 by construction."""
    from scipy.optimize import minimize
    x, h, y = np.asarray(x, float), np.asarray(h, float), np.asarray(y, int)

    def unpack(v):
        b = v[0] if with_gap else 0.0
        return b, v[1], v[2], v[2] + math.exp(v[3])

    def nll(v):
        p = ordered_probs(unpack(v), x, h)
        return -np.log(p[np.arange(len(y)), y]).sum()

    v0 = np.array([0.5, 0.3, -0.6, math.log(1.2)])
    best = minimize(nll, v0, method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-6, "maxiter": 4000})
    best = minimize(nll, best.x, method="BFGS")
    return tuple(float(v) for v in unpack(best.x))


# ------------------------------------------------------------------ the inputs

def club_key(country, name):
    """A football-data.co.uk club's key: its country and its name there (one
    name per club per league - soccer_data.canonical_clubs - and England's
    divisions, like every country's, share their clubs' names)."""
    return f"{country}|{name}"


def domestic_games(frame):
    """football-data.co.uk's results (and fixtures: no score) as `games`
    rows - every league of soccer_data.ALL_LEAGUES."""
    import pandas as pd
    import soccer_data as sd
    country = {c: m.country for c, m in sd.ALL_LEAGUES.items()}
    tier = {c: m.tier for c, m in sd.ALL_LEAGUES.items()}
    f = frame[frame["league"].isin(list(country))]
    c = f["league"].map(country)
    return pd.DataFrame({
        "day": f["date"].astype(str).str[:10], "kind": "domestic", "league": f["league"],
        "home": c + "|" + f["home"].astype(str), "away": c + "|" + f["away"].astype(str),
        "hg": f["hg"], "ag": f["ag"], "neutral": False, "home_country": c, "away_country": c,
        "tier": f["league"].map(tier),
    }, index=f.index)
