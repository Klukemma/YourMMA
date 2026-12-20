"""A team's record and its last five results, for the app.

Shown beside each team's name - the NFL twin of the fighter's pro record
and last five - and never a model input.

  record   this season's wins, losses and ties before the game, playoffs
           counted separately (a 13-4 team that won a wild-card game is
           13-4, 1-0 in the playoffs, as every standings page prints it)
  last5    the five most recent games before this one, newest first, across
           the offseason if the season is young: a result (W, L, T) and the
           margin, which is the number printed inside the circle

POINT IN TIME. Only games that kicked off strictly before `before` count, so
a game's own result can never appear beside it.

OUR CALL. With the pick log (`picks`, prediction_history.json's "picks",
keyed by the schedule's own game_id), each of the last five also carries
our system's call before that game (our_call): `our_prob`, this team's
win probability as logged before kickoff (the log's home_prob, or
1 - home_prob for the away side), `our_favourite` (True above one half,
False below, "even" at exactly one half) and `logged_at`. A game with no
logged probability - before logging began (2026 week 6), an earlier
season, or missing - has our_prob None and `our_reason` "not logged"; one
whose last log line is not strictly before the schedule's kickoff (or has
no time on it, so cannot be shown to be) is treated the same, with "logged
after kickoff". Nothing is filled from anywhere else.

PLAYERS. Beside every player in a game's touchdown lists, his own last five
games before its kickoff (PlayerHistory, attach_player_last5): the date, the
opponent, home or away, his carries, targets and receptions, rushing +
receiving yards and touchdowns, and whether he scored. A game he played is
one where he took an offensive snap or has a box-score line
(nfl_td.player_lines - the rows his touchdown chance and games_season are
counted from), for any team, regular season or playoffs, reaching back into
earlier seasons. A game whose box score is not on file yet is left out (its
snap counts alone would read as zeros), and the list says so. Fewer than
five games are listed as they are, with the reason; never padded.
"""

import pandas as pd

import nfl_data as nd


def team_games(games, team):
    """Every game the franchise has played, newest first, from its side."""
    mine = games[games["played"] & ((games["home"] == team) | (games["away"] == team))]
    rows = []
    for g in mine.itertuples(index=False):
        home = g.home == team
        scored = g.home_score if home else g.away_score
        allowed = g.away_score if home else g.home_score
        rows.append({
            "game_id": g.game_id,
            "kickoff": g.kickoff, "season": int(g.season), "week": int(g.week),
            "game_type": g.game_type, "home": home, "neutral": bool(g.neutral),
            "opponent": g.away if home else g.home,
            "scored": int(scored), "allowed": int(allowed),
        })
    rows.sort(key=lambda r: r["kickoff"], reverse=True)
    return rows


def _result(r):
    return "W" if r["scored"] > r["allowed"] else "L" if r["scored"] < r["allowed"] else "T"


NOT_LOGGED = "not logged"
LOGGED_LATE = "logged after kickoff"


def our_call(picks, game_id, team, kickoff):
    """`team`'s side of our pre-kickoff call on one game: {our_prob,
    our_favourite, logged_at, our_reason} - our_reason None when there is a
    call, else why not (NOT_LOGGED, LOGGED_LATE) with the rest None."""
    entry = (picks or {}).get(game_id)
    none = {"our_prob": None, "our_favourite": None, "logged_at": None}
    home_prob = entry.get("home_prob") if entry else None
    if home_prob is None or team not in (entry.get("home"), entry.get("away")):
        return dict(none, our_reason=NOT_LOGGED)
    logged_at = entry.get("last_logged")
    if not logged_at or _naive(logged_at) >= _naive(kickoff):
        return dict(none, our_reason=LOGGED_LATE)
    home_prob = float(home_prob)
    if team == entry["home"]:
        prob, fav = home_prob, home_prob > 0.5
    else:
        prob, fav = round(1.0 - home_prob, 6), home_prob < 0.5
    return {"our_prob": prob, "our_favourite": "even" if home_prob == 0.5 else fav,
            "logged_at": logged_at, "our_reason": None}


def form(games, team, before, season, n=5, picks=None):
    """{record, playoffs, last5} for `team` as of `before` (a UTC kickoff).
    With `picks` (the pick log's), each of the last five carries our call
    on it (our_call)."""
    before = _naive(before)
    past = [r for r in team_games(games, team) if r["kickoff"] < before]
    regular = [r for r in past if r["season"] == season and r["game_type"] == "REG"]
    post = [r for r in past if r["season"] == season and r["game_type"] != "REG"]

    def tally(rows):
        res = [_result(r) for r in rows]
        return {"wins": res.count("W"), "losses": res.count("L"), "ties": res.count("T")}

    last = []
    for r in past[:n]:
        result = _result(r)
        last.append({
            "result": result,
            "code": str(abs(r["scored"] - r["allowed"])) if result != "T" else "T",
            "score": f"{r['scored']}-{r['allowed']}",
            "opponent": r["opponent"],
            "home": r["home"],
            "neutral": r["neutral"],
            "season": r["season"],
            "week": r["week"],
            "game_type": r["game_type"],
            "date": nd.eastern_day(r["kickoff"]),
        })
        if picks is not None:
            last[-1]["game_id"] = r["game_id"]
            last[-1].update(our_call(picks, r["game_id"], team, r["kickoff"]))
    out = {"record": tally(regular), "last5": last}
    if post:
        out["playoffs"] = tally(post)
    return out


# ---------------------------------------------------------------- players

TD_LISTS = ("home_td", "away_td", "home_td_all", "away_td_all")
PLAYER_LAST_N = 5
LINE_STATS = ("carries", "targets", "receptions", "rushing_yards", "receiving_yards",
              "rushing_tds", "receiving_tds")


def _naive(t):
    """A timestamp in naive UTC, whether it arrived naive, aware or as text."""
    t = pd.Timestamp(t)
    return t.tz_convert("UTC").tz_localize(None) if t.tzinfo is not None else t


def games_on_file(n):
    """The reason beside a list shorter than PLAYER_LAST_N."""
    return f"{n} NFL game{'' if n == 1 else 's'} on file" if n else "no NFL games on file"


class PlayerHistory:
    """Every game each player played, oldest first, read from the
    touchdown model's rows (nfl_td.player_lines) and dated by the schedule.

    `ids` (gsis ids) keeps only those players. Only games the schedule
    calls played and whose box score is on file are kept: snap counts
    without a box score would show a game he played as one where he
    touched nothing."""

    def __init__(self, lines, games, ids=None):
        rows = lines if ids is None else lines[lines["gsis_id"].isin(set(ids))]
        self.box_scores = set(lines.loc[lines["has_stats"], "game_id"])
        self.games = games[games["played"]]
        cols = ["game_id", "kickoff", "season", "game_type", "home", "away", "neutral"]
        rows = rows[rows["game_id"].isin(self.box_scores)].merge(self.games[cols], on="game_id")
        rows = rows.drop_duplicates(["gsis_id", "game_id"]).sort_values(["kickoff", "game_id"], kind="stable")
        self.players = {}
        for r in rows.itertuples(index=False):
            self.players.setdefault(r.gsis_id, []).append(r)

    def last(self, gsis_id, before, n=PLAYER_LAST_N):
        """(his last `n` games that kicked off strictly before `before`,
        newest first; the reason when there are fewer than `n`, else None)."""
        before = _naive(before)
        past = [r for r in self.players.get(gsis_id, ()) if r.kickoff < before]
        shown = [self._entry(r) for r in reversed(past[-n:])]
        return shown, (None if len(shown) >= n else games_on_file(len(shown)))

    @staticmethod
    def _entry(r):
        home = r.team == r.home
        side = home or r.team == r.away     # False only for a row with no team on file
        stat = {s: int(round(float(getattr(r, s)))) for s in LINE_STATS}
        tds = stat["rushing_tds"] + stat["receiving_tds"]
        return {
            "date": nd.eastern_day(r.kickoff), "season": int(r.season), "game_type": r.game_type,
            "team": r.team if isinstance(r.team, str) else None,
            "opponent": (r.away if home else r.home) if side else None,
            "home": bool(home) if side else None, "neutral": bool(r.neutral),
            "carries": stat["carries"], "targets": stat["targets"], "receptions": stat["receptions"],
            "yards": stat["rushing_yards"] + stat["receiving_yards"],
            "tds": tds, "scored": tds >= 1,
        }

    def missing_box_scores(self, team, before, n=PLAYER_LAST_N):
        """The team's last `n` games before `before` whose box score is not
        on file yet, newest first: what its players' lists leave out."""
        before = _naive(before)
        g = self.games
        mine = g[((g["home"] == team) | (g["away"] == team)) & (g["kickoff"] < before)]
        mine = mine.sort_values("kickoff", ascending=False).head(n)
        return [{"date": nd.eastern_day(r.kickoff), "opponent": r.away if r.home == team else r.home,
                 "home": bool(r.home == team), "neutral": bool(r.neutral)}
                for r in mine.itertuples(index=False) if r.game_id not in self.box_scores]


def attach_player_last5(game, history, n=PLAYER_LAST_N):
    """Each listed touchdown player's `last5` and `last5_reason` (None when
    he has `n`), and each side's `{side}_td_last5_missing` (the team's
    recent games with no box score on file yet), on a week.json game - all
    as of its kickoff. Copies the lists: a logged list stays as it was
    logged."""
    kickoff = game["kickoff"]
    for key in TD_LISTS:
        if game.get(key):
            out = []
            for e in game[key]:
                last, reason = history.last(e.get("gsis_id"), kickoff, n)
                out.append(dict(e, last5=last, last5_reason=reason))
            game[key] = out
    for side in ("home", "away"):
        game[f"{side}_td_last5_missing"] = history.missing_box_scores(game[side], kickoff, n)
    return game
