"""NFL data: schedules and closing lines, team-game stats, quarterbacks and
injury reports, all from nflverse's public releases (github.com/nflverse).

Snapshotted into nfl/data/ so history never depends on the network: a sync
refreshes the current season and keeps what is already on file. Everything
else in the NFL engine reads the snapshot through the loaders below.

FRANCHISE CODES. The schedule names a team as it was called that season
(OAK, SD, STL); nflverse's team and player stats use today's code for every
season (LV, LAC, LA). A rating that followed the code would reset the
Raiders when they moved to Las Vegas and give the Rams two histories, so the
schedule is mapped onto the franchise as it is called now, and the code a
season actually used is kept beside it for display.

POINT IN TIME. A kickoff is a moment, not a date: Thursday's game is over
before Sunday's starts, and a Sunday morning London game is over before the
1pm slate. The schedule's local Eastern kickoff is converted to UTC once,
here, and every "known before" question downstream is asked of that.

THE LINES ARE CLOSING LINES. spread_line, total_line and the moneylines are
the market at kickoff for a game already played, and the latest posted line
for one still to come. spread_line is from the HOME side's point of view in
the schedule's own convention: positive means the home team is favoured by
that many points (it predicts result = home score - away score).
"""

import gzip
import io
import sys
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

NFL = Path(__file__).resolve().parents[1]
DATA = NFL / "data"
GAMES = DATA / "games.csv.gz"
TEAM_GAMES = DATA / "team_games.csv.gz"
QB_GAMES = DATA / "qb_games.csv.gz"
INJURIES = DATA / "injuries.csv.gz"
PLAYER_GAMES = DATA / "player_games.csv.gz"     # QB/RB/FB/WR/TE, every season
DEFENSE_GAMES = DATA / "defense_games.csv.gz"   # defenders, this season and last
SNAPS = DATA / "snaps.csv.gz"                   # offensive snap counts, 2013 on
ROSTERS = DATA / "rosters.csv.gz"               # weekly roster status, this season
PLAYER_IDS = DATA / "player_ids.csv.gz"         # gsis <-> pfr ids

RELEASE = "https://github.com/nflverse/nflverse-data/releases/download"
GAMES_URL = "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv"
TEAM_URL = RELEASE + "/stats_team/stats_team_week_{season}.csv"
PLAYER_URL = RELEASE + "/stats_player/stats_player_week_{season}.csv"
INJURY_URL = RELEASE + "/injuries/injuries_{season}.csv"
SNAP_URL = RELEASE + "/snap_counts/snap_counts_{season}.csv"
ROSTER_URL = RELEASE + "/weekly_rosters/roster_weekly_{season}.csv"
PLAYERS_URL = RELEASE + "/players/players.csv"
FIRST_SNAP_SEASON = 2013    # nflverse's snap counts start here
OFFENSE_POSITIONS = ("QB", "RB", "FB", "WR", "TE")

FIRST_SEASON = 1999
EASTERN = ZoneInfo("America/New_York")


def eastern_day(t):
    """The calendar day a game is played on, as the schedule dates it.

    Kickoffs are stored in UTC, where every night game - Thursday, Sunday,
    Monday - falls on the next day: Monday night's game read as Tuesday.
    For display only; point-in-time logic compares the timestamps."""
    import pandas as pd
    t = pd.Timestamp(t)
    t = t.tz_localize("UTC") if t.tzinfo is None else t
    return t.tz_convert(EASTERN).strftime("%Y-%m-%d")

# Old code -> the franchise's code today.
FRANCHISE = {"OAK": "LV", "SD": "LAC", "STL": "LA"}

# code: (name, conference, division, home UTC offset in winter hours)
TEAMS = {
    "ARI": ("Arizona Cardinals", "NFC", "West", -7),
    "ATL": ("Atlanta Falcons", "NFC", "South", -5),
    "BAL": ("Baltimore Ravens", "AFC", "North", -5),
    "BUF": ("Buffalo Bills", "AFC", "East", -5),
    "CAR": ("Carolina Panthers", "NFC", "South", -5),
    "CHI": ("Chicago Bears", "NFC", "North", -6),
    "CIN": ("Cincinnati Bengals", "AFC", "North", -5),
    "CLE": ("Cleveland Browns", "AFC", "North", -5),
    "DAL": ("Dallas Cowboys", "NFC", "East", -6),
    "DEN": ("Denver Broncos", "AFC", "West", -7),
    "DET": ("Detroit Lions", "NFC", "North", -5),
    "GB": ("Green Bay Packers", "NFC", "North", -6),
    "HOU": ("Houston Texans", "AFC", "South", -6),
    "IND": ("Indianapolis Colts", "AFC", "South", -5),
    "JAX": ("Jacksonville Jaguars", "AFC", "South", -5),
    "KC": ("Kansas City Chiefs", "AFC", "West", -6),
    "LA": ("Los Angeles Rams", "NFC", "West", -8),
    "LAC": ("Los Angeles Chargers", "AFC", "West", -8),
    "LV": ("Las Vegas Raiders", "AFC", "West", -8),
    "MIA": ("Miami Dolphins", "AFC", "East", -5),
    "MIN": ("Minnesota Vikings", "NFC", "North", -6),
    "NE": ("New England Patriots", "AFC", "East", -5),
    "NO": ("New Orleans Saints", "NFC", "South", -6),
    "NYG": ("New York Giants", "NFC", "East", -5),
    "NYJ": ("New York Jets", "AFC", "East", -5),
    "PHI": ("Philadelphia Eagles", "NFC", "East", -5),
    "PIT": ("Pittsburgh Steelers", "AFC", "North", -5),
    "SEA": ("Seattle Seahawks", "NFC", "West", -8),
    "SF": ("San Francisco 49ers", "NFC", "West", -8),
    "TB": ("Tampa Bay Buccaneers", "NFC", "South", -5),
    "TEN": ("Tennessee Titans", "AFC", "South", -6),
    "WAS": ("Washington Commanders", "NFC", "East", -5),
}

# Where a franchise played before it moved, by the code it used then.
OLD_HOME_OFFSET = {"STL": -6, "SD": -8, "OAK": -8}

TEAM_COLUMNS = [
    "season", "week", "season_type", "game_id", "team", "opponent_team",
    "attempts", "sacks_suffered", "carries", "passing_epa", "rushing_epa",
    "passing_yards", "rushing_yards", "passing_interceptions",
    "sack_fumbles_lost", "rushing_fumbles_lost", "receiving_fumbles_lost",
    "penalty_yards",
]
QB_COLUMNS = [
    "player_id", "player_display_name", "season", "week", "season_type",
    "game_id", "team", "opponent_team", "attempts", "completions",
    "passing_yards", "passing_tds", "passing_interceptions", "sacks_suffered",
    "passing_epa", "carries", "rushing_yards", "rushing_tds", "rushing_epa",
]
PLAYER_COLUMNS = QB_COLUMNS + [
    "position", "targets", "receptions", "receiving_yards", "receiving_tds", "receiving_epa",
    "rushing_fumbles_lost", "receiving_fumbles_lost",
]
DEFENSE_COLUMNS = [
    "player_id", "player_display_name", "position", "season", "week", "season_type",
    "game_id", "team", "opponent_team", "def_tackles_solo", "def_tackle_assists",
    "def_tackles_for_loss", "def_sacks", "def_qb_hits", "def_interceptions",
    "def_pass_defended", "def_fumbles_forced", "def_tds",
]
SNAP_COLUMNS = ["game_id", "season", "game_type", "week", "player", "pfr_player_id",
                "position", "team", "offense_snaps", "offense_pct", "defense_snaps"]
ROSTER_COLUMNS = ["season", "week", "game_type", "team", "gsis_id", "full_name", "position",
                  "depth_chart_position", "jersey_number", "status", "status_description_abbr"]
ID_COLUMNS = ["gsis_id", "pfr_id", "display_name", "position", "latest_team", "status"]
INJURY_COLUMNS = [
    "season", "game_type", "team", "week", "gsis_id", "position", "full_name",
    "report_primary_injury", "report_status", "practice_status",
]


def franchise(code):
    """Today's code for whatever a season called the team."""
    return FRANCHISE.get(code, code)


def home_offset(code_then):
    """UTC offset of the team's home city, as the code it used that season."""
    if code_then in OLD_HOME_OFFSET:
        return OLD_HOME_OFFSET[code_then]
    return TEAMS[franchise(code_then)][3]


def kickoff_utc(gameday, gametime):
    """Eastern local kickoff from the schedule -> naive UTC timestamp.

    A missing time is read as 13:00 Eastern, the standard Sunday slot, so a
    game still to be flexed sorts with its week rather than at midnight.
    """
    day = str(gameday)[:10]
    clock = str(gametime) if isinstance(gametime, str) and ":" in gametime else "13:00"
    local = datetime.fromisoformat(f"{day}T{clock[:5]}").replace(tzinfo=EASTERN)
    return pd.Timestamp(local.astimezone(timezone.utc).replace(tzinfo=None))


def _fetch(url):
    """The body of one nflverse file. requests if installed, else urllib."""
    try:
        import requests
        response = requests.get(url, timeout=120)
        response.raise_for_status()
        return response.content
    except ImportError:
        from urllib.request import urlopen
        with urlopen(url, timeout=120) as handle:
            return handle.read()


def _read(url, **kwargs):
    return pd.read_csv(io.BytesIO(_fetch(url)), low_memory=False, **kwargs)


def _write(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    # mtime=0 so an unchanged snapshot is byte-identical and git sees no change.
    with open(path, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz:
        gz.write(frame.to_csv(index=False).encode())
    return path


def _merge_seasons(old_path, fresh, seasons, key):
    """The snapshot with `seasons` replaced by `fresh`."""
    if old_path.exists():
        old = pd.read_csv(old_path, low_memory=False)
        old = old[~old["season"].isin(seasons)]
        fresh = pd.concat([old, fresh], ignore_index=True)
    return fresh.sort_values(key).reset_index(drop=True)


def current_season(today=None):
    """The season in progress: September to February belongs to the year it started."""
    today = today or datetime.now(timezone.utc).date()
    return today.year if today.month >= 3 else today.year - 1


def sync(seasons=None, full=False, log=print):
    """Refresh the snapshot from nflverse.

    The schedule is always fetched whole (it is one 2 MB file and carries
    the lines for the games still to come). Team, quarterback and injury
    files are fetched for `seasons` - by default the current one - unless
    `full`, which rebuilds every season since 1999.

    EACH FILE STANDS ALONE. nflverse publishes them on different clocks -
    results within hours, team and player statistics overnight, a season's
    statistics file only once its first game is in - so one that is missing
    or late keeps the rows already on file and the rest still refresh. The
    injury report in particular is fetched even when the statistics are not
    there yet: week 1's game statuses exist before week 1's statistics do.
    """
    now = current_season()
    seasons = list(range(FIRST_SEASON, now + 1)) if full else (seasons or [now])

    games = _read(GAMES_URL)
    missing = {"game_id", "season", "week", "gameday", "gametime", "home_team",
               "away_team", "home_score", "away_score", "spread_line"} - set(games.columns)
    if missing:
        raise RuntimeError(f"nflverse schedule lost columns {sorted(missing)}")
    _write(games, GAMES)
    log(f"   schedule: {len(games):,} games, seasons {games.season.min()}-{games.season.max()}")

    fetched = {"team": {}, "qb": {}, "injuries": {}, "players": {}, "defense": {},
               "snaps": {}, "rosters": {}}
    for season in seasons:
        try:
            t = _read(TEAM_URL.format(season=season))
            fetched["team"][season] = t[t["team"].notna()][[c for c in TEAM_COLUMNS if c in t.columns]]
        except Exception as err:
            log(f"   team stats {season}: not fetched, keeping what is on file ({str(err)[:120]})")
        try:
            pl = _read(PLAYER_URL.format(season=season))
            fetched["qb"][season] = pl[pl["position"] == "QB"][[c for c in QB_COLUMNS if c in pl.columns]]
            fetched["players"][season] = pl[pl["position"].isin(OFFENSE_POSITIONS)][
                list(dict.fromkeys(c for c in PLAYER_COLUMNS if c in pl.columns))]
            if season >= now - 1:
                fetched["defense"][season] = pl[pl["position_group"].isin(["DL", "LB", "DB"])][
                    [c for c in DEFENSE_COLUMNS if c in pl.columns]]
        except Exception as err:
            log(f"   player stats {season}: not fetched, keeping what is on file ({str(err)[:120]})")
        if season >= FIRST_SNAP_SEASON:
            try:
                sn = _read(SNAP_URL.format(season=season))
                # Every position for the seasons the app shows (who played a
                # finished game); offence only further back (the TD model).
                if season < now - 1:
                    sn = sn[sn["position"].isin(OFFENSE_POSITIONS)]
                fetched["snaps"][season] = sn[[c for c in SNAP_COLUMNS if c in sn.columns]]
            except Exception as err:
                log(f"   snap counts {season}: not fetched ({str(err)[:120]})")
        if season == now:
            try:
                ro = _read(ROSTER_URL.format(season=season))
                fetched["rosters"][season] = ro[[c for c in ROSTER_COLUMNS if c in ro.columns]]
            except Exception as err:
                log(f"   rosters {season}: not fetched ({str(err)[:120]})")
        if season >= 2009:   # nflverse's injury reports start in 2009
            try:
                i = _read(INJURY_URL.format(season=season))
                fetched["injuries"][season] = i[[c for c in INJURY_COLUMNS if c in i.columns]]
            except Exception as err:   # an off-season with no file yet
                log(f"   injuries {season}: not fetched ({str(err)[:120]})")
        log(f"   {season}: {len(fetched['team'].get(season, [])):,} team games, "
            f"{len(fetched['qb'].get(season, [])):,} QB games, "
            f"{len(fetched['injuries'].get(season, [])):,} injury rows")

    def store(kind, path, key):
        got = fetched[kind]
        if not got:
            return None
        return _merge_seasons(path, pd.concat(got.values()), list(got), key)

    team = store("team", TEAM_GAMES, ["season", "week", "game_id", "team"])
    if team is not None:
        _write(team, TEAM_GAMES)
    qbs = store("qb", QB_GAMES, ["season", "week", "game_id", "player_id"])
    if qbs is not None:
        _write(qbs, QB_GAMES)
    players = store("players", PLAYER_GAMES, ["season", "week", "game_id", "player_id"])
    if players is not None:
        _write(players, PLAYER_GAMES)
    defense = store("defense", DEFENSE_GAMES, ["season", "week", "game_id", "player_id"])
    if defense is not None:
        _write(defense[defense["season"] >= now - 1], DEFENSE_GAMES)
    snaps = store("snaps", SNAPS, ["season", "week", "game_id", "team", "player"])
    if snaps is not None:
        _write(snaps, SNAPS)
    rosters = store("rosters", ROSTERS, ["season", "week", "team", "gsis_id"])
    if rosters is not None:
        _write(rosters[rosters["season"] >= now], ROSTERS)
    try:
        ids = _read(PLAYERS_URL)
        _write(ids[[c for c in ID_COLUMNS if c in ids.columns]].dropna(subset=["gsis_id"]), PLAYER_IDS)
    except Exception as err:
        log(f"   player ids: not fetched, keeping what is on file ({str(err)[:120]})")
    injuries = store("injuries", INJURIES, ["season", "week", "team", "full_name"])
    if injuries is not None:
        # Every season on file is kept (FIRST_INJURY_SEASON on, see
        # sync_injuries): who was listed out in past weeks is what a test
        # of vacated usage reads. Every reader filters to its own week.
        _write(injuries, INJURIES)
    return {"games": len(games), "seasons": seasons,
            "fetched": {k: sorted(v) for k, v in fetched.items()}}


FIRST_INJURY_SEASON = 2009      # nflverse's injury reports start in 2009


def sync_injuries(seasons=None, log=print):
    """The injury reports alone, for every season from FIRST_INJURY_SEASON
    (or `seasons`), merged into the file season by season. Nothing else is
    fetched, so no statistic on file can change. A season that cannot be
    fetched keeps what is on file for it."""
    now = current_season()
    seasons = seasons or list(range(FIRST_INJURY_SEASON, now + 1))
    got = {}
    for season in seasons:
        try:
            i = _read(INJURY_URL.format(season=season))
            got[season] = i[[c for c in INJURY_COLUMNS if c in i.columns]]
            log(f"   injuries {season}: {len(got[season]):,} rows")
        except Exception as err:
            log(f"   injuries {season}: not fetched, keeping what is on file ({str(err)[:120]})")
    if got:
        merged = _merge_seasons(INJURIES, pd.concat(got.values()), list(got),
                                ["season", "week", "team", "full_name"])
        _write(merged, INJURIES)
    return {"seasons": seasons, "fetched": sorted(got)}


# ---------------------------------------------------------------- props data (B1-07, B1-16, B1-20, A1-13)
#
# Four files the touchdown and yards tests read, each written beside the
# snapshot by sync_extra() (nfl.yml mode sync-props-data) and by nothing
# else, so no file another model or registered test reads can move:
#   player_air.csv.gz     air yards and yards after the catch per player-game
#                         (nflverse's weekly player stats, which the snapshot
#                         drops), offence positions, every season
#   draft.csv.gz          where each player was drafted (nflverse's players
#                         file, which player_ids drops)
#   def_snaps.csv.gz      defensive snap counts of every defender, 2013 on
#                         (snaps.csv.gz keeps defenders for the last two
#                         seasons only)
#   roster_history.csv.gz the weekly roster status (active, inactive,
#                         reserve...) of every offensive player, 2009 on
# extra_columns.json records the columns each source had when it was read:
# the check the approver asked for before any test names a column.

PLAYER_AIR = DATA / "player_air.csv.gz"
DRAFT = DATA / "draft.csv.gz"
DEF_SNAPS = DATA / "def_snaps.csv.gz"
ROSTER_HISTORY = DATA / "roster_history.csv.gz"
EXTRA_COLUMNS = DATA / "extra_columns.json"
AIR_COLUMNS = ["player_id", "season", "week", "game_id", "team", "position",
               "receiving_air_yards", "receiving_yards_after_catch",
               "passing_air_yards", "passing_yards_after_catch"]
DRAFT_COLUMNS = ["gsis_id", "pfr_id", "display_name", "position", "birth_date", "rookie_season",
                 "entry_year", "draft_year", "draft_round", "draft_pick", "draft_team",
                 "years_of_experience"]
DEF_SNAP_COLUMNS = ["game_id", "season", "game_type", "week", "player", "pfr_player_id", "position",
                    "team", "defense_snaps", "defense_pct", "st_snaps", "st_pct"]
DEFENSE_POSITIONS = ("DE", "DT", "NT", "DL", "LB", "ILB", "OLB", "MLB", "CB", "S", "SS", "FS", "DB")
ROSTER_HISTORY_COLUMNS = ["season", "week", "game_type", "team", "gsis_id", "position", "status",
                          "status_description_abbr"]
FIRST_ROSTER_SEASON = 2009     # nflverse's injury reports start here too


def sync_extra(seasons=None, log=print):
    """The four props files (above), every season unless `seasons`. Each
    file stands alone: a source that cannot be read keeps what is on file
    for it, and the others still refresh."""
    import json
    now = current_season()
    seen, got = {}, {"air": {}, "def": {}, "roster": {}}
    every = seasons or list(range(FIRST_SEASON, now + 1))
    for season in every:
        try:
            pl = _read(PLAYER_URL.format(season=season))
            seen.setdefault("stats_player_week", sorted(pl.columns))
            pl = pl[pl["position"].isin(OFFENSE_POSITIONS)]
            got["air"][season] = pl[[c for c in AIR_COLUMNS if c in pl.columns]]
        except Exception as err:
            log(f"   player stats {season}: not fetched, keeping what is on file ({str(err)[:120]})")
        if season >= FIRST_SNAP_SEASON:
            try:
                sn = _read(SNAP_URL.format(season=season))
                seen.setdefault("snap_counts", sorted(sn.columns))
                sn = sn[sn["position"].isin(DEFENSE_POSITIONS)]
                got["def"][season] = sn[[c for c in DEF_SNAP_COLUMNS if c in sn.columns]]
            except Exception as err:
                log(f"   snap counts {season}: not fetched ({str(err)[:120]})")
        if season >= FIRST_ROSTER_SEASON:
            try:
                ro = _read(ROSTER_URL.format(season=season))
                seen.setdefault("roster_weekly", sorted(ro.columns))
                ro = ro[ro["position"].isin(OFFENSE_POSITIONS)]
                got["roster"][season] = ro[[c for c in ROSTER_HISTORY_COLUMNS if c in ro.columns]]
            except Exception as err:
                log(f"   rosters {season}: not fetched ({str(err)[:120]})")
        log(f"   {season}: {len(got['air'].get(season, [])):,} player-games, "
            f"{len(got['def'].get(season, [])):,} defender snap lines, "
            f"{len(got['roster'].get(season, [])):,} roster lines")
    for kind, path, key in (("air", PLAYER_AIR, ["season", "week", "game_id", "player_id"]),
                            ("def", DEF_SNAPS, ["season", "week", "game_id", "team", "player"]),
                            ("roster", ROSTER_HISTORY, ["season", "week", "team", "gsis_id"])):
        if got[kind]:
            _write(_merge_seasons(path, pd.concat(got[kind].values()), list(got[kind]), key), path)
    try:
        ids = _read(PLAYERS_URL)
        seen["players"] = sorted(ids.columns)
        _write(ids[[c for c in DRAFT_COLUMNS if c in ids.columns]].dropna(subset=["gsis_id"])
               .sort_values("gsis_id").reset_index(drop=True), DRAFT)
    except Exception as err:
        log(f"   players: not fetched, keeping what is on file ({str(err)[:120]})")
    if seen:
        old = json.loads(EXTRA_COLUMNS.read_text()) if EXTRA_COLUMNS.exists() else {}
        old.update(seen)
        EXTRA_COLUMNS.write_text(json.dumps(old, indent=1, sort_keys=True) + "\n")
    for name, cols in (("stats_player_week", AIR_COLUMNS), ("snap_counts", DEF_SNAP_COLUMNS),
                       ("roster_weekly", ROSTER_HISTORY_COLUMNS), ("players", DRAFT_COLUMNS)):
        missing = sorted(set(cols) - set(seen.get(name, cols)))
        if missing:
            log(f"   {name}: columns not in the source {missing}")
    return {"seasons": every, "fetched": {k: sorted(v) for k, v in got.items()}, "columns": sorted(seen)}


def load_player_air(path=PLAYER_AIR):
    a = _optional(path, AIR_COLUMNS)
    if len(a):
        a["team"] = a["team"].map(franchise)
    return a


def load_draft(path=DRAFT):
    return _optional(path, DRAFT_COLUMNS)


def load_def_snaps(path=DEF_SNAPS):
    s = _optional(path, DEF_SNAP_COLUMNS)
    if len(s):
        s["team"] = s["team"].map(franchise)
    return s


def load_roster_history(path=ROSTER_HISTORY):
    r = _optional(path, ROSTER_HISTORY_COLUMNS)
    if len(r):
        r["team"] = r["team"].map(franchise)
    return r


def load_games(path=GAMES):
    """The schedule, one row per game, in franchise codes, with UTC kickoffs.

    Columns: game_id, season, week, game_type, kickoff, home, away,
    home_then, away_then (the codes used that season), home_score,
    away_score, result (home margin), total, played, spread_line,
    total_line, home_ml, away_ml, home_spread_odds, away_spread_odds,
    over_odds, under_odds, div_game, neutral, roof, surface,
    home_rest, away_rest, home_qb_id, away_qb_id, home_qb, away_qb,
    home_coach, away_coach, stadium.
    """
    g = pd.read_csv(path, low_memory=False)
    out = pd.DataFrame({
        "game_id": g["game_id"],
        "season": g["season"].astype(int),
        "week": g["week"].astype(int),
        "game_type": g["game_type"],
        "kickoff": [kickoff_utc(d, t) for d, t in zip(g["gameday"], g["gametime"])],
        "home_then": g["home_team"],
        "away_then": g["away_team"],
        "home": g["home_team"].map(franchise),
        "away": g["away_team"].map(franchise),
        "home_score": g["home_score"],
        "away_score": g["away_score"],
        "spread_line": g["spread_line"],
        "total_line": g["total_line"],
        "home_ml": g.get("home_moneyline"),
        "away_ml": g.get("away_moneyline"),
        # The prices at spread_line and total_line (American odds; the
        # closing price for a game played, the latest posted for one to
        # come): nfl_odds.market_for's fallback prices a spread or total leg
        # with them (the same-day parlays, parlays/engine/sameday.py TICKETS
        # v2). Read by no model and no pick.
        "home_spread_odds": g.get("home_spread_odds"),
        "away_spread_odds": g.get("away_spread_odds"),
        "over_odds": g.get("over_odds"),
        "under_odds": g.get("under_odds"),
        "div_game": g.get("div_game", 0).fillna(0).astype(int),
        "neutral": (g.get("location") == "Neutral").astype(int),
        "roof": g.get("roof"),
        "surface": g.get("surface"),
        "home_rest": g.get("home_rest"),
        "away_rest": g.get("away_rest"),
        "home_qb_id": g.get("home_qb_id"),
        "away_qb_id": g.get("away_qb_id"),
        "home_qb": g.get("home_qb_name"),
        "away_qb": g.get("away_qb_name"),
        "home_coach": g.get("home_coach"),
        "away_coach": g.get("away_coach"),
        "stadium": g.get("stadium"),
    })
    out["played"] = out["home_score"].notna() & out["away_score"].notna()
    out["result"] = out["home_score"] - out["away_score"]
    out["total"] = out["home_score"] + out["away_score"]
    unknown = set(out["home"]) | set(out["away"])
    unknown -= set(TEAMS)
    if unknown:
        raise ValueError(f"teams with no franchise entry: {sorted(unknown)}")
    return out.sort_values(["kickoff", "game_id"]).reset_index(drop=True)


def load_team_games(path=TEAM_GAMES):
    """One row per team per game: plays, EPA, yards and giveaways on offense."""
    t = pd.read_csv(path, low_memory=False)
    t = t[t["team"].notna()].copy()
    t["dropbacks"] = t["attempts"].fillna(0) + t["sacks_suffered"].fillna(0)
    t["plays"] = t["dropbacks"] + t["carries"].fillna(0)
    t["epa"] = t["passing_epa"].fillna(0) + t["rushing_epa"].fillna(0)
    lost = [c for c in ("sack_fumbles_lost", "rushing_fumbles_lost", "receiving_fumbles_lost") if c in t]
    t["giveaways"] = t["passing_interceptions"].fillna(0) + t[lost].fillna(0).sum(axis=1)
    return t.rename(columns={"opponent_team": "opponent"}).reset_index(drop=True)


def load_qb_games(path=QB_GAMES):
    """One row per quarterback per game he recorded a stat in."""
    q = pd.read_csv(path, low_memory=False)
    q["dropbacks"] = q["attempts"].fillna(0) + q["sacks_suffered"].fillna(0)
    q["epa"] = q["passing_epa"].fillna(0) + q["rushing_epa"].fillna(0)
    return q


def _optional(path, columns=None):
    path = Path(path)
    if not path.exists():
        return pd.DataFrame(columns=columns or [])
    return pd.read_csv(path, low_memory=False)


def load_player_games(path=PLAYER_GAMES):
    """One row per offensive player (QB/RB/FB/WR/TE) per game he recorded a
    stat in, with EPA and touchdowns as nflverse computes them."""
    p = _optional(path, PLAYER_COLUMNS)
    if len(p):
        p["team"] = p["team"].map(franchise)
        p["tds"] = p["rushing_tds"].fillna(0) + p["receiving_tds"].fillna(0)
        p["epa"] = (p["passing_epa"].fillna(0) + p["rushing_epa"].fillna(0)
                    + p["receiving_epa"].fillna(0))
    return p


def load_defense_games(path=DEFENSE_GAMES):
    d = _optional(path, DEFENSE_COLUMNS)
    if len(d):
        d["team"] = d["team"].map(franchise)
    return d


def load_snaps(path=SNAPS):
    s = _optional(path, SNAP_COLUMNS)
    if len(s):
        s["team"] = s["team"].map(franchise)
    return s


def load_rosters(path=ROSTERS):
    r = _optional(path, ROSTER_COLUMNS)
    if len(r):
        r["team"] = r["team"].map(franchise)
    return r


def load_player_ids(path=PLAYER_IDS):
    return _optional(path, ID_COLUMNS)


def load_injuries(path=INJURIES):
    if not Path(path).exists():
        return pd.DataFrame(columns=INJURY_COLUMNS)
    return pd.read_csv(path, low_memory=False)


if __name__ == "__main__":
    full = "--full" in sys.argv
    seasons = [int(a) for a in sys.argv[1:] if a.isdigit()] or None
    if "--injuries" in sys.argv:
        print("Syncing nflverse injury reports only")
        out = sync_injuries(seasons=seasons)
        if not out["fetched"]:
            raise SystemExit("no injury report fetched")
    elif "--extra" in sys.argv:
        print("Syncing the props files (air yards, draft, defensive snaps, roster history)")
        out = sync_extra(seasons=seasons)
        if not any(out["fetched"].values()):
            raise SystemExit("nothing fetched")
    else:
        print("Syncing nflverse" + (" (every season)" if full else ""))
        sync(seasons=seasons, full=full)
