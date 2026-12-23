"""The competitions football-data.co.uk does not carry: the European cups,
and leagues ESPN carries with enough past seasons to measure - what each is,
where its results come from, and how its clubs are named.

WHY APART. Every league in soccer_data is priced by football-data.co.uk and
rated by the league's own model (soccer_model, measured per league in
experiments/leagues.py). These are not: football-data.co.uk has no price and
no result for them, so their results come from ESPN's scoreboard
(espn_history.py, soccer/data/espn_history/) and their only rating is the
cross-league Elo (soccer_elo.py) - for a cup, over every domestic result on
file and the cups themselves, which link the leagues; for a league, over its
own results. Nothing here feeds soccer_model: the leagues it measured get
exactly the numbers they were measured on.

WHAT SHIPS for each is decided by a pre-registered test
(experiments/comps_test.py), by the same rules as soccer_leagues' extra
leagues: (a) a current season in the data; (b) a pick by the model alone
only where it beat the competition's base rates - and the plain home edge -
in log loss in both of its periods, else "no pick until priced"; (c) no
goals or scores number (the Elo prices no goals: not measured, not shown).

CLUB NAMES. A cup club is ESPN's (its team id, ESPN's identity for a club).
Where the club plays in a league football-data.co.uk carries, the Elo must
know it is the same club - CUP_CLUBS maps ESPN's id to football-data.co.uk's
name, explicitly, never by a guess at run time (club_map: soccer_feed's
reviewed ESPN_CLUBS tables by id first, then this table; anything else is
ESPN's alone, listed as unmatched).
"""

import csv
import gzip
import io
import json
from collections import Counter, namedtuple
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import espn_history as eh

UK = ZoneInfo("Europe/London")
DATA = eh.OUT

# code: (name, short name, country or region, ESPN slug, kind, app group,
#        calendar, The Odds API sport key or None)
Comp = namedtuple("Comp", "name short country slug kind group calendar odds_key")
COMPS = {
    # the European cups (item 1)
    "UCL": Comp("Champions League", "UCL", "Europe", "uefa.champions", "cup", "cups", "aug-may",
                "soccer_uefa_champs_league"),
    "UEL": Comp("Europa League", "UEL", "Europe", "uefa.europa", "cup", "cups", "aug-may",
                "soccer_uefa_europa_league"),
    "UECL": Comp("Conference League", "UECL", "Europe", "uefa.europa.conf", "cup", "cups", "aug-may",
                 "soccer_uefa_europa_conference_league"),
    # South America's (item 3): Argentina's, Brazil's and Mexico's clubs are
    # football-data.co.uk's (soccer_feed's ESPN tables), Colombia's, Chile's
    # and Uruguay's are the ones in ESPN's league history (one ESPN id each)
    "LIB": Comp("Copa Libertadores", "Libertadores", "South America", "conmebol.libertadores", "cup", "sacups",
                "feb-nov", "soccer_conmebol_copa_libertadores"),
    # leagues football-data.co.uk does not carry (item 2), Saudi Arabia first
    "KSA": Comp("Saudi Pro League", "SPL", "Saudi Arabia", "ksa.1", "league", "more", "aug-may",
                "soccer_saudi_arabia_pro_league"),
    "AUS": Comp("A-League Men", "A-League", "Australia", "aus.1", "league", "more", "aug-may",
                "soccer_australia_aleague"),
    "KOR": Comp("K League 1", "K League", "South Korea", "kor.1", "league", "more", "calendar-year",
                "soccer_korea_kleague1"),
    "CRO": Comp("HNL", "HNL", "Croatia", "cro.1", "league", "more", "aug-may", None),
    "CZE": Comp("Czech First League", "Czech 1st", "Czechia", "cze.1", "league", "more", "aug-may", None),
    "ISR": Comp("Israeli Premier League", "Ligat ha'Al", "Israel", "isr.1", "league", "more", "aug-may", None),
    "COL": Comp("Primera A", "Primera A", "Colombia", "col.1", "league", "more", "calendar-year", None),
    "CHI": Comp("Primera División", "Chile", "Chile", "chi.1", "league", "more", "calendar-year", None),
    "URU": Comp("Primera División", "Uruguay", "Uruguay", "uru.1", "league", "more", "calendar-year", None),
    "EGY": Comp("Egyptian Premier League", "Egypt", "Egypt", "egy.1", "league", "more", "aug-may", None),
}
GROUP_NAMES = {"cups": "European cups", "sacups": "South American cups",
               "more": "other leagues, rated from ESPN's results"}
GROUPS = ("cups", "sacups", "more")
CUPS = [c for c, m in COMPS.items() if m.kind == "cup"]
# The cups whose rating gap is mapped to chances together (one continent's).
REGION = {"UCL": "europe", "UEL": "europe", "UECL": "europe", "LIB": "south-america"}


def pool_of(code):
    """The competitions whose earlier matches fit `code`'s mapping: a cup's
    continent's cups, a league alone."""
    if code in REGION:
        return [c for c in CUPS if REGION.get(c) == REGION[code]]
    return [code]
LEAGUES = [c for c, m in COMPS.items() if m.kind == "league"]
BY_SLUG = {m.slug: c for c, m in COMPS.items()}

# ESPN's venue country -> soccer_data's country name, where they differ.
COUNTRY = {"Türkiye": "Turkey", "Turkiye": "Turkey", "Republic of Ireland": "Ireland",
           "United States": "USA", "Wales": "England"}


def country_of(name):
    name = (name or "").strip()
    return COUNTRY.get(name, name) or None


# ------------------------------------------------------------------ results

def load_history(codes=None, root=DATA):
    """Every event on file for `codes` (default every competition) as one
    list of dicts, the season files' rows plus `comp` - oldest first."""
    rows = []
    for c in codes or COMPS:
        folder = root / COMPS[c].slug
        for f in sorted(folder.glob("*.csv.gz")) if folder.exists() else []:
            for r in csv.DictReader(io.StringIO(gzip.decompress(f.read_bytes()).decode())):
                r["comp"] = c
                rows.append(r)
    # ESPN lists a few matches twice (two event ids for one match, or one
    # match under two cups): the same clubs on the same day are one match,
    # kept once - in the first competition of COMPS, at its lowest id.
    order = {c: i for i, c in enumerate(COMPS)}
    rows.sort(key=lambda r: (order[r["comp"]], _int(r["event_id"]) or 0))
    seen, kept = set(), []
    for r in rows:
        k = (str(r["kickoff_utc"])[:10], r["home_id"], r["away_id"])
        if k not in seen:
            seen.add(k)
            kept.append(r)
    kept.sort(key=lambda r: (r["kickoff_utc"], r["event_id"]))
    return kept


def uk_day(kickoff):
    t = datetime.strptime(str(kickoff)[:16], "%Y-%m-%dT%H:%M").replace(tzinfo=timezone.utc)
    return t.astimezone(UK).date().isoformat()


def _int(x):
    try:
        return int(float(x))
    except (TypeError, ValueError):
        return None


def result90(r):
    """(hg, ag) at 90 minutes - what a 1X2 price settles on - or None (not
    final, or after extra time with no reading of the score at 90)."""
    if str(r.get("completed")) not in ("True", "true") or r.get("state") != "post":
        return None
    hg, ag = _int(r.get("hg90")), _int(r.get("ag90"))
    return None if hg is None or ag is None else (hg, ag)


def final_score(r):
    """ESPN's final score (extra time included), or None."""
    if str(r.get("completed")) not in ("True", "true") or r.get("state") != "post":
        return None
    hg, ag = _int(r.get("hg")), _int(r.get("ag"))
    return None if hg is None or ag is None else (hg, ag)


def home_countries(rows):
    """ESPN team id -> the country of its home ground: the venue country of
    its home matches (a final left out: a neutral ground) where at least two
    of them name one country and it is at least 60% of those that name one -
    a fact about the club, not a result. ESPN's venues are missing before
    about 2012 and sometimes wrong for small clubs (one Czech club's home
    match filed in Austria): a club with fewer agreeing is left without a
    country (soccer_elo then puts it in the pseudo-league "C:?")."""
    seen = {}
    for r in rows:
        if str(r.get("neutral")) in ("True", "true") or r.get("phase") == "final":
            continue
        c = country_of(r.get("venue_country"))
        if c:
            seen.setdefault(r["home_id"], Counter())[c] += 1
    out = {}
    for k, v in seen.items():
        c, n = v.most_common(1)[0]
        if n >= 2 and n >= 0.6 * sum(v.values()):
            out[k] = c
    out.update(CLUB_COUNTRY)
    return out


# Clubs whose ESPN venues name the wrong country (checked by hand: the club's
# league is the one named here) - a fact about the club, never a result. A
# Welsh-league club is "Wales" (ESPN's "Wales" otherwise reads as England:
# Cardiff and Swansea play in England's leagues).
CLUB_COUNTRY = {
    "433": "Czechia",                                   # Sparta Prague (filed under Austria)
    "576": "Wales", "2560": "Wales", "3007": "Wales", "4193": "Wales",  # The New Saints, Bangor, Llanelli, Airbus
    "7593": "Wales",                                    # Cefn Druids
    "2952": "Bulgaria", "6175": "Bulgaria",             # Lokomotiv Plovdiv, Lokomotiv Sofia (filed under Russia)
    "496": "Slovakia",                                  # FK Senica (filed under USA)
}


# ------------------------------------------------------------------ clubs

def _norm(name):
    import unicodedata
    import re
    text = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower()
    return " ".join(re.findall(r"[a-z0-9]+", text))


# ESPN team id -> (country, football-data.co.uk name), reviewed by hand: the
# European cups' clubs whose ESPN id is in no soccer_feed.ESPN_CLUBS table
# (a club not in its league this season, or one ESPN names apart). Proposed
# by name within the club's country (the same name after accents, case and
# punctuation; then with a prefix, suffix or city added or dropped), each
# checked by hand against the seasons football-data.co.uk has the club in; a
# club mapped to None was checked and has no football-data.co.uk league.
# Every ESPN id in neither table is ESPN's own club (unmatched).
CUP_CLUBS = {
    # same name in the club's country (comps_clubs: exact after accents,
    # case and punctuation), each checked
    "574": ("Ireland", "Shelbourne"), "2496": ("Romania", "Dinamo Bucuresti"), "2722": ("Switzerland", "Young Boys"),
    "484": ("Romania", "FCSB"), "536": ("Finland", "MyPa"), "159": ("France", "Bordeaux"),
    "2712": ("Ireland", "Derry City"), "7601": ("Ireland", "Sligo Rovers"), "535": ("Sweden", "Helsingborg"),
    "2554": ("Norway", "Stabaek"), "141": ("Netherlands", "NAC Breda"), "3691": ("Turkey", "Sivasspor"),
    "2990": ("Poland", "Lech Poznan"), "8098": ("Poland", "Ruch Chorzow"), "2559": ("Ireland", "Dundalk"),
    "2564": ("Ireland", "Shamrock Rovers"), "492": ("Switzerland", "Grasshoppers"), "9659": ("Poland", "Slask Wroclaw"),
    "539": ("Turkey", "Gaziantepspor"), "3837": ("Turkey", "Bursaspor"), "9811": ("Norway", "Stromsgodset"),
    "154": ("Netherlands", "Vitesse"), "603": ("Switzerland", "Servette"), "9657": ("Poland", "Piast Gliwice"),
    "2718": ("Denmark", "Esbjerg"), "3327": ("Norway", "Haugesund"), "17519": ("Austria", "St. Polten"),
    "9682": ("Romania", "FC Botosani"), "17862": ("Finland", "SJK"), "3519": ("Portugal", "Belenenses"),
    "4093": ("Poland", "Cracovia"), "12611": ("Romania", "Viitorul Constanta"), "2789": ("Greece", "Panionios"),
    "5890": ("Poland", "Arka Gdynia"), "615": ("Ireland", "Bohemians"), "8219": ("Finland", "TPS"),
    "6840": ("Turkey", "Eskisehirspor"), "557": ("Switzerland", "St. Gallen"), "11175": ("Turkey", "Bursaspor"),
    "810": ("Turkey", "Bursaspor"), "4738": ("Turkey", "Karabukspor"), "18321": ("Turkey", "Osmanlispor"),
    # a prefix, suffix or the city added or dropped, each checked by hand
    "502": ("Finland", "HJK"), "488": ("Poland", "Wisla"), "565": ("Austria", "Grazer AK"),
    "989": ("Switzerland", "Basel"), "487": ("Finland", "Haka"), "3024": ("Switzerland", "Thun"),
    "5252": ("Ireland", "Cork City"), "3019": ("Switzerland", "Zurich"), "555": ("Poland", "Legia"),
    "238": ("Italy", "Chievo"), "4100": ("Poland", "Zaglebie"), "6741": ("Ireland", "Drogheda"),
    "5260": ("Romania", "CFR Cluj"), "577": ("Poland", "Polonia Warszawa"), "8160": ("Finland", "Inter Turku"),
    "3713": ("Portugal", "Pacos Ferreira"), "7588": ("Ireland", "St. Patricks"), "2546": ("Denmark", "Odense"),
    "3076": ("Switzerland", "Sion"), "3791": ("Russia", "Amkar"), "7640": ("Switzerland", "Luzern"),
    "11152": ("Greece", "Olympiakos Volou"), "7944": ("Sweden", "Orebro"), "1960": ("Russia", "Vladikavkaz"),
    "545": ("Romania", "FC Rapid Bucuresti"), "2942": ("Romania", "Otelul"), "593": ("Russia", "FK Anzi Makhackala"),
    "11485": ("Austria", "Admira"), "1032": ("Belgium", "Lokeren"), "3698": ("Portugal", "Academica"),
    "17537": ("Romania", "Astra"), "6215": ("Romania", "Pandurii"), "12603": ("Romania", "Petrolul"),
    "2578": ("Greece", "Xanthi"), "12504": ("Denmark", "Esbjerg"), "17499": ("Belgium", "Waregem"),
    "3030": ("Sweden", "AIK"), "12654": ("Austria", "Grodig"), "11505": ("Poland", "Jagiellonia"),
    "8544": ("Sweden", "Norrkoping"), "18320": ("Romania", "Poli Iasi"), "6848": ("Greece", "Giannina"),
    "3708": ("Netherlands", "Heracles"), "5043": ("Sweden", "Ostersunds"), "3612": ("Belgium", "Oostende"),
    "7672": ("Switzerland", "Lugano"), "2986": ("Denmark", "Aalborg"), "602": ("Norway", "Odd"),
    "6754": ("Greece", "Larisa"), "7589": ("Ireland", "UC Dublin"), "3885": ("Finland", "Lahti"),
    "4495": ("Finland", "Honka"), "5967": ("Romania", "Vaslui"), "3634": ("Sweden", "Gefle"),
    "11450": ("Romania", "Gaz Metan Medias"), "5113": ("Finland", "JJK Jyvaskyla"),
    # no venue country on ESPN: matched by name in the club's country, checked
    "7703": ("Switzerland", "Lausanne"), "2782": ("Greece", "Aris"), "7425": ("Russia", "Kuban"),
    "8169": ("Finland", "KuPS"), "4509": ("Finland", "Mariehamn"), "4401": ("Finland", "VPS"),
    "8131": ("Poland", "Jagiellonia"),
    "17881": ("Romania", "Targu Mures"), "18330": ("Turkey", "Akhisar Belediyespor"), "19248": ("Finland", "Ilves"),
    "17578": ("Switzerland", "Grasshoppers"), "20297": ("Ireland", "Shelbourne"),
    # ESPN's second id for a club, or a name football-data.co.uk shortens, checked
    "11551": ("Switzerland", "Lausanne"), "20032": ("Switzerland", "Servette"), "21005": ("Poland", "Rakow"),
    "17368": ("Russia", "Ufa"),
    "8180": ("Poland", "Gornik Z."),           # its one cup season, 2018: football-data.co.uk's name then
}
# Checked and NOT matched - ESPN's id stays ESPN's own (reported as unmatched).
CUP_CLUBS_NOT = {
    "17497": "Lincoln FC is Gibraltar's Lincoln Red Imps, not England's Lincoln City",
    "8089": "Universitatea Craiova: its cup seasons (2017-18, 2025-26) fall under two football-data.co.uk names "
            "(U Craiova, Univ. Craiova) and one ESPN id can map to one",
    "8085": "FC Timisoara (to 2012) and football-data.co.uk's Poli Timisoara (2013-2017) are not shown to be one club",
    "11045": "'Spartak': two Spartaks in football-data.co.uk's Russia",
    "8258": "'Inter': no country on ESPN's venues; Inter of Italy is ESPN's 110",
    "2508": "Tampere United folded in 2011; football-data.co.uk's Finland starts in 2012",
}


def feed_clubs():
    """soccer_feed's reviewed ESPN tables, by id: {id: (country, fd name)}."""
    import soccer_data as sd
    import soccer_feed as sfeed
    out = {}
    for lg, table in sfeed.ESPN_CLUBS.items():
        meta = sd.ALL_LEAGUES.get(lg)
        if meta is None:
            continue
        for tid, (_, fd) in table.items():
            out.setdefault(str(tid), (meta.country, fd))
    return out


def club_map(extra=None):
    """ESPN team id -> soccer_elo club key ("<country>|<fd name>"): the
    feed's reviewed tables by id, then CUP_CLUBS (None there: checked, no
    football-data.co.uk club)."""
    import soccer_elo as se
    out = {tid: se.club_key(c, n) for tid, (c, n) in feed_clubs().items()}
    for tid, v in dict(CUP_CLUBS, **(extra or {})).items():
        if v is None:
            out.pop(str(tid), None)
        else:
            out[str(tid)] = se.club_key(*v)
    return out


def espn_key(tid):
    return f"espn|{tid}"


def comp_games(rows, ids=None, countries=None):
    """ESPN's events as soccer_elo `games` rows (a DataFrame): every event
    with a final score at 90 minutes, or a final after extra time (rated on
    its final score, scored by no test), or still to play (no score). A cup
    club is its football-data.co.uk key where `ids` maps it, else ESPN's;
    a league club is always ESPN's. Columns beyond soccer_elo's: comp,
    event_id, season, kickoff, y (0 home, 1 draw, 2 away at 90 minutes, or
    None), final (bool), names."""
    import pandas as pd
    ids = ids or {}
    countries = countries if countries is not None else home_countries(rows)
    out = []
    for r in rows:
        meta = COMPS[r["comp"]]
        cup = meta.kind == "cup"
        s90, fin = result90(r), final_score(r)
        if fin is None and r.get("state") == "post":
            continue                                  # postponed, abandoned, cancelled: not a result
        score = s90 or fin
        y = None if s90 is None else (0 if s90[0] > s90[1] else 1 if s90[0] == s90[1] else 2)
        key = (lambda t: ids.get(t) or espn_key(t)) if cup else espn_key
        out.append({
            "day": uk_day(r["kickoff_utc"]), "kind": "cup" if cup else "espn", "league": r["comp"],
            "home": key(r["home_id"]), "away": key(r["away_id"]),
            "hg": None if score is None else score[0], "ag": None if score is None else score[1],
            "neutral": str(r.get("neutral")) in ("True", "true"),
            "home_country": countries.get(r["home_id"]) if cup else meta.country,
            "away_country": countries.get(r["away_id"]) if cup else meta.country,
            "tier": 1, "comp": r["comp"], "event_id": r["event_id"], "season": _int(r.get("season")),
            "kickoff": r["kickoff_utc"], "y": y, "final": fin is not None,
            "home_name": r.get("home"), "away_name": r.get("away"),
            "home_id": r["home_id"], "away_id": r["away_id"], "phase": r.get("phase"),
        })
    return pd.DataFrame(out)


def index(root=DATA):
    p = root / "index.json"
    return json.loads(p.read_text()) if p.exists() else {}


def coverage(root=DATA):
    """Per competition: the seasons on file with their finals, from the
    sync's index - {code: {season: finals}}, and why where it has none."""
    idx = index(root)
    out = {}
    for c, m in COMPS.items():
        s = idx.get(m.slug) or {}
        out[c] = {"seasons": {int(k): v.get("finals", 0) for k, v in s.items() if k.isdigit()},
                  "error": (idx.get("_errors") or {}).get(m.slug)}
    return out


# ------------------------------------------------------------------ main stage

import re as _re

_QUALIFYING = _re.compile(r"qualif|preliminary")
_QUAL_PLAYOFF = _re.compile(r"^play-?offs?(-round)?$")
_LIB_KO = {"round-of-16", "quarter-finals", "quarterfinals", "semi-finals", "semifinals", "final", "finals"}


def is_main(r):
    """A cup's main stage: its group or league phase and the knock-out
    rounds after it - not the qualifying rounds (ESPN's phases with
    "qualif" or "preliminary", and the qualifying play-off round: a phase
    named play-off(s)(-round) before October of the season's first year).
    A league's every match is its main stage."""
    if COMPS[r["comp"]].kind != "cup":
        return True
    phase = str(r.get("phase") or "")
    if r["comp"] == "LIB":
        # its group stage and the knock-out rounds after it; never the
        # play-offs or first, second and third stages before it (in February)
        return phase.startswith("group-stage") or phase in _LIB_KO
    if _QUALIFYING.search(phase):
        return False
    if _QUAL_PLAYOFF.match(phase) and str(r["kickoff_utc"])[:7] < f"{_int(r.get('season'))}-10":
        return False
    return True


def all_games(matches, rows, ids=None, countries=None):
    """soccer_elo's `games`: football-data.co.uk's results (every league)
    and ESPN's events (`rows`, load_history's), one frame - ESPN's with
    their comp, season, y (the 90-minute result) and main (is_main)."""
    import pandas as pd
    import soccer_elo as se
    dom = se.domestic_games(matches[matches["result"].notna()])
    esp = comp_games(rows, ids, countries)
    if len(esp):
        esp["main"] = [is_main({"comp": c, "phase": p, "kickoff_utc": k, "season": s})
                       for c, p, k, s in zip(esp["comp"], esp["phase"], esp["kickoff"], esp["season"])]
        # a cup final is on a neutral ground (ESPN does not flag it)
        # - a one-match final: the Libertadores' two-legged finals (to 2018)
        # were home and away
        one = esp[esp["phase"].astype(str).isin(["final", "finals"])].groupby(["comp", "season"]).size()
        single = {k for k, n in one.items() if n == 1}
        esp.loc[[p in ("final", "finals") and (c, s) in single
                 for p, c, s in zip(esp["phase"].astype(str), esp["comp"], esp["season"])], "neutral"] = True
    dom = dom.assign(comp=None)
    out = pd.concat([dom, esp], ignore_index=True)
    return out
