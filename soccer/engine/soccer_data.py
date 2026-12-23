"""Soccer data: every league football-data.co.uk carries with results AND
prices over past seasons - its 22 European divisions and its 16 "extra"
leagues - and the fixtures still to be played.

Snapshotted into soccer/data/ so history never depends on the network: a
sync refreshes the current season and keeps what is already on file.
Everything else in the soccer engine reads the snapshot through the
loaders below.

THE TEN AND ALL. LEAGUES, TOP and COUNTRY_TOP are the ten divisions the
model and the app ran on first (the top five leagues and their second
tiers), exactly as before. ALL_LEAGUES is every league this module knows
(38), each measured (soccer_leagues). sync() fetches all 38;
load_matches() and load_fixtures() return the ten unless asked for
leagues="all" (or a list of codes), so code that asks for nothing sees
what it saw before. The live pipeline asks for "all": the model trains on
every measured league (soccer_leagues.MODEL_LEAGUES - RUS's matches train
the extra leagues' regression even while RUS is not shown) and the pick's
weights pool every league priced the same way, so a frame without one of
the 38 would give numbers nobody measured (soccer_model refuses it).

WHY THE SECOND TIERS. Three teams come up into each top league every
summer. A rating that met them for the first time in August would have to
guess; one that watched them win the Championship has seen them play. The
second tiers are rated, never predicted.

THE MARKET, TWICE. football-data.co.uk records two prices for every match
in its 22 European divisions:
  pre-match  collected on Friday afternoon for weekend games and Tuesday
             afternoon for midweek ones - the same moment its fixtures file,
             which this engine predicts from, is published with odds
  closing    the last price before kickoff (from 2012-13 for Pinnacle, from
             2019-20 for the market average)
The model is measured and blended against the PRE-MATCH price, because that
is the price it will actually have when it picks. Closing is kept to show
how much the market still moved after the pick was made.
PINNACLE, STALE SINCE 23/07/2025. football-data.co.uk (data.php, read
2026-10-29): since that day Pinnacle's odds are "systematically out of date
relative to odds for other bookmakers, including both the pre-closing and
closing odds", "should be used with caution", and are no longer in its
averages and maxima. So ps_* and psc_* after PINNACLE_STALE_FROM are
present but stale, not merely incomplete (2025-26 has them for 23-55% of a
main division's matches, 2025 for 26-97% of an extra league's; 2026-27 for
none), and must not be used for measurement after that date. They are
kept as football-data has them; the avg_*/avgc_* market prices are not
affected.

THE REGISTRY. ALL_LEAGUES[code] = League(name, country, tier, odds_key,
kind, fd_code, fd_leagues, calendar, espn); the first four fields are
LEAGUES' own, so code written against LEAGUES reads ALL_LEAGUES unchanged.
  kind        "main": one CSV per season, mmz4281/{yyzz}/{fd_code}.csv
              "extra": one CSV holding every season, new/{fd_code}.csv
  fd_leagues  an extra file's League values that belong to the league
  calendar    "aug-may" (July onwards is the new season) or "calendar-year";
              the CURRENT calendar - it dates a fixture, which carries no
              season of its own (history keeps football-data's label)
  espn        ESPN's league code, where ESPN knows the league (probe of
              2026-10-29: its events Oct 26-Nov 8 in brackets; "2025
              clubs" - ESPN still lists last season's clubs and no games)

  code  league              country      tier calendar  espn
  E0    Premier League      England       1   aug-may   eng.1
  E1    Championship        England       2   aug-may   eng.2 (36)
  E2    League One          England       3   aug-may   eng.3 (20)
  E3    League Two          England       4   aug-may   eng.4 (15)
  EC    National League     England       5   aug-may   eng.5 (25)
  SC0   Premiership         Scotland      1   aug-may   sco.1 (16)
  SC1   Championship        Scotland      2   aug-may   sco.2 (11)
  SC2   League One          Scotland      3   aug-may   sco.3 (0: 2025 clubs)
  SC3   League Two          Scotland      4   aug-may   sco.4 (0: 2025 clubs)
  SP1   La Liga             Spain         1   aug-may   esp.1
  SP2   Segunda Division    Spain         2   aug-may   esp.2 (22)
  I1    Serie A             Italy         1   aug-may   ita.1
  I2    Serie B             Italy         2   aug-may   ita.2 (30)
  D1    Bundesliga          Germany       1   aug-may   ger.1
  D2    2. Bundesliga       Germany       2   aug-may   ger.2 (18)
  F1    Ligue 1             France        1   aug-may   fra.1
  F2    Ligue 2             France        2   aug-may   fra.2 (20)
  N1    Eredivisie          Netherlands   1   aug-may   ned.1 (18)
  B1    Pro League          Belgium       1   aug-may   bel.1 (19)
  P1    Primeira Liga       Portugal      1   aug-may   por.1 (19)
  T1    Super Lig           Turkey        1   aug-may   tur.1 (21)
  G1    Super League        Greece        1   aug-may   gre.1 (14)
  ARG   Liga Profesional    Argentina     1   calendar  arg.1 (33)
  AUT   Bundesliga          Austria       1   aug-may   aut.1 (12)
  BRA   Serie A             Brazil        1   calendar  bra.1 (22)
  CHN   Super League        China         1   calendar  chn.1 (8)
  DNK   Superliga           Denmark       1   aug-may   den.1 (13)
  FIN   Veikkausliiga       Finland       1   calendar  fin.1 (0: no clubs)
  IRL   Premier Division    Ireland       1   calendar  irl.1 (0: no clubs)
  JPN   J1 League           Japan         1   aug-may   jpn.1 (20)
  MEX   Liga MX             Mexico        1   aug-may   mex.1 (19)
  NOR   Eliteserien         Norway        1   calendar  nor.1 (16)
  POL   Ekstraklasa         Poland        1   aug-may   - (pol.1 is a 404)
  ROU   SuperLiga           Romania       1   aug-may   rou.1 (0: 2025 clubs)
  RUS   Premier League      Russia        1   aug-may   rus.1 (16)
  SWE   Allsvenskan         Sweden        1   calendar  swe.1 (24)
  SWZ   Super League        Switzerland   1   aug-may   sui.1 (0: 2025 clubs)
  USA   MLS                 USA           1   calendar  usa.1 (44)
(odds_key, The Odds API's sport key, is set for the five top leagues only.)

TWO SHAPES OF FILE.
  main   results, half-time score, shots, shots on target, corners, cards
         (all 22 divisions since 2017-18; EC 2025-26 has no shots or
         corners - its half-time score and cards are there),
         pre-match AND closing prices, over/under 2.5. Read by parse().
  extra  Country, League, Season, Date, Time, Home, Away, HG, AG, Res, then
         CLOSING prices only: PSC*, MaxC*, AvgC*, BFEC*, B365C* (RUS has no
         BFEC/B365C). UTF-8 with a BOM, padded names ("Liga Profesional ",
         " J1 League", "Denmark "), every season since 2012 (CHN since 2014).
         No statistics, no over/under, no pre-match price. Read by
         parse_extra(), into the same columns: AvgC* -> avgc_*, PSC* ->
         psc_*, and since 2026-12-23 BFEC* -> bfec_* (E1-11); every
         pre-match column stays empty. MaxC* and B365C* are not kept, as for
         the main divisions (no column takes them).
  Their fixtures, new_league_fixtures.csv, carry PRE-MATCH prices (PS*,
  Max*, Avg*, BFE*, B365*, collected at the main fixtures' Friday/Tuesday
  moments), read into avg_*/max_*/ps_*/b365_*. So an extra league's
  history prices only the close while a live pick would have the
  pre-match price: the two are different prices, never one column.

SEASONS. The engine names a season by the year it starts. An extra file's
Season reads "2012/2013" (-> 2012) or "2012" (-> 2012); that label is
football-data's and history keeps it (season_label). A fixture has no
label and gets its league's calendar (season_for). What the labels hold:
  JPN  calendar years to 2025, then "2026/2027" from August 2026 (the J1
       League moved to an autumn-spring season; the half-season tournament
       of Feb-Jun 2026 is not in the file). Its calendar is aug-may now.
  ARG  "2012/2013", "2013/2014", then "2014" (Aug-Dec), "2015", "2016"
       (Feb-May) AND "2016/2017" - both start in 2016, so season 2016 holds
       both (Feb 2016 - Jun 2017, 692 matches) - "2017/2018" to
       "2019/2020", and calendar years from "2020" (the Oct 2020 - Jan 2021
       cup). Since 2021 every ARG season is two competitions.
  Out of season order: one match. ARG 2013/2014's Boca Juniors v Velez
  Sarsfield was played on 29/01/2015, after season 2014's matches. A
  walk-forward must cut its training on dates, not on season numbers.
THE TWO OTHER LEAGUE VALUES.
  ARG "Copa De La Liga Profesional" (2020-2024) is part of ARG's season,
       not a league of its own: the same clubs as that year's Liga
       Profesional (2021 26 of 26, 2022 28 of 29, 2023 and 2024 28 of 28;
       2020's cup had the 24 clubs of 2019/2020), priced the same way, and
       how the top flight ran those years - a cup-format half and a league
       half of one season (from 2025 football-data calls both halves "Liga
       Profesional"). Its knockout rounds are in it (2022: 14-17 matches a
       club); a semi-final or final may be at a neutral ground, which the
       file does not mark.
  SWZ "Challenge League" is not a second tier's season: two rows, Thun v
       Sion 27/05/2021 and Sion v Thun 30/05/2021, the 2020-21 promotion /
       relegation play-off. SWZ's play-offs of 2018-19, 2019-20 and
       2021-22 to 2023-24 are filed as "Super League", so this one is
       filed under SWZ with them (PLAY_OFF_ONLY): at most four rows of that
       label a season; more would be a Challenge League season, which is
       left out, counted in parse_extra's `skipped` and logged by sync.
PLAY-OFFS. The main divisions' files leave play-offs out (no club in the
22 divisions' snapshot has fewer than five matches in a season). The extra
files keep them, under the top flight's label:
  promotion / relegation play-offs against second-tier clubs - AUT 2, CHN
    2, DNK 3, FIN 10, IRL 12, JPN 3, NOR 12, ROU 10, RUS 10, SWE 12 and SWZ
    6 seasons (league-seasons in the probe with a club of 1-4 matches).
    The lower club plays one to four matches of that league-season and
    usually has no history in it (none at all if it was never promoted
    before). In JPN (2018, 2019, 2022), IRL (2012-2016, 2018-2021), FIN
    2022 and ROU 2015-16 the file also holds the earlier play-off rounds,
    where two second-tier clubs meet (Omiya Ardija v Verdy 25/11/2018;
    Bray v Galway 31/10/2020).
  inside a season's own format: MLS Cup, Liga MX's liguilla, ARG's
    knockout rounds, and the split-season phases of B1, G1 and SC0.
None of them is marked as a play-off in the file; a later step that wants
them apart can tell them by date (after the season's last regular round)
or by a club's match count.

POINT IN TIME, THE CLOCK. A kickoff is a moment: football-data.co.uk gives
the date and the UK clock time (Europe/London) for EVERY league, the extra
ones included - not the league's local clock, not UTC. It is converted to
UTC once, here (kickoff_utc). Main seasons before 2019-20 carry no time;
those matches sort by date. Three readings are possible - the UK clock,
UTC, the league's own clock - and what the league probe of 2026-10-29 shows
(tests/test_soccer_leagues.py; every match it holds of a league in the
other source's span, paired by club names, score and day) rules out the
other two as follows:
  ESPN's UTC kickoffs, Oct 26 - Nov 8 (this season's results and the
  fixtures; 69 matches): ARG 3/3, BRA 12/12, DNK 1/1, MEX 1/1, SWE 8/8,
    USA 14/14, E2 5/5, E3 2/2, EC 12/12, SC0 6/6, SC1 1/1, P1 1/1, T1 3/3
    to the minute on the UK clock; the league's own clock gets none of
    them right outside the UK's zone (Portugal shares it). The window is
    after the UK's clocks went back on 25/10/2026, when the UK clock IS
    UTC: ESPN rules out the league's own clock, not UTC.
  fixturedownload.com's UTC kickoffs, the finished matches of 2025 and
  2026, most of them in British Summer Time: USA 890/906, N1 347/350, P1
    303/304, T1 380/385, SC0 60/60 to the minute on the UK clock. Read as
    UTC, 2 of USA's 756 summer kickoffs agree and 2 of T1's 223 (the two
    T1 matches of 14/09/2025 football-data has an hour early); read as the
    local clock, none outside the UK's zone. The rest are minutes - late
    starts - and the repeated hour below. This rules out UTC for USA, N1,
    P1, T1 and SC0.
  the UK's clock changes, 2012-2026: a league keeps its kickoff times on
    its own clock, so across each change (21 days either side, where the
    league's own clock holds still or changes at the same moment) the
    file's times move as the reading predicts - on the UK clock by the
    UK's hour where the league's clock holds still (ARG, BRA, CHN, JPN,
    MEX, RUS, T1) and not at all where it changes with the UK's (Europe);
    as UTC they would move the other way. The UK clock fits better than
    UTC in 331 of 341 windows, UTC better in 5 (ARG 2, FIN 1, JPN 2), and
    every league but USA, whose clock changes on other days, has windows
    (those no UTC source overlaps: AUT 27/27, CHN 18/20, FIN 3/4, IRL
    21/21, JPN 23/28, NOR 19/19, POL 27/27, ROU 27/27, RUS 26/26, SWZ
    27/27, B1 2/2, G1 2/2, SC2 2/2, SC3 2/2). Outside Europe it also fits
    better than the league's own clock in 111 of 120 windows, worse in 4
    (ARG 24/26, BRA 9/9, CHN 18/20, JPN 23/28, MEX 8/8, RUS 26/26, T1
    3/3); the rest are ties. This rules out UTC for every league in the
    probe but USA (fixturedownload does it there).
  each extra league's whole history: on the UK clock 98.5-100% of
    kickoffs fall at 11:00-22:59 local time (read as the local clock: MEX
    9%, USA 19%, JPN 35%, ARG and BRA 57%, CHN 78%, RUS 93%), and the local
    kickoff times are more alike between summer and winter on the UK clock
    than read as UTC, in all 16 (overlap UK/UTC: POL .94/.10, IRL .94/.07,
    MEX .93/.23, AUT .92/.12 ... JPN .54/.43, BRA .64/.58, ARG .58/.54).
  NOT SETTLED BY A SOURCE: for AUT, FIN, NOR, POL, ROU and SWZ (no UTC
  source in the probe; their clocks change with the UK's, so the clock
  changes cannot tell the two apart) the UK clock is told from UTC but not
  from the league's own clock, one or two hours ahead all year. They are
  read as the UK clock because they are the same file as DNK and SWE (and
  every other extra league), where ESPN does tell them apart. B1 and G1
  are the main divisions' file, settled by N1, P1 and T1.
  THE REPEATED HOUR. 01:00-01:59 on the last Sunday of October happens
  twice on the UK clock and football-data writes both as 01:xx: 52 extra
  league matches (ARG 4, BRA 9, MEX 27, USA 12), none in the main
  divisions' probe. They are read as the first pass, the earlier moment,
  so a kickoff is never placed after the real one: of the five MLS
  matches at "01:30" on 25/10/2026, fixturedownload has three at 00:30
  UTC and two at 01:30. The skipped hour of a March night (one match, USA
  2023-03-26 01:30) reads as GMT.

MATCH IDS. match_id(league, date, home, away), with football-data's own
date - the UK date of the kickoff, in every league, as its clock is the
UK's - and its own club names: the existing ten keep their ids, a fixture
and its result share one, and soccer_feed's uk_date ids agree (its
uk_date is the kickoff's date in Europe/London). Ids are unique within
every league in the probe. Two clubs are spelled two ways in one league:
ARG "Colon Santa FE" / "Colon Santa Fe" and NOR "Ham-Kam" / "HamKam". The
slug is the same (so are the ids); the names are kept as written - the
club tables are where they are joined.

CLUB NAMES, ONE PER CLUB. football-data.co.uk's newest midweek rows have
spelled clubs differently from the rest of their season: the fixtures and
results of 3-4 November 2026 (snapshot of 2026-11-05, commit f56e283) had
"Sheffield Utd" in E1 (14 matches as "Sheffield United"), "Oxford Utd" in
E2 (13 as "Oxford") and "KV Mechelen" in B1 (9 as "Mechelen"); the site
put its usual names back a day later. A second spelling splits one club in
two - two ratings, two table rows, two forms, a match id the feed does not
share - so the loaders (load_matches, load_fixtures) put every club under
one name per league: canonical_clubs. The snapshot keeps the site's own
spelling (a sync compares what it downloads with what is on file, and a
later correction by the site rewrites the season as usual).
Conservative - only names PROVEN to be one club:
  ALIASES    the spellings seen and checked (above), per league.
  learned    (learned_aliases) in one league-season, a name with 1-4 matches
             beside exactly one NAMESAKE with a season's worth (5 or more
             and at most 4 behind the median club, in a season whose
             median club has 10 or more): the same words
             once "Utd" reads "United" and case, accents and punctuation go
             ("Sheffield Utd" / "Sheffield United", "Ham-Kam" / "HamKam"),
             or the namesake's words with a club-form word added to the
             thin name ("Oxford Utd" / "Oxford", "KV Mechelen" /
             "Mechelen"; never the other way round: a thin "Galway" is not
             "Galway United"). Refused where the two ever meet (one club
             cannot play itself), play on the same day in that season (one
             club plays once a day), the thin name has a season's worth of
             its own in the league (5 or more matches: a club of its own),
             or two namesakes qualify.
  Over the snapshot of 2026-11-10 the learned rule finds nothing in any
  league-season (its 126 thin names are promotion play-off clubs and the
  like, none beside a namesake), so no measured season changes; on the
  snapshot of 2026-11-05 it finds the three above. The two same-slug
  spellings of 2022-2023 (Colon, HamKam) are not thin in their seasons, so
  they stay apart, as they were when every league was measured.
A renamed match gets its id from the one name, so a fixture and its result
share it again; the same match under both names is kept once (its result).

THE SNAPSHOT. soccer/data/matches/{league}/{season}.csv.gz: one file per
league and season, gzip with mtime 0, written only when its CSV text
changes. A sync rewrites the seasons that changed and nothing else, so git
history grows by those, not by every match since 2005 on every run.
fixtures.csv stays one file, all leagues in it. Until 2026-10-29 the ten
lived in one matches.csv.gz rewritten on every sync; migrate() moved it,
and load_matches() returned the same frame from both (checked on the
day). The files of E2 E3 EC SC0-SC3 N1 B1 P1 T1 G1 for 2025 and 2026, and
of the extra leagues for every season, were seeded from the league probe's
downloads (soccer/engine/migrate_snapshot.py) until the runner's own sync
replaces them; the new divisions' seasons before 2025 arrive with the
runner's next full sync.

SYNC. Every league in ALL_LEAGUES unless told otherwise:
  main   this season (and last season in July and August, so late
         corrections land), or every season since 2005-06 with full=True.
         A 404 or an empty body is "not published": skipped, never blanked.
  extra  the league's one file, every run: the latest two seasons on file
         and any after them (so a postponed match or a correction of the
         season just finished lands, as the ARG row of 29/01/2015 would
         have), every season when none is on file, or with full=True. An
         unchanged season is not rewritten.
  fixtures.csv and new_league_fixtures.csv: each replaces the rows of the
         leagues it was asked for; every other league's rows, and those of
         a file that fails, stay as they are on file.
A failed or unreadable download (an HTML page, a body cut off part-way
through a row), a file with no rows, or a season that comes back with
fewer matches than are on file keeps what is on file and is listed under
KEPT ON FILE; it never costs the run the other files.
  new_league_fixtures.csv: a row whose Country/League is not a registered
         league is logged with its label and count (sync_matches does the
         same for the history files). Where the file holds such rows and a
         league asked for gets none, the league was probably renamed: its
         rows on file are kept and it is listed under KEPT ON FILE, rather
         than its fixtures vanishing without a line in the log. (A league
         with no fixtures while every label is placed is simply between
         rounds or out of season.)
THE FAILURE BUDGET. With 38 leagues a sync makes 40 requests, each allowed
120 s: an outage that times every one out would hold a run for 80 minutes,
past a posting day's kickoffs. So a sync stops asking after FAILS_IN_A_ROW
(3) downloads failing in a row or DOWNLOAD_BUDGET (300 s) in all, as
soccer_feed does (STRAIGHT_FAILS, FETCH_BUDGET): every file not yet asked
for keeps what is on file and is listed under KEPT ON FILE. Both fixtures
files are fetched first - they are what a posting day's run needs (its
prices) - then the history files. A 404, an empty body or a page that is
not the CSV is an answer, not a failure: only a download that raised (a
timeout, a refused connection, a 5xx) counts towards the three.

STALE OR THIN, AT THE PROBE. football-data's Russia file stops at
2026-08-02 (round 2 of 2026-27) while ESPN lists rus.1 matches through
November, and its 2025-26 has closing averages for 67% of matches. ESPN
has no current schedule for FIN, IRL, ROU, SWZ, SC2 or SC3 and no POL at
all.
"""

import csv
import gzip
import io
import re
import sys
import time
import unicodedata
from collections import Counter, defaultdict, namedtuple
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

SOCCER = Path(__file__).resolve().parents[1]
DATA = SOCCER / "data"
MATCHES = DATA / "matches"                  # {league}/{season}.csv.gz
LEGACY_MATCHES = DATA / "matches.csv.gz"    # the single file of before (migrate)
FIXTURES = DATA / "fixtures.csv"

SITE = "https://www.football-data.co.uk"
SEASON_URL = SITE + "/mmz4281/{code}/{league}.csv"
FIXTURES_URL = SITE + "/fixtures.csv"
EXTRA_URL = SITE + "/new/{code}.csv"
EXTRA_FIXTURES_URL = SITE + "/new_league_fixtures.csv"
UK = ZoneInfo("Europe/London")
FIRST_SEASON = 2005          # 2005-06: the first season with market averages
PINNACLE_STALE_FROM = "2025-07-23"   # ps_*/psc_* stale from this date (module notes)
# The failure budget (module notes): a sync stops asking after this many
# downloads failing in a row, or once it has spent this many seconds.
FAILS_IN_A_ROW = 3
DOWNLOAD_BUDGET = 300

# code: (name, country, tier, The Odds API sport key)
LEAGUES = {
    "E0": ("Premier League", "England", 1, "soccer_epl"),
    "SP1": ("La Liga", "Spain", 1, "soccer_spain_la_liga"),
    "I1": ("Serie A", "Italy", 1, "soccer_italy_serie_a"),
    "D1": ("Bundesliga", "Germany", 1, "soccer_germany_bundesliga"),
    "F1": ("Ligue 1", "France", 1, "soccer_france_ligue_one"),
    "E1": ("Championship", "England", 2, None),
    "SP2": ("Segunda División", "Spain", 2, None),
    "I2": ("Serie B", "Italy", 2, None),
    "D2": ("2. Bundesliga", "Germany", 2, None),
    "F2": ("Ligue 2", "France", 2, None),
}
TOP = [code for code, meta in LEAGUES.items() if meta[2] == 1]
COUNTRY_TOP = {meta[1]: code for code, meta in LEAGUES.items() if meta[2] == 1}

# Every league (the module's notes). The first four fields are LEAGUES' own.
League = namedtuple("League", "name country tier odds_key kind fd_code fd_leagues calendar espn")


def _main(code, name, country, tier, espn, odds_key=None):
    return code, League(name, country, tier, odds_key, "main", code, (), "aug-may", espn)


def _extra(code, name, country, fd_leagues, calendar, espn):
    return code, League(name, country, 1, None, "extra", code, tuple(fd_leagues), calendar, espn)


_TEN_ESPN = {"E0": "eng.1", "SP1": "esp.1", "I1": "ita.1", "D1": "ger.1", "F1": "fra.1",
             "E1": "eng.2", "SP2": "esp.2", "I2": "ita.2", "D2": "ger.2", "F2": "fra.2"}
ALL_LEAGUES = dict([
    # the ten the pipeline runs on (LEAGUES), as they are
    *(_main(code, name, country, tier, _TEN_ESPN[code], key) for code, (name, country, tier, key) in LEAGUES.items()),
    # football-data's other European divisions
    _main("E2", "League One", "England", 3, "eng.3"),
    _main("E3", "League Two", "England", 4, "eng.4"),
    _main("EC", "National League", "England", 5, "eng.5"),
    _main("SC0", "Premiership", "Scotland", 1, "sco.1"),
    _main("SC1", "Championship", "Scotland", 2, "sco.2"),
    _main("SC2", "League One", "Scotland", 3, "sco.3"),
    _main("SC3", "League Two", "Scotland", 4, "sco.4"),
    _main("N1", "Eredivisie", "Netherlands", 1, "ned.1"),
    _main("B1", "Pro League", "Belgium", 1, "bel.1"),
    _main("P1", "Primeira Liga", "Portugal", 1, "por.1"),
    _main("T1", "Süper Lig", "Turkey", 1, "tur.1"),
    _main("G1", "Super League", "Greece", 1, "gre.1"),
    # its extra leagues: country as the file writes it, League values that belong
    _extra("ARG", "Liga Profesional", "Argentina", ["Liga Profesional", "Copa De La Liga Profesional"],
           "calendar-year", "arg.1"),
    _extra("AUT", "Bundesliga", "Austria", ["Bundesliga"], "aug-may", "aut.1"),
    _extra("BRA", "Série A", "Brazil", ["Serie A"], "calendar-year", "bra.1"),
    _extra("CHN", "Super League", "China", ["Super League"], "calendar-year", "chn.1"),
    _extra("DNK", "Superliga", "Denmark", ["Superliga"], "aug-may", "den.1"),
    _extra("FIN", "Veikkausliiga", "Finland", ["Veikkausliiga"], "calendar-year", "fin.1"),
    _extra("IRL", "Premier Division", "Ireland", ["Premier Division"], "calendar-year", "irl.1"),
    _extra("JPN", "J1 League", "Japan", ["J1 League"], "aug-may", "jpn.1"),
    _extra("MEX", "Liga MX", "Mexico", ["Liga MX"], "aug-may", "mex.1"),
    _extra("NOR", "Eliteserien", "Norway", ["Eliteserien"], "calendar-year", "nor.1"),
    _extra("POL", "Ekstraklasa", "Poland", ["Ekstraklasa"], "aug-may", None),
    _extra("ROU", "SuperLiga", "Romania", ["Superliga"], "aug-may", "rou.1"),
    _extra("RUS", "Premier League", "Russia", ["Premier League"], "aug-may", "rus.1"),
    _extra("SWE", "Allsvenskan", "Sweden", ["Allsvenskan"], "calendar-year", "swe.1"),
    _extra("SWZ", "Super League", "Switzerland", ["Super League"], "aug-may", "sui.1"),
    _extra("USA", "MLS", "USA", ["MLS"], "calendar-year", "usa.1"),
])
MAIN = [code for code, meta in ALL_LEAGUES.items() if meta.kind == "main"]
EXTRA = [code for code, meta in ALL_LEAGUES.items() if meta.kind == "extra"]
EXTRA_BY_NAME = {(meta.country, name): code for code, meta in ALL_LEAGUES.items()
                 if meta.kind == "extra" for name in meta.fd_leagues}
# A League value that has only ever been a league's play-off: its rows go
# into that league's season while there are at most `cap` of them in it (a
# play-off is a tie or two); more would be a season of another division,
# left out and counted (module notes, THE TWO OTHER LEAGUE VALUES).
PLAY_OFF_ONLY = {("Switzerland", "Challenge League"): ("SWZ", 4)}

# One name per club (module notes, CLUB NAMES): league -> {the site's other
# spelling: the name it uses for the club the rest of the season}. Each seen
# in the snapshot of 2026-11-05 (commit f56e283) on the fixtures and results
# of 3-4 November 2026, beside a season's worth under the usual name, and
# never meeting it.
ALIASES = {
    "E1": {"Sheffield Utd": "Sheffield United"},      # Preston v Sheffield Utd, 03/11/2026
    "E2": {"Oxford Utd": "Oxford"},                   # Oxford Utd v Reading, 04/11/2026
    "B1": {"KV Mechelen": "Mechelen"},                # Kortrijk v KV Mechelen, 04/11/2026
}
# The learned rule (learned_aliases): in a season whose median club has
# SEASONS_WORTH matches, a thin name has 1 to THIN and its namesake a
# season's worth - more than THIN and no more than THIN behind the median
# (B1's Mechelen had 9 beside its one "KV Mechelen" when the median was
# 10); a name with more than THIN in any season of the league is a club of
# its own.
THIN, SEASONS_WORTH = 4, 10
# Abbreviations read as their word, and the words a club's name may carry
# in front of or after the name the site usually writes ("KV Mechelen",
# "Oxford Utd"): a namesake is the same words, or those words with these.
NAME_WORDS = {"utd": "united"}
CLUB_FORM_WORDS = frozenset({"fc", "afc", "cf", "sc", "kv", "krc", "kaa", "rsc", "sk", "fk", "bk",
                             "if", "ac", "club", "united"})


def league_codes(leagues=None):
    """None -> the ten the pipeline runs on (LEAGUES); "all" -> every league;
    a code or a list of codes -> those."""
    if leagues is None:
        return list(LEAGUES)
    if isinstance(leagues, str):
        return list(ALL_LEAGUES) if leagues == "all" else [leagues]
    return list(leagues)


# The snapshot's columns -> the football-data.co.uk columns that fill them,
# newest name first. The bookmaker averages were "BbAv..." until 2019-20 and
# "Avg..." since; Pinnacle's pre-match price was "PS..." and briefly "P...".
# The extra leagues' files use HG/AG/Res and only the closing columns.
SOURCES = {
    "hg": ["FTHG", "HG"], "ag": ["FTAG", "AG"], "result": ["FTR", "Res"],
    "hthg": ["HTHG"], "htag": ["HTAG"],
    "hs": ["HS"], "as": ["AS"], "hst": ["HST"], "ast": ["AST"],
    "hc": ["HC"], "ac": ["AC"], "hy": ["HY"], "ay": ["AY"], "hr": ["HR"], "ar": ["AR"],
    # pre-match (Friday / Tuesday) prices
    "avg_h": ["AvgH", "BbAvH"], "avg_d": ["AvgD", "BbAvD"], "avg_a": ["AvgA", "BbAvA"],
    "max_h": ["MaxH", "BbMxH"], "max_d": ["MaxD", "BbMxD"], "max_a": ["MaxA", "BbMxA"],
    "ps_h": ["PSH", "PH"], "ps_d": ["PSD", "PD"], "ps_a": ["PSA", "PA"],
    "b365_h": ["B365H"], "b365_d": ["B365D"], "b365_a": ["B365A"],
    "avg_o25": ["Avg>2.5", "BbAv>2.5"], "avg_u25": ["Avg<2.5", "BbAv<2.5"],
    "max_o25": ["Max>2.5", "BbMx>2.5"], "max_u25": ["Max<2.5", "BbMx<2.5"],
    # closing prices
    "avgc_h": ["AvgCH"], "avgc_d": ["AvgCD"], "avgc_a": ["AvgCA"],
    "psc_h": ["PSCH"], "psc_d": ["PSCD"], "psc_a": ["PSCA"],
    "avgc_o25": ["AvgC>2.5"], "avgc_u25": ["AvgC<2.5"],
    # Added 2026-12-23, at the end so every earlier column keeps its place
    # (a season file synced before has none of them; the loader reads them
    # as missing). E1-19: each side's expected goals, which football-data.co.uk
    # began publishing in 2026-27 for some divisions - its method unknown;
    # stored, read by no model until its registered test
    # (experiments/xg_form_test.py) passes. E1-11 (E1-14's part): the Betfair
    # Exchange's pre-match and closing prices, for the closing-price yardstick
    # after Pinnacle went stale; read by no pick.
    "hxg": ["HxG"], "axg": ["AxG"],
    "bfe_h": ["BFEH"], "bfe_d": ["BFED"], "bfe_a": ["BFEA"],
    "bfec_h": ["BFECH"], "bfec_d": ["BFECD"], "bfec_a": ["BFECA"],
}
# The columns the snapshot had before 2026-12-23's additions (above).
COLUMNS_BEFORE_XG = (["match_id", "league", "season", "date", "time", "kickoff", "home", "away"]
                     + list(SOURCES)[:list(SOURCES).index("hxg")])
COLUMNS = (["match_id", "league", "season", "date", "time", "kickoff", "home", "away"]
           + list(SOURCES))
INTEGER = ["season", "hg", "ag", "hthg", "htag", "hs", "as", "hst", "ast",
           "hc", "ac", "hy", "ay", "hr", "ar"]
TEXT = ["match_id", "league", "date", "time", "home", "away", "result"]
FIXTURE_COLUMNS = COLUMNS + ["fetched_at"]


def season_code(season):
    """2026 -> '2627', the season that starts in August 2026."""
    return f"{season % 100:02d}{(season + 1) % 100:02d}"


def season_of(day):
    """The season a date falls in: July onwards is the new one."""
    day = pd.Timestamp(day)
    return day.year if day.month >= 7 else day.year - 1


def season_for(league, day):
    """The season a date falls in for one league, by its calendar (a fixture
    carries no season label of its own)."""
    meta = ALL_LEAGUES.get(league)
    if meta is not None and meta.calendar == "calendar-year":
        return pd.Timestamp(day).year
    return season_of(day)


SEASON_LABEL = re.compile(r"^(\d{4})(?:/(\d{4}))?$")


def season_label(text):
    """An extra file's Season -> the year it starts: '2012/2013' -> 2012,
    '2012' -> 2012; anything else -> None."""
    m = SEASON_LABEL.match(str(text).strip())
    if not m or (m.group(2) and int(m.group(2)) != int(m.group(1)) + 1):
        return None
    return int(m.group(1))


def current_season(today=None):
    return season_of(today or datetime.now(timezone.utc).date())


def parse_date(text):
    """football-data.co.uk writes dd/mm/yy in old files and dd/mm/yyyy since."""
    text = str(text).strip()
    for fmt in ("%d/%m/%Y", "%d/%m/%y"):
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    return None


def kickoff_utc(day, clock):
    """The UK-clock kickoff -> naive UTC timestamp, or NaT with no time. The
    hour the clock repeats in October reads as its first pass (the earlier
    moment); the hour it skips in March as GMT (module notes)."""
    clock = str(clock or "").strip()
    if day is None or ":" not in clock:
        return pd.NaT
    hour, minute = clock.split(":")[:2]
    local = datetime(day.year, day.month, day.day, int(hour), int(minute), tzinfo=UK)
    return pd.Timestamp(local.astimezone(timezone.utc).replace(tzinfo=None))


def _slug(name):
    return "".join(ch for ch in str(name).lower() if ch.isalnum())


def match_id(league, day, home, away):
    return f"{league}-{day:%Y%m%d}-{_slug(home)}-{_slug(away)}"


def _number(text):
    text = str(text).strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _text(body):
    if isinstance(body, bytes):
        try:
            return body.decode("utf-8-sig")
        except UnicodeDecodeError:
            return body.decode("latin-1")
    return body.lstrip("\ufeff")


def _sources(header):
    """SOURCES against one file's header: each column's names the file has,
    newest first (the same answer per row, worked out once per file)."""
    have = set(header)
    return [(column, [n for n in names if n in have]) for column, names in SOURCES.items()]


def _record(league, season, day, clock, home, away, row, sources=None):
    """One match in the snapshot's columns, from one row of a CSV."""
    rec = {
        "match_id": match_id(league, day, home, away),
        "league": league,
        "season": season,
        "date": day.isoformat(),
        "time": clock or None,
        "kickoff": kickoff_utc(day, clock),
        "home": home, "away": away,
    }
    for column, names in (SOURCES.items() if sources is None else sources):
        value = None
        for name in names:
            if row.get(name, "") != "":
                value = row[name]
                break
        if column == "result":
            rec[column] = value if value in ("H", "D", "A") else None
        elif column in INTEGER and value is not None and _number(value) is None:
            rec[column] = value     # unreadable text: frame() blanks and counts it (E1-01)
        else:
            rec[column] = _number(value) if value is not None else None
    # The result is read from the goals: a file whose FTR is missing, or a
    # row with a result but a goal count missing, would otherwise grade a
    # pick against nothing or crash the table.
    hg, ag = (_number(rec["hg"]) if rec["hg"] is not None else None,
              _number(rec["ag"]) if rec["ag"] is not None else None)
    rec["result"] = (None if hg is None or ag is None or hg % 1 or ag % 1
                     else "H" if hg > ag else "A" if hg < ag else "D")
    return rec


def _table(text):
    """A CSV -> its header and its rows as dicts, every cell stripped."""
    reader = csv.reader(io.StringIO(text))
    header = [h.strip().lstrip("\ufeff") for h in next(reader, [])]
    return header, (dict(zip(header, (c.strip() for c in raw))) for raw in reader)


def _rows(text):
    return _table(text)[1]


def parse(body, season=None, leagues=None):
    """One football-data.co.uk CSV of the main divisions (a season file or
    fixtures.csv) -> rows in the snapshot's columns, for the given leagues
    (league_codes; default the ten).

    Read with the csv module, not pandas: old files carry rows longer than
    their header and trailing blank columns, and a parser that skips "bad
    lines" would silently drop real matches."""
    accept = set(league_codes(leagues))
    header, rows = _table(_text(body))
    sources = _sources(header)
    out = []
    for row in rows:
        league, home, away = row.get("Div", ""), row.get("HomeTeam", ""), row.get("AwayTeam", "")
        if league not in accept or not home or not away:
            continue
        day = parse_date(row.get("Date", ""))
        if day is None:
            continue
        out.append(_record(league, season if season is not None else season_for(league, day), day,
                           row.get("Time", ""), home, away, row, sources))
    return out


def parse_extra(body, league=None, skipped=None, seasons=None, since=None):
    """One of football-data.co.uk's extra-league files - new/{CODE}.csv
    (every season, closing prices) or new_league_fixtures.csv (no season,
    pre-match prices) -> rows in the snapshot's columns, for one league or
    every one the file holds; only the given `seasons`, or the seasons from
    `since` on, when asked (a sync skips the rest before reading them). A
    row whose Country/League is not a registered league, a PLAY_OFF_ONLY
    label with more than its cap of rows in a season, or a row whose date
    or season cannot be read, is counted in `skipped` (a Counter) and left
    out."""
    skipped = Counter() if skipped is None else skipped
    wanted = None if seasons is None else set(seasons)
    header, rows = _table(_text(body))
    sources, labelled = _sources(header), "Season" in header
    out, play_offs = [], defaultdict(list)
    for row in rows:
        country, name = row.get("Country", ""), " ".join(row.get("League", "").split())
        home, away = row.get("Home", ""), row.get("Away", "")
        if not (country or name or home or away):
            continue                                   # a blank line
        code = EXTRA_BY_NAME.get((country, name))
        play_off = code is None and (country, name) in PLAY_OFF_ONLY
        if play_off:
            code = PLAY_OFF_ONLY[(country, name)][0]
        if code is None:
            skipped[f"{country} {name}"] += 1
            continue
        if league is not None and code != league:
            continue
        if labelled:
            season = season_label(row.get("Season", ""))
            if season is not None and ((wanted is not None and season not in wanted)
                                       or (since is not None and season < since)):
                continue
            day = parse_date(row.get("Date", ""))
        else:
            day = parse_date(row.get("Date", ""))
            season = None if day is None else season_for(code, day)
        if not home or not away or day is None or season is None:
            skipped[f"{country} {name} (unreadable row)"] += 1
            continue
        rec = _record(code, season, day, row.get("Time", ""), home, away, row, sources)
        (play_offs[(country, name, season)] if play_off else out).append(rec)
    for (country, name, season), recs in play_offs.items():
        if len(recs) <= PLAY_OFF_ONLY[(country, name)][1]:
            out.extend(recs)
        else:
            skipped[f"{country} {name} {season} ({len(recs)} rows: a season, not a play-off)"] += len(recs)
    return out


REQUIRED = ("Div", "Date", "HomeTeam", "AwayTeam")
EXTRA_REQUIRED = ("Country", "League", "Season", "Date", "Home", "Away", "HG", "AG")
EXTRA_FIXTURE_REQUIRED = ("Country", "League", "Date", "Home", "Away")


def looks_right(body, required=REQUIRED):
    """Whether a downloaded body is a football-data.co.uk CSV at all: an
    HTML error page served with a 200 must not replace a good file."""
    head = _text(body).split("\n", 1)[0]
    cells = [c.strip() for c in head.split(",")]
    return all(col in cells for col in required)


# A count the site garbles (HS=12.5, HS=x) is that one cell blanked, never
# the whole run: one such cell stopped ten runs in a row, every Friday price
# slot among them (E1-01). The cells blanked are counted, by column, so the
# run says so; a column that loses more than BLANK_SHARE of a season is
# not believed and the season on file is kept (store_season).
BLANKED = Counter()
BLANK_SHARE = 0.05


def whole(values, column=None, blanked=None):
    """A column as whole numbers (Int64): anything that is not one - text, a
    fraction - blank, and counted in `blanked` (default BLANKED) by column."""
    num = pd.to_numeric(values, errors="coerce")
    bad = num.notna() & (num % 1 != 0)
    num = num.mask(bad)
    lost = int(bad.sum() + (pd.Series(values).notna() & (pd.Series(values).astype(str).str.strip() != "")
                            & pd.to_numeric(values, errors="coerce").isna()).sum())
    if lost:
        (BLANKED if blanked is None else blanked)[column] += lost
    return num.astype("Int64")


def frame(rows, columns=COLUMNS, blanked=None):
    df = pd.DataFrame(rows, columns=columns)
    for c in INTEGER:
        df[c] = whole(df[c], c, blanked)
    df["kickoff"] = pd.to_datetime(df["kickoff"])
    # A price or number column a file does not have at all (E1-19's hxg in a
    # season before 2026-27) is all None: read as missing numbers, as the
    # loader reads it back from the snapshot (NaN, not None).
    for c in df.columns:
        if c in SOURCES and c not in INTEGER and c not in TEXT and df[c].dtype == object and df[c].isna().all():
            df[c] = df[c].astype(float)
    return df


def order(df):
    return df.sort_values(["date", "kickoff", "league", "home"], na_position="first",
                          kind="mergesort").reset_index(drop=True)


# ------------------------------------------------------------- club names

def _words(name):
    """A club name's words, for comparing two spellings: lower case, accents
    and punctuation gone, abbreviations read as their word (NAME_WORDS)."""
    text = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower()
    return [NAME_WORDS.get(w, w) for w in re.findall(r"[a-z0-9]+", text)]


def namesake(thin, thick):
    """How `thin` names the club `thick` names: "same" where the two are one
    spelling apart (the same words, "Sheffield Utd" / "Sheffield United",
    "Ham-Kam" / "HamKam"), "form" where `thin` is `thick`'s words with
    club-form words added in front or after ("KV Mechelen" / "Mechelen",
    "Oxford Utd" / "Oxford" - never the other way round), else None."""
    a, b = _words(thin), _words(thick)
    if not a or not b:
        return None
    if "".join(a) == "".join(b):
        return "same"
    k = len(a) - len(b)
    if k > 0 and ((a[:len(b)] == b and set(a[len(b):]) <= CLUB_FORM_WORDS)
                  or (a[k:] == b and set(a[:k]) <= CLUB_FORM_WORDS)):
        return "form"
    return None


def _sides(df):
    """One row per club per match: league, season, date, club."""
    cols = ["league", "season", "date"]
    return pd.concat([df[cols + ["home"]].rename(columns={"home": "club"}),
                      df[cols + ["away"]].rename(columns={"away": "club"})], ignore_index=True)


def learned_aliases(df):
    """{(league, season): {thin name: its namesake}} - the second spellings
    the rows of `df` prove (module notes, CLUB NAMES): in a league-season
    whose median club has SEASONS_WORTH matches, a name with 1 to THIN
    beside exactly one namesake with a season's worth (more than THIN, no
    more than THIN behind the median; a "same" spelling preferred to a
    "form" one), the two never meeting in `df`,
    never playing on one day that season, and the thin name never more
    than THIN in any season of the league. Fixtures count as matches (the
    site has listed them); a frame of one round proves nothing."""
    if not len(df):
        return {}
    sides = _sides(df)
    sides["season"] = pd.to_numeric(sides["season"], errors="coerce")
    sides = sides.dropna(subset=["season"])
    n = sides.groupby(["league", "season", "club"]).size()
    most = n.groupby(level=["league", "club"]).max()
    out = {}
    for (lg, season), counts in n.groupby(level=["league", "season"]):
        counts = counts.droplevel(["league", "season"])
        median = counts.median()
        if median < SEASONS_WORTH:
            continue
        thick = list(counts.index[(counts > THIN) & (counts >= median - THIN)])
        for name in counts.index[counts <= THIN]:
            if most[(lg, name)] > THIN:
                continue                                 # a club of its own somewhere in the league
            found = [(t, namesake(name, t)) for t in thick]
            same = [t for t, how in found if how == "same"]
            pool = same or [t for t, how in found if how]
            if len(pool) != 1:
                continue                                 # none, or two namesakes: not proven
            club = pool[0]
            pair = df["league"].eq(lg) & (df["home"].eq(name) & df["away"].eq(club)
                                          | df["home"].eq(club) & df["away"].eq(name))
            if pair.any():
                continue                                 # they met: two clubs
            here = sides[(sides["league"] == lg) & (sides["season"] == season)]
            if set(here.loc[here["club"] == name, "date"]) & set(here.loc[here["club"] == club, "date"]):
                continue                                 # both played that day: two clubs
            out.setdefault((lg, int(season)), {})[name] = club
    return out


def canonical_clubs(df, learn_from=None, aliases=ALIASES):
    """`df` with every club under one name per league (module notes, CLUB
    NAMES): `aliases` (per league, every season) and the spellings
    learned_aliases proves on `df` - with `learn_from` beside it, where
    given (the results a fixtures frame is checked against). An alias whose
    two names ever meet in `df` is refused (one club cannot play itself). A
    renamed match gets its id from its names again; the same match under
    both spellings is kept once, with its result where one row has it (the
    other rows keep their index). Returned as it came where no name moves."""
    if not len(df):
        return df
    cols = ["league", "season", "date", "home", "away"]
    seen = df[cols] if learn_from is None or not len(learn_from) else pd.concat(
        [learn_from[cols], df[cols]], ignore_index=True)
    fixed = {}
    for lg, names in (aliases or {}).items():
        for name, club in names.items():
            met = seen["league"].eq(lg) & (seen["home"].eq(name) & seen["away"].eq(club)
                                           | seen["home"].eq(club) & seen["away"].eq(name))
            if not met.any():
                fixed[(lg, None, name)] = club
    learned = {(lg, season, name): club for (lg, season), names in learned_aliases(seen).items()
               for name, club in names.items()}
    variants = {k[2] for k in fixed} | {k[2] for k in learned}
    hit = df.index[df["home"].isin(variants) | df["away"].isin(variants)] if variants else []
    if not len(hit):
        return df
    out = df.copy()
    moved = []
    for i in hit:
        lg, season = out.at[i, "league"], out.at[i, "season"]
        season = None if pd.isna(season) else int(season)
        names = {}
        for side in ("home", "away"):
            name = out.at[i, side]
            names[side] = learned.get((lg, season, name)) or fixed.get((lg, None, name)) or name
        if names["home"] == names["away"] or (names["home"], names["away"]) == (out.at[i, "home"], out.at[i, "away"]):
            continue
        out.at[i, "home"], out.at[i, "away"] = names["home"], names["away"]
        out.at[i, "match_id"] = f"{lg}-{str(out.at[i, 'date'])[:10].replace('-', '')}-{_slug(names['home'])}-{_slug(names['away'])}"
        moved.append(i)
    if not moved:
        return df
    ids = set(out.loc[moved, "match_id"])
    twice = out["match_id"].isin(ids) & out["match_id"].duplicated(keep=False)
    if twice.any():
        rank = out.loc[twice, "result"].notna().astype(int)
        keep = rank.groupby(out.loc[twice, "match_id"]).idxmax()     # the row with a result, else the first
        out = out.drop(index=[i for i in out.index[twice] if i not in set(keep)])
    return out


# ------------------------------------------------------------- the snapshot

def season_path(root, league, season):
    return Path(root) / league / f"{int(season)}.csv.gz"


def seasons_on_file(root, league):
    folder = Path(root) / league
    if not folder.is_dir():
        return []
    return sorted(int(p.name.split(".")[0]) for p in folder.glob("*.csv.gz") if p.name.split(".")[0].isdigit())


def _csv(df):
    return df.to_csv(index=False).encode()


def _write(df, path):
    """gzip with mtime 0 and no file name in it: the same frame is the same
    bytes, so git sees no change."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(_csv(df) if isinstance(df, pd.DataFrame) else df, 9, mtime=0))
    return path


def _on_file(path):
    """The CSV text of one season file, or None."""
    try:
        return gzip.decompress(Path(path).read_bytes())
    except (OSError, EOFError):
        return None


def store_season(root, league, season, rows, log=print, problems=None):
    """One league-season's matches (rows or a frame) -> its file, written
    only when its CSV text changed (compared uncompressed, so another zlib
    never rewrites an unchanged season). A season that comes back with
    fewer matches than are on file is kept as it is (a truncated download
    must not cost history) and reported; to take a shorter season on
    purpose, delete its file and sync. -> "written" | "unchanged" | "kept"."""
    blanked = Counter()
    new = rows if isinstance(rows, pd.DataFrame) else frame(rows, blanked=blanked)
    BLANKED.update(blanked)
    new = order(new.drop_duplicates("match_id", keep="last"))
    path = season_path(root, league, season)
    body, old = _csv(new), _on_file(path)
    if old == body:
        return "unchanged"
    worst = max(blanked.items(), key=lambda kv: kv[1], default=(None, 0))
    if old is not None and len(new) and worst[1] > BLANK_SHARE * len(new):
        if problems is not None:
            problems.append(f"{league} {season}")
        log(f"   {league} {season}: {worst[1]} of {len(new)} '{worst[0]}' cells unreadable; kept what is on file")
        return "kept"
    if blanked:
        log(f"   {league} {season}: blanked unreadable cells - "
            + ", ".join(f"{c} {n}" for c, n in sorted(blanked.items())))
    if old is not None:
        on_file = len(pd.read_csv(io.BytesIO(old), usecols=["match_id"]))
        if len(new) < on_file:
            if problems is not None:
                problems.append(f"{league} {season}")
            log(f"   {league} {season}: {len(new)} matches, FEWER than the {on_file} on file; kept what is on file")
            return "kept"
    _write(body, path)
    return "written"


def migrate(legacy=LEGACY_MATCHES, root=MATCHES, log=print):
    """The single matches.csv.gz of before -> one file per league and season.
    Returns the frame it read."""
    old = load_matches(legacy, aliases=False)        # the site's spelling, as on file
    for (league, season), g in old.groupby(["league", "season"], sort=True):
        store_season(root, league, int(season), g, log=log)
    log(f"   migrated {len(old)} matches into {old.groupby(['league', 'season']).ngroups} season files under {root}")
    return old


# ------------------------------------------------------------- network

def _fetch(url):
    """The body of one file. requests if installed, else urllib."""
    headers = {"User-Agent": "YourSoccer data sync (github.com/Klukemma/YourMMA)"}
    try:
        import requests
        response = requests.get(url, timeout=120, headers=headers)
        if response.status_code == 404:
            return None
        response.raise_for_status()
        return response.content
    except ImportError:
        from urllib.error import HTTPError
        from urllib.request import Request, urlopen
        try:
            with urlopen(Request(url, headers=headers), timeout=120) as handle:
                return handle.read()
        except HTTPError as err:
            if err.code == 404:
                return None
            raise


def cut_off(body):
    """Whether a body stops part-way through a row - no line break at its
    end and a last row with fewer cells than its header: a transfer cut
    short that the transport did not catch. Every file football-data.co.uk
    served the league probe ends its last row with a line break, and each
    row has its header's length. (Old main seasons may hold rows of other
    lengths, so a short row elsewhere is not taken as a cut.) A cut inside
    the last cell of a complete-length row cannot be seen this way; the
    extra-league and fixtures files end every row with blank columns, so
    there it loses nothing."""
    text = _text(body)
    if not text or text.endswith(("\n", "\r")):
        return False
    head, _, rest = text.partition("\n")
    if not rest:
        return False                         # a header and nothing else
    last = text.rstrip("\r\n").rsplit("\n", 1)[-1]
    width = lambda line: len(next(csv.reader([line.rstrip("\r")]), []))
    return width(last) < width(head)


class Budget:
    """The failure budget of one sync (module notes, THE FAILURE BUDGET):
    spent after `fails` downloads failing in a row or `seconds` since it
    began, by `clock` (time.monotonic; a test passes its own)."""

    def __init__(self, fails=FAILS_IN_A_ROW, seconds=DOWNLOAD_BUDGET, clock=time.monotonic):
        self.fails, self.seconds, self.clock = fails, seconds, clock
        self.start, self.in_a_row, self.told = clock(), 0, False

    def spent(self):
        """Why no more downloads start ("" while the budget lasts)."""
        if self.in_a_row >= self.fails:
            return f"{self.in_a_row} downloads failed in a row"
        if self.clock() - self.start >= self.seconds:
            return f"{self.seconds} s spent"
        return ""


def _download(fetch, url, what, required, log, problems, budget=None):
    """One file, or None: a failure (a 503, a timeout, a page that is not
    the CSV, a body cut off mid-row) is logged and listed and keeps what is
    on file; a 404 or an empty body is "not published". Once `budget` is
    spent, nothing is asked: the file keeps what is on file and is listed."""
    why = budget.spent() if budget is not None else ""
    if why:
        problems.append(what)
        if not budget.told:
            budget.told = True
            log(f"   football-data.co.uk: {why}; every file not yet asked for keeps what is on file")
        return None
    try:
        body = fetch(url)
    except Exception as err:                  # noqa: BLE001 - logged, kept, run continues
        problems.append(what)
        log(f"   {what}: download failed ({err.__class__.__name__}); kept what is on file")
        if budget is not None:
            budget.in_a_row += 1
        return None
    if budget is not None:
        budget.in_a_row = 0
    if not body or not _text(body).strip():
        log(f"   {what}: not published")
        return None
    if not looks_right(body, required):
        problems.append(what)
        log(f"   {what}: NOT A football-data.co.uk CSV; kept what is on file")
        return None
    if cut_off(body):
        problems.append(what)
        log(f"   {what}: CUT OFF PART-WAY THROUGH ITS LAST ROW; kept what is on file")
        return None
    return body


def sync_matches(leagues="all", seasons=None, full=False, today=None, fetch=_fetch, log=print,
                 root=MATCHES, problems=None, budget=None):
    """The results half of sync() (`budget`: its failure budget, shared with
    the fixtures). -> how many season files were written."""
    problems = [] if problems is None else problems
    codes = league_codes(leagues)
    unknown = [c for c in codes if c not in ALL_LEAGUES]
    if unknown:
        raise ValueError(f"unknown league codes: {unknown}")
    now = current_season(today)
    if full:
        main_seasons = list(range(FIRST_SEASON, now + 1))
    elif seasons is None:
        month = pd.Timestamp(today or datetime.now(timezone.utc)).month
        main_seasons = [now - 1, now] if month in (7, 8) else [now]
    else:
        main_seasons = list(seasons)
    written = 0
    for code in codes:
        meta = ALL_LEAGUES[code]
        if meta.kind == "main":
            for season in main_seasons:
                what = f"{code} {season}"
                body = _download(fetch, SEASON_URL.format(code=season_code(season), league=meta.fd_code),
                                 what, REQUIRED, log, problems, budget)
                if body is None:
                    continue
                rows = parse(body, season, leagues=[code])
                if not rows:
                    problems.append(what)
                    log(f"   {what}: NO ROWS PARSED (format change?); kept what is on file")
                    continue
                done = store_season(root, code, season, rows, log, problems)
                written += done == "written"
                if done != "kept":
                    log(f"   {what}: {len(rows)} matches" + (" (unchanged)" if done == "unchanged" else ""))
            continue
        body = _download(fetch, EXTRA_URL.format(code=meta.fd_code), code, EXTRA_REQUIRED, log, problems, budget)
        if body is None:
            continue
        # Which seasons: every one with full=True or with none on file, the
        # ones asked for, or else the latest two on file and any after them
        # (a late match or a correction of the season just finished).
        on_file = seasons_on_file(root, code)
        since = on_file[-2:][0] if not full and seasons is None and on_file else None
        skipped = Counter()
        rows = parse_extra(body, league=code, skipped=skipped, since=since,
                           seasons=None if full or seasons is None else seasons)
        for what, n in sorted(skipped.items()):
            log(f"   {code}: {n} rows of {what} left out (not this league)")
        if not rows and seasons is None:
            problems.append(code)
            log(f"   {code}: NO ROWS PARSED (format change?); kept what is on file")
            continue
        by_season = defaultdict(list)
        for r in rows:
            by_season[r["season"]].append(r)
        for season in sorted(by_season):
            done = store_season(root, code, season, by_season[season], log, problems)
            written += done == "written"
            if done != "kept":
                log(f"   {code} {season}: {len(by_season[season])} matches"
                    + (" (unchanged)" if done == "unchanged" else ""))
    return written


def sync_fixtures(leagues="all", fetch=_fetch, log=print, path=FIXTURES, problems=None, budget=None):
    """The fixtures half of sync(): fixtures.csv (main divisions) and
    new_league_fixtures.csv (extra leagues) into one file. A source that
    was fetched replaces the rows of the leagues asked for; every other
    league's rows, and those of a source that was not fetched (failed,
    unreadable, not published), stay as they are on file - and so do an
    extra league's where the file holds rows of a League label it does not
    place and none of that league's (module notes, SYNC: a renamed league).
    The file keeps the site's own club names (the loader joins spellings).
    -> the fixtures written, or None when nothing was fetched."""
    problems = [] if problems is None else problems
    codes = league_codes(leagues)
    old = load_fixtures(path, leagues="all", aliases=False)
    fresh, refreshed = [], set()
    for kind, url, what, required in (("main", FIXTURES_URL, "fixtures", REQUIRED),
                                      ("extra", EXTRA_FIXTURES_URL, "extra-league fixtures",
                                       EXTRA_FIXTURE_REQUIRED)):
        own = [c for c in codes if ALL_LEAGUES[c].kind == kind]
        if not own:
            continue
        body = _download(fetch, url, what, required, log, problems, budget)
        if body is None:
            continue
        if kind == "main":
            rows = parse(body, leagues=own)
        else:
            skipped = Counter()
            rows = [r for r in parse_extra(body, skipped=skipped) if r["league"] in own]
            for label, n in sorted(skipped.items()):
                log(f"   {what}: {n} rows of {label} left out (not a league on file)")
            unplaced = [label for label in skipped if not label.endswith("(unreadable row)")]
            got = {r["league"] for r in rows}
            if unplaced:
                for code in [c for c in own if c not in got]:
                    own.remove(code)
                    problems.append(f"{code} fixtures")
                    log(f"   {code}: no fixtures while the file holds rows of {', '.join(sorted(unplaced))} "
                        "(a renamed league?); kept what is on file")
        fresh.append(frame(rows))
        refreshed.update(own)
    if not refreshed:
        return None
    stamp = pd.Timestamp(datetime.now(timezone.utc).replace(tzinfo=None)).floor("s")
    kept = old[~old["league"].isin(refreshed)].drop(columns="fetched_at")
    parts = [p for p in [kept] + fresh if len(p)]
    fx = order(pd.concat(parts, ignore_index=True)) if parts else frame([])
    fx["fetched_at"] = first_seen(fx, old, stamp)
    keep_prices(price_changes(fx, archived(fx)), f"{stamp:%Y-%m-%dT%H:%M:%SZ}", log=log)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fx.to_csv(path, index=False)
    log(f"   fixtures: {len(fx)} still to play in {fx['league'].nunique()} leagues, fetched {stamp:%Y-%m-%d %H:%M} UTC")
    return fx


def sync(seasons=None, full=False, today=None, fetch=_fetch, log=print,
         matches_path=MATCHES, fixtures_path=FIXTURES, leagues="all", clock=None):
    """Refresh the snapshot (the module's notes, SYNC): both fixtures files
    first, then the given seasons of the main divisions (default this one,
    plus last season in its first weeks so late corrections land), or every
    season since FIRST_SEASON with full=True, and the extra leagues' files -
    within one failure budget (THE FAILURE BUDGET; `clock` for a test).
    Seasons not fetched are kept as they are on file; a league-season the
    site does not have is skipped, never blanked. -> the leagues synced, as
    loaded."""
    problems = []
    BLANKED.clear()
    budget = Budget(clock=clock) if clock is not None else Budget()
    sync_fixtures(leagues, fetch=fetch, log=log, path=fixtures_path, problems=problems, budget=budget)
    sync_matches(leagues, seasons=seasons, full=full, today=today, fetch=fetch, log=log,
                 root=matches_path, problems=problems, budget=budget)
    merged = load_matches(matches_path, leagues=leagues)
    log(f"   matches: {len(merged)} on file in {merged['league'].nunique()} leagues, "
        f"{merged['result'].notna().sum()} with a result")
    xg = {k: v for k, v in xg_coverage(merged).items() if v["with_xg"]}
    if xg:
        log("   expected goals (E1-19, stored only): " + ", ".join(
            f"{k} {v['with_xg']}/{v['results']}" for k, v in sorted(xg.items())))
    if problems:
        log(f"   KEPT ON FILE after a failed or unreadable download: {', '.join(problems)}")
    if BLANKED:
        log(f"   unreadable cells blanked: {', '.join(f'{c} {n}' for c, n in sorted(BLANKED.items()))}")
    return merged


PRICE_COLUMNS = ("avg_h", "avg_d", "avg_a", "avg_o25", "avg_u25")
# E1-04: every football-data.co.uk fixture price as it changes, kept beside
# the snapshot (the fixtures file is replaced whole on every sync, and only a
# logged pick kept its last price): one row a match each time any of these
# moved, with the moment it was fetched, in
# odds_history/<season>/<day>-fd.csv.gz (shared/odds_history). Appending never
# stops a sync.
PRICES = DATA / "odds_history"
ARCHIVED = ("avg_h", "avg_d", "avg_a", "max_h", "max_d", "max_a", "ps_h", "ps_d", "ps_a",
            "b365_h", "b365_d", "b365_a", "avg_o25", "avg_u25", "max_o25", "max_u25")
FD_PRICE_FIELDS = ("seen_at", "league", "season", "match_id", "kickoff", "home", "away") + ARCHIVED


ARCHIVE_DAYS = 30            # how far back a sync looks for a match's last kept price


def archived(fx, root=None, days=ARCHIVE_DAYS):
    """The last price kept for each match of `fx`'s seasons (the "fd" files
    of the last `days` days; fixtures are posted a few days ahead), or None:
    the first sync after the archive starts keeps every price on file."""
    root = Path(root or PRICES)
    files = []
    for season in sorted({int(x) for x in fx["season"].dropna()}) if len(fx) else []:
        files += sorted((root / str(season)).glob("*-fd.csv.gz"))[-days:]
    parts = []
    for f in files:
        try:
            parts.append(pd.read_csv(f))
        except Exception:                          # noqa: BLE001 - an unreadable day: those prices kept again
            continue
    if not parts:
        return None
    t = pd.concat(parts, ignore_index=True).sort_values("seen_at", kind="mergesort")
    return t.drop_duplicates("match_id", keep="last")


def price_changes(fx, old):
    """The rows of fixtures `fx` with a price whose prices are new: the match
    has no price kept (`old`: archived()'s last kept price of each match) or
    any ARCHIVED column moved."""
    have = [c for c in ARCHIVED if c in fx]
    priced = fx[have].notna().any(axis=1)
    if old is None or not len(old):
        return fx[priced]
    prev = old.drop_duplicates("match_id", keep="last").set_index("match_id")

    def same(row):
        if row["match_id"] not in prev.index:
            return False
        p = prev.loc[row["match_id"]]
        return all((pd.isna(row[c]) and pd.isna(p.get(c))) or (not pd.isna(row[c]) and not pd.isna(p.get(c))
                   and abs(float(row[c]) - float(p[c])) < 1e-9) for c in have)
    moved = fx.apply(lambda r: not same(r), axis=1) if len(fx) else pd.Series(dtype=bool)
    return fx[priced & moved]


def keep_prices(rows, seen_at, root=None, log=print):
    """Append `rows` (fixtures whose prices changed) to the day's "fd" file
    under PRICES, by season. Never raises. -> the rows kept."""
    import sys as _sys
    _sys.path.insert(0, str(SOCCER.parent / "shared"))
    try:
        import odds_history
        root = Path(root or PRICES)
        kept = 0
        for season, part in rows.groupby("season"):
            recs = []
            for _, r in part.iterrows():
                rec = {k: (None if pd.isna(r.get(k)) else r.get(k)) for k in FD_PRICE_FIELDS if k != "seen_at"}
                rec["season"] = int(season)
                rec["kickoff"] = None if pd.isna(r["kickoff"]) else f"{pd.Timestamp(r['kickoff']):%Y-%m-%dT%H:%M:%SZ}"
                recs.append(dict(rec, seen_at=seen_at))
            kept += odds_history.append(root, int(season), "fd", FD_PRICE_FIELDS, recs, seen_at)
        if kept:
            log(f"   fixtures: {kept} new or moved prices kept in {root.name}/")
        return kept
    except Exception as err:                       # noqa: BLE001 - kept beside the sync, never in its way
        log(f"   fixtures: prices not kept ({err.__class__.__name__}: {str(err)[:120]})")
        return 0


def xg_coverage(matches, season=None):
    """E1-19: per league, how many of a season's results carry both sides'
    expected goals (hxg, axg) - {league: {"season", "results", "with_xg"}},
    each league on its own latest season (or `season`), only leagues with a
    result in it. Logged by the run, kept in matches.json."""
    if "hxg" not in matches or not len(matches):
        return {}
    done = matches[matches["result"].notna()]
    out = {}
    for lg, g in done.groupby("league"):
        s = int(g["season"].max()) if season is None else season
        g = g[g["season"] == s]
        if len(g):
            n = int((g["hxg"].notna() & g["axg"].notna()).sum())
            out[lg] = {"season": s, "results": int(len(g)), "with_xg": n}
    return out


def first_seen(fx, old, stamp):
    """When each fixture's prices were first seen: the earlier fetch's time
    where the match was on file with the same prices, this fetch's
    otherwise. The fixtures file is re-fetched every run, and a Friday price
    must not be labelled as Sunday's."""
    out = pd.Series(stamp, index=fx.index)
    if old is None or not len(old) or "fetched_at" not in old:
        return out
    prev = old.drop_duplicates("match_id", keep="last").set_index("match_id")
    for i, row in fx.iterrows():
        if row["match_id"] not in prev.index:
            continue
        p = prev.loc[row["match_id"]]
        same = all((pd.isna(row[c]) and pd.isna(p[c])) or (not pd.isna(row[c]) and not pd.isna(p[c])
                   and abs(float(row[c]) - float(p[c])) < 1e-9) for c in PRICE_COLUMNS)
        if same and not pd.isna(p["fetched_at"]):
            out[i] = p["fetched_at"]
    return out


# ------------------------------------------------------------- loaders

def _typed(df):
    for c in INTEGER:
        df[c] = whole(df[c], c)
    df["kickoff"] = pd.to_datetime(df["kickoff"])
    df["date"] = df["date"].astype(str)
    return df


def load_matches(path=MATCHES, leagues=None, aliases=True):
    """Every match on file for the given leagues (league_codes: default the
    ten the pipeline runs on; "all" for every league), oldest first, each
    club under one name per league (canonical_clubs; aliases=False: the
    site's own spellings, as on file). `path` is the snapshot's folder; a
    single .csv.gz (the layout of before) is read as it always was."""
    path = Path(path)
    codes = league_codes(leagues)
    if path.is_file():
        df = _typed(pd.read_csv(path, low_memory=False))
        df = df[df["league"].isin(codes)].reset_index(drop=True)
        return canonical_clubs(df).reset_index(drop=True) if aliases else df
    # One read for every file: the season files share a header, and pandas
    # sees the same text the single file held, in another order.
    groups = defaultdict(list)
    for code in codes:
        for season in seasons_on_file(path, code):
            head, _, body = gzip.decompress(season_path(path, code, season).read_bytes()).decode().partition("\n")
            groups[head].append(body)
    if not groups:
        return _typed(frame([]))
    parts = []
    for head, bodies in groups.items():
        names = head.split(",")
        parts.append(pd.read_csv(io.StringIO(head + "\n" + "".join(bodies)), low_memory=False,
                                 dtype={c: "str" for c in TEXT if c in names}))
    df = parts[0] if len(parts) == 1 else pd.concat(parts, ignore_index=True)
    df = _typed(df)
    return order(canonical_clubs(df) if aliases else df)


def _results_beside(path, fx):
    """The results a fixtures file's club names are checked against
    (canonical_clubs): the seasons its fixtures are in, from the snapshot
    folder beside it (data/matches for data/fixtures.csv), where there is
    one - the season files only, so a fixtures load stays quick."""
    root = Path(path).parent / "matches"
    if not root.is_dir() or not len(fx):
        return None
    parts = []
    for lg, season in fx[["league", "season"]].dropna().drop_duplicates().itertuples(index=False):
        f = season_path(root, lg, int(season))
        if f.exists():
            parts.append(pd.read_csv(f, usecols=["league", "season", "date", "home", "away"],
                                     dtype={"league": str, "date": str, "home": str, "away": str}))
    return pd.concat(parts, ignore_index=True) if parts else None


def load_fixtures(path=FIXTURES, leagues=None, aliases=True, matches=None):
    """The fixtures on file for the given leagues (league_codes: default the
    ten the pipeline runs on; "all" for every league), each club under one
    name per league (canonical_clubs: ALIASES, and the spellings the
    fixtures and `matches` prove - default the season files beside the
    fixtures file; aliases=False: the site's own spellings, as on file)."""
    if not Path(path).exists():
        return frame([], FIXTURE_COLUMNS)
    df = pd.read_csv(path, low_memory=False)
    for c in INTEGER:
        if c in df:
            df[c] = whole(df[c], c)
    df["kickoff"] = pd.to_datetime(df["kickoff"])
    df["fetched_at"] = pd.to_datetime(df["fetched_at"])
    df["date"] = df["date"].astype(str)
    df = df[df["league"].isin(league_codes(leagues))].reset_index(drop=True)
    if not aliases:
        return df
    beside = _results_beside(path, df) if matches is None else matches
    return canonical_clubs(df, learn_from=beside).reset_index(drop=True)


if __name__ == "__main__":
    full = "--full" in sys.argv
    print(f"Soccer sync ({'every season' if full else 'this season'}) from football-data.co.uk, "
          f"{len(ALL_LEAGUES)} leagues")
    sync(full=full)
