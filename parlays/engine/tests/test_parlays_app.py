"""The same-day page installs, keeps its own cache, and its runner listens to
the three sports' runners by their real names."""

import json
import re
import shutil
import struct
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
APP = ROOT / "parlays" / "app"
OTHERS = {"mma": ROOT / "app", "nfl": ROOT / "nfl" / "app", "soccer": ROOT / "soccer" / "app"}


def _png_size(path):
    head = path.read_bytes()[:24]
    assert head[:8] == b"\x89PNG\r\n\x1a\n", path
    return struct.unpack(">II", head[16:24])


def test_every_manifest_icon_exists_at_its_stated_size():
    man = json.loads((APP / "manifest.json").read_text())
    assert man["start_url"] == "." and man["display"] == "standalone"
    for ic in man["icons"]:
        w, h = _png_size(APP / ic["src"])
        assert f"{w}x{h}" == ic["sizes"], ic
    assert _png_size(APP / "icons" / "apple-touch-icon.png") == (180, 180)


def _cache_prefix(app):
    sw = (app / "sw.js").read_text()
    name = re.search(r'const CACHE = "([^"]+)"', sw).group(1)
    return name.rsplit("-", 1)[0] + "-", sw


def test_its_cache_is_its_own_and_no_app_deletes_another_apps():
    """A worker deletes caches by prefix: two prefixes where one starts the
    other would let one app's worker throw away the other's offline copy."""
    mine, sw = _cache_prefix(APP)
    others = [_cache_prefix(a)[0] for a in OTHERS.values()]
    for o in others:
        assert not mine.startswith(o) and not o.startswith(mine), (mine, o)
    assert f'n.startsWith("{mine}")' in sw
    shell = re.search(r"const SHELL = \[(.*?)\];", sw, re.S).group(1)
    for f in re.findall(r'"([^"]+)"', shell):
        if f not in ("./",):
            assert (APP / f).exists(), f
    assert 'url.pathname.includes("/data/")) return networkFirst' in sw


def test_its_tab_memory_is_its_own():
    keys = [re.search(r'DESK\.tabs\(\[[^\]]*\], BOOT, "([^"]+)"', (a / "app.js").read_text()).group(1)
            for a in [APP, *OTHERS.values()]]
    assert len(set(keys)) == len(keys), keys


def test_the_runner_listens_to_the_sports_runners_by_their_real_names():
    wf = (ROOT / ".github" / "workflows" / "parlays.yml").read_text()
    listed = re.search(r"workflows: \[(.*?)\]", wf).group(1)
    names = re.findall(r'"([^"]+)"', listed)
    real = [re.search(r"^name: (.+)$", (ROOT / ".github" / "workflows" / f).read_text(), re.M).group(1).strip()
            for f in ("update-dataset.yml", "nfl.yml", "soccer.yml")]
    assert sorted(names) == sorted(real)
    assert "python parlays/engine/build_sameday.py" in wf
    assert "parlays/app/data/" in wf and "parlays/data/history.json" in wf


def test_the_page_data_on_file_is_well_formed():
    d = json.loads((APP / "data" / "sameday.json").read_text())
    assert d["day_tz"] == "America/New_York" and d["rule"]["band"] == [3.0, 5.0]
    assert any("hard to beat" in c for c in d["caveats"])
    json.dumps(d, allow_nan=False)


def test_the_cache_was_bumped_for_the_underdog_ticket_and_the_page_reads_it():
    """sameday.json gained `days` and the underdog ticket (v2 of its shape):
    the worker's cache name moved on with it, so an installed app does not
    keep an app.js that cannot read the new file."""
    sw = (APP / "sw.js").read_text()
    version = int(re.search(r'const CACHE = "yourparlays-v(\d+)"', sw).group(1))
    assert version >= 3  # v3: the page reads the draws' means beside the live draw
    js = (APP / "app.js").read_text()
    assert "d.days" in js and '"underdog"' in js and "cannot_both_win" in js
    # the one plain line on the lottery, and the market chance in words
    # The band is the rule's own (I1-11), never typed.
    assert ("One underdog drawn by lot - likelier ones a little more often - plus favourites to ${bandX(RULE().band)}. "
            "Each underdog's lot number is fixed for the day; until the ticket locks, a price move can "
            "still change which underdog is drawn.") in js
    assert "by the prices" in js and "Only one underdog fit" in js
    assert "how much the draw alone moves it, same games" in js
    assert "The market is hard to beat." in js
    # an older sameday.json (one ticket a day, no `days`) still reads
    assert "d.tickets || []" in js


def test_the_page_never_shows_a_hand_typed_return_or_a_fixed_draw():
    """Two claims the page once typed by hand: a price-implied loss ("8-9%",
    wrong for the likeliest ticket, about 12%) and a draw "fixed for the day"
    (only each underdog's lot number is; a moved price can change the one
    drawn until the ticket locks - sameday.py's LOTTERY fixes only the ORDER
    of two candidates). Neither may come back."""
    js = (APP / "app.js").read_text()
    assert "8-9%" not in js
    assert "The draw is fixed for the day." not in js
    assert "The same events give the same draw on every run" not in js
    assert "The order of any two underdogs depends only on their own lot numbers and chances" in js
    assert "the market's underdog, usually against the app's pick" in js
    # the underdog's splits are not the apps' picks, and single bets are not tickets
    assert "the apps' chances said" in js and 'unit: "bet"' in js
    # an older data file gets its true reason, not "the backtest has not been run"
    assert "This data file was written before the underdog ticket" in js
    assert "The backtest has not been run." not in js


# The page's pure helpers, run under node: from the number helpers to the
# start of BOOT, with a stand-in for the shared chrome (DESK) and the DOM.
def _helpers(calls):
    js = (APP / "app.js").read_text()
    body = js[js.index("const $ = (id)"):js.index("const BOOT = {")]
    stub = ("const DESK = { esc: (s) => String(s ?? '').replace(/[&<>\"']/g, (c) => "
            "({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '\"': '&quot;', \"'\": '&#39;' }[c])),"
            " icon: () => '', cardFold: (a, b, c) => a + b + c, sub: (a, b) => a + b,"
            # the shared price formatter with decimal odds off, its default
            " odds: (a) => (a == null ? '—' : a > 0 ? `+${Math.round(a)}` : `−${Math.abs(Math.round(a))}`) };\n"
            "const document = { getElementById: () => null };\n")
    tail = ("\nconst setShape = (d) => { SHAPE = shapeOf(d); return SHAPE; };\n"
            "console.log(JSON.stringify(" + calls + "));")
    out = subprocess.run(["node", "-e", stub + body + tail], capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def _dog_data(**over):
    salts = {"salts": 1000, "roi": -0.0988, "roi_low": -0.1474, "roi_high": -0.0473, "implied_roi": -0.0849,
             "live_rank": {"roi_below": 992, "roi_equal": 0, "of": 1000}}
    live = {"tickets": 1487, "wins": 397, "hit_rate": 0.267, "roi": -0.0158, "roi_low": -0.0989,
            "roi_high": 0.0698, "implied_roi": -0.0849}
    paired = {"days": 1132, "roi_diff": -0.0492, "roi_diff_low": -0.1771, "roi_diff_high": 0.0772,
              "implied_roi_diff": 0.0346, "salts_roi_diff": -0.1668, "salts_roi_diff_low": -0.2642,
              "salts_roi_diff_high": -0.072}
    both = {"days": 1132, "roi": 0.04, "roi_low": -0.0251, "roi_high": 0.1074, "implied_roi": -0.1019,
            "salts_roi": -0.0188, "salts_roi_low": -0.067, "salts_roi_high": 0.0317, "both_won": 122,
            "cannot_both_win": 102}
    dog = {"rule": {"sim_salts": 1000}, "live": {"all": live}, "salts": {"all": salts},
           "report_only": {"paired": {"all": paired}, "both": {"all": both}}}
    dog.update(over)
    lk = {"rule": {"all": {"tickets": 1245, "wins": 420, "roi": 0.0448, "implied_roi": -0.1173}}}
    return {"days": [], "rule": {"dog": {"sim_salts": 1000}}, "measured": dict(lk, likeliest=lk, underdog=dog)}


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_every_live_draw_line_sits_beside_the_draws_mean_and_the_prices():
    """The live draw ranks above 992 of the 1,000 simulation draws: a line
    that shows it alone reads a lucky lot as the rule's worth. So each
    reading - the lottery, the pair with the likeliest ticket, both held -
    carries the mean over the draws and the price-implied return, and the
    rank is a count, never a word."""
    d = json.dumps(_dog_data())
    r = _helpers(f"(() => {{ const d = {d}; setShape(d); const g = d.measured.underdog; return {{"
                 "draw: drawLines(g.live.all, g.salts.all, 'All'),"
                 "paired: pairedLines(g.report_only.paired.all, 'All'),"
                 "both: bothLines(g.report_only.both.all, 'All'),"
                 "prices: pricesSentence() }; })()")
    assert r["draw"][0].startswith("All, at the live draw: 1,487 tickets") and "by the prices −8%" in r["draw"][0]
    assert "over the 1,000 draws" in r["draw"][1].lower() and "−10% a ticket (−15% to −5%)" in r["draw"][1]
    assert "the live draw did better than 992 of 1,000" in r["draw"][1]
    paired = " ".join(r["paired"])
    assert "at the live draw −5% a ticket (−18% to +8%)" in paired
    assert "over the 1,000 draws −17% (−26% to −7%)" in paired and "by the prices +3%" in paired
    both = " ".join(r["both"])
    assert "at the live draw +4% a unit" in both and "over the 1,000 draws −2% (−7% to +3%)" in both
    assert "by the prices −10%" in both
    # computed, never typed: the likeliest's price-implied loss is its own
    assert r["prices"] == ("By the prices, over the backtest's tickets, the likeliest ticket loses about 12% "
                           "and the underdog ticket loses about 8% of the stake on average.")


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_a_missing_reading_is_shown_missing_with_its_reason():
    partial = _dog_data(salts=None, report_only={"paired": {"all": {"days": 10, "roi_diff": -0.01}},
                                                  "both": {"all": {"days": 10, "roi": 0.02}}})
    old = {"tickets": [{"day": "2026-11-09", "status": "none", "legs": []}],
           "measured": {"rule": {"all": {"tickets": 5, "wins": 1, "roi": 0.1}}}}
    r = _helpers(f"(() => {{ const d = {json.dumps(partial)}; setShape(d); const g = d.measured.underdog;"
                 "const out = { draw: drawLines(g.live.all, null, 'All'), paired: pairedLines(g.report_only.paired.all, 'All'),"
                 "both: bothLines(g.report_only.both.all, 'All') };"
                 f"const o = setShape({json.dumps(old)}); out.old = o; out.oldDays = daysOf({json.dumps(old)});"
                 "out.oldPrices = pricesSentence(); out.oldToday = pricesSentence(true);"
                 "out.gain = expects(0.03); return out; })()")
    assert r["draw"][1] == "Over the 1,000 draws: not in this data file."
    assert "over the 1,000 draws: not in this data file; by the prices: not in this data file." in r["paired"]
    assert any("over the 1,000 draws: not in this data file" in x for x in r["both"])
    # an older file: one reason everywhere, and its underdog panel says it
    why = "This data file was written before the underdog ticket; the next run of the page's builder adds it."
    assert r["old"]["dogWhy"] == why and r["old"]["old"] is True and r["old"]["lk"]
    assert r["oldDays"][0]["underdog"]["missing_reason"] == why
    assert "this data file was written before the underdog ticket" in r["oldPrices"]
    assert r["oldToday"] == ""  # the Today note leaves it to the cards, which give the reason
    assert r["gain"] == "gains about 3%"


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_no_long_token_from_the_data_is_left_unbreakable():
    """A file path in a reason ran past a 320px card and scrolled the page
    sideways; the shared sheet has no rule for it, so the page breaks it."""
    r = _helpers("[brk('see engine/experiments/parlay_legs.csv.gz now'), brk('a & b <c>'),"
                 "brk('x'.repeat(40)), brk('short words only')]")
    assert r[0] == "see engine/<wbr>experiments/<wbr>parlay_<wbr>legs.<wbr>csv.<wbr>gz now"
    assert r[1] == "a &amp; b &lt;c&gt;"
    assert all(len(part) <= 16 for part in r[2].split("<wbr>"))
    assert r[3] == "short words only"



# ---------------------------------------------------------------- tickets v2

def test_the_cache_was_bumped_for_tickets_v2_and_the_page_reads_them():
    """sameday.json gained the four v2 kinds a day: an installed app must
    not keep a page that shows v1's two only."""
    sw = (APP / "sw.js").read_text()
    assert int(re.search(r'const CACHE = "yourparlays-v(\d+)"', sw).group(1)) >= 4
    js = (APP / "app.js").read_text()
    for key in ('"likeliest_v2"', '"underdog_v2"', '"mixed"', '"props"', "measured_v2", "v2_cannot_both_win",
                "d.missing" if "d.missing" in js else "x.missing"):
        assert key in js, key
    assert "The market is hard to beat." in js and " (v1)" in js


def _v2_day():
    legs = {
        "ou": {"sport": "Soccer", "event": "Hull City v Arsenal", "pick": "Over 2.5 goals", "label": "Over 2.5 goals",
               "market": "Over/under", "bet": "OU25", "kickoff": "2026-11-14T15:00:00Z", "american": -125, "p": 0.55,
               "reason": "Soccer: chance 55%, the market's (no-vig)", "estimated": False},
        "sp": {"sport": "NFL", "event": "BUF @ NYG", "pick": "BUF -3.5", "label": "BUF -3.5", "market": "Spread",
               "bet": "SPREAD", "kickoff": "2026-11-15T18:00:00Z", "american": -120, "p": 0.52, "reason": "r",
               "estimated": False, "price_source": "schedule's posted price at the schedule's line"},
        "to": {"sport": "NFL", "event": "BUF @ NYG", "pick": "Over 44.5", "label": "Over 44.5", "market": "Total",
               "bet": "TOTAL", "kickoff": "2026-11-15T18:00:00Z", "american": -110, "p": 0.51, "reason": "r",
               "estimated": False},
        "ko": {"sport": "UFC", "event": "Ciryl Gane vs Josh Hokit", "pick": "Ciryl Gane by KO/TKO",
               "label": "Ciryl Gane by KO/TKO", "market": "Method", "bet": "METHOD", "kickoff": "2026-11-15T00:00:00Z",
               "american": 150, "p": 0.36, "reason": "UFC: chance 36%, the estimator's market chance 33%",
               "estimated": True, "error_pct": 22.1, "moneyline_source": "best of books"},
    }
    t = lambda kind, ls, **kw: dict({"kind": kind, "status": "open", "legs": ls, "multiplier": 3.9, "p": 0.25,
                                     "p_market": 0.24, "sports": sorted({l["sport"] for l in ls})}, **kw)
    none = lambda kind, why: {"kind": kind, "status": "none", "legs": [], "missing_reason": why}
    return {"day": "2026-11-14", "today": True, "past": False,
            "likeliest": none("likeliest", "v1 none."), "underdog": none("underdog", "v1 dog none."),
            "likeliest_v2": none("likeliest_v2", "No combination."),
            "underdog_v2": none("underdog_v2", "No underdog ticket."),
            "mixed": t("mixed", [legs["ou"], legs["sp"], legs["to"]]),
            "props": t("props", [legs["ko"], legs["ou"]], estimated=True, only_one=True),
            "missing": {"SPREAD": {"no book priced both sides at the line": 3}, "METHOD": {"not estimated": 6}},
            "v2_cannot_both_win": False, "cannot_both_win": False}


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_every_v2_leg_is_labelled_by_its_market_and_an_estimate_says_so():
    day = _v2_day()
    err = {"fit": "2016-2020", "test": "2021-2024", "by_year": {"2021": 0.196}, "frozen": "2016-2024",
           "last_real": "2024-12-07"}
    data = {"days": [day], "rule": {"band": [3.0, 5.0], "max_legs": 6, "min_p": 0.5,
                                   "v2": {"props_live_band": [3.6, 4.2], "props_price": [1.5, 4.0],
                                          "method_error": err}},
            "measured_v2": {"kinds": {}, "missing_reason": {"props": "Not measured yet: the v2 tickets' backtest has not been run."}}}
    r = _helpers(f"(() => {{ const d = {json.dumps(data)}; DATA = d; setShape(d); const x = d.days[0]; return {{"
                 "card: dayCard(x, true), take: takeOf(x), props: ticketPanel(x.props, 'props', true),"
                 "mixed: ticketPanel(x.mixed, 'mixed', true),"
                 "how: KINDS_V2.map(howBuilt), off: notOffered(x.missing), lines: v2Lines('props'),"
                 "why: S().v2Why, live: liveLine({settled: 3, won: 1, units: -0.5, roi: -0.1667, implied_roi: -0.2, estimated: 3}),"
                 "none: liveLine({settled: 0, pending: 2}), band: propsRealBand(),"
                 "bare: (() => { d.rule.v2.method_error = null; return estNote(x.props.legs[0]); })() }; })()")
    card = r["card"]
    for label in ("Over 2.5 goals", "BUF -3.5", "Over 44.5", "Ciryl Gane by KO/TKO"):
        assert label in card
    for market in ("Over/under", "Spread", "Total", "Method"):
        assert f'<span class="tag flat">{market}</span>' in card
    # an estimated price: "est." beside it, its measured error, the multiplier marked
    assert '<span class="mini">est.</span> +150' in r["props"] and "Pays, est." in r["props"]
    # the error is the estimator's test table, said so with its years, never as the live fit's
    assert ("measured to miss real props of its kind by a median 22% on 2021-2024 props (a 2016-2020 fit; the "
            "live fit, 2016-2024, has no real prop after 2024-12-07 to be checked on)") in r["props"]
    assert "measured to miss real props of its kind by a median 22% (which fit, on which props: not in this data file)" == r["bare"].replace("estimated price, ", "")
    assert "Its multiplier, chance and market chance are estimates" in r["props"] and "Only one prop fit today." in r["props"]
    # a prop's chance and market chance are the estimator's: marked est. as its pay is
    assert ">Chance, est.<" in r["props"] and ">Market, est.<" in r["props"] and "no book prices it" in r["props"]
    assert "Pays, est." not in ticket_of(card, "Mixed ticket") and ">Market<" in r["mixed"]
    # whose price: a prop's moneyline pair, a spread at the schedule's pair
    assert "its moneyline: best of books" in r["props"]
    # Every leg says whose price and when (I1-19); this file records no time.
    assert "Schedule&#39;s posted price at the schedule&#39;s line · price time not recorded" in r["mixed"]
    assert r["band"] == "how often its real price paid 3-5x in the backtest: not measured yet"
    assert r["take"] == "Likeliest none · Underdog none · Mixed x3.90 · Props x3.90 est."
    # one plain line per kind, numbers read from the rule
    assert r["how"][0].startswith("The likeliest combination of the day's winner picks") and "3-5x" in r["how"][0]
    assert "3.6-4.2x at the estimated prices" in r["how"][3] and "over/under, spread, total or method" in r["how"][2]
    # the legs not offered, counted, each with its reason; v1 folded and labelled
    assert r["off"]["head"] == "Not offered this day: Spread on 3 games; Method props on 6 props."
    assert "Spread, 3 games: no book priced both sides at the line." in r["off"]["body"]
    assert "v1 tickets, the earlier rules" in card and "Likeliest ticket (v1)" in card
    # not measured: no number, the file's reason
    assert r["lines"] is None and r["why"]["props"].startswith("Not measured yet")
    assert r["why"]["mixed"] == "Not measured yet: the backtest of these tickets has not been run, so no record is shown."
    assert "by the prices −20%" in r["live"] and "estimated prop prices" in r["live"]
    assert r["none"] == "Live: no ticket settled yet (2 waiting on results)."


def ticket_of(card, name):
    """The panel of one ticket in a day card's html."""
    i = card.index(name)
    j = card.find('<div class="panel">', i)
    return card[i:j if j > 0 else None]


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_a_measured_v2_kind_shows_its_record_beside_the_prices_and_a_v1_file_still_reads():
    rec = {"tickets": 2400, "wins": 700, "hit_rate": 0.2917, "roi": -0.1, "roi_low": -0.15, "roi_high": -0.05,
           "implied_roi": -0.15, "days": 3660, "days_with_ticket": 2400}
    m = {"likeliest_v2": {"headline": {"all": rec}, "periods": {"all": ["2016-08-01", "2026-08-08"]},
                          "without_extra": {"all": dict(rec, tickets=2000)}},
         "props": {"headline": {"all": dict(rec, real_in_band=0.7094), "last_3_years": dict(rec, tickets=48)},
                   "salts": {"all": {"roi": -0.2, "roi_low": -0.3, "roi_high": -0.1, "implied_roi": -0.21,
                                     "salts": 1000, "spread": {"roi": {"p5": -0.2178, "p50": -0.084, "p95": 0.0612}}}},
                   "as_priced": {"all": dict(rec, tickets=1100)},
                   "as_priced_salts": {"all": {"roi": -0.109, "implied_roi": -0.234, "salts": 1000}},
                   "as_priced_same_days": {"all": dict(rec, tickets=1050)},
                   "real_in_band_by_years": {"band_chosen_on": ["2021-01-01", "2024-12-31"],
                                             "in_choice_years": {"tickets": 140, "real_in_band": 0.75},
                                             "before_choice_years": {"tickets": 180, "real_in_band": 0.68}},
                   "periods": {"all": ["2016-08-01", "2024-12-07"], "last_3_years": ["2023-08-09", "2024-12-07"]}},
         "underdog_v2": {"headline": {"all": dict(rec, tickets=2969)}, "salts": {"all": {"roi": -0.074, "salts": 1000}},
                         "without_extra": {"all": dict(rec, tickets=2337)},
                         "without_extra_salts": {"all": {"roi": -0.11, "salts": 1000}},
                         "periods": {"all": ["2016-08-01", "2026-08-08"]}}}
    data = {"days": [_v2_day()], "rule": {"band": [3.0, 5.0]},
            "measured_v2": {"kinds": m, "missing_reason": {"likeliest_v2": None, "props": None},
                            "activity": {"v2": {"all": {"tickets_per_day": 1.9, "share_of_days": 0.74}},
                                         "v1": {"all": {"tickets_per_day": 0.74}}}}}
    v1file = {"days": [{"day": "2026-11-14", "today": True, "likeliest": {"status": "none", "legs": [],
                                                                         "missing_reason": "x"},
                        "underdog": {"status": "none", "legs": [], "missing_reason": "y"}}]}
    r = _helpers(f"(() => {{ const d = {json.dumps(data)}; DATA = d; setShape(d); const out = {{"
                 "lk: v2Lines('likeliest_v2'), props: v2Lines('props'), act: activitySummary(), "
                 "dog: v2Lines('underdog_v2'), brief: v2Lines('props', true), band: propsRealBand(), "
                 "years: propsBandYears(), "
                 "sentence: pricesSentenceV2() };"
                 f"const o = {json.dumps(v1file)}; DATA = o; setShape(o); out.old = dayCard(o.days[0], true);"
                 "out.oldTake = takeOf(o.days[0]); out.oldWhy = S().v2Why; return out; })()")
    assert r["lk"][0].startswith("All, 2016-2026: 2,400 tickets, 700 won (29%), −10% a ticket (−15% to −5%)")
    assert "by the prices −15%" in r["lk"][0] and r["lk"][1] == "A ticket on 2,400 of 3,660 days (66%)."
    assert any(x.startswith("Without the extra leagues") and "2,000 tickets" in x for x in r["lk"])
    assert "as live (chosen at the estimate, paid at the real props)" in r["props"][0]
    assert any("over the 1,000 draws, the mean: −20% a ticket" in x.lower() for x in r["props"])
    assert any("as priced on every day with props (chosen and paid at the real props), at the live draw" in x
               and "1,100 tickets" in x for x in r["props"])
    # the row to compare the headline with: as priced on the same days, right after it
    same = next(i for i, x in enumerate(r["props"]) if "as priced on the same days" in x)
    assert "1,050 tickets" in r["props"][same] and same < next(i for i, x in enumerate(r["props"]) if "1,100 tickets" in x)
    assert r["years"] == ("The band was chosen on the estimator's 2021-2024 test cards, so the share is partly "
                          "in-sample there: 75% of 140 tickets in 2021-2024, 68% of 180 before 2021.")
    # every lottery reading beside its draws' mean - as priced and without the extra leagues too
    assert any("over the 1,000 draws, the mean: −11% a ticket" in x.lower() for x in r["props"])
    assert any(x.startswith("Without the extra leagues") and "at the live draw" in x and "2,337 tickets" in x
               for x in r["dog"])
    assert r["dog"][r["dog"].index(next(x for x in r["dog"] if x.startswith("Without the extra"))) + 1].startswith(
        "Over the 1,000 draws, the mean: −11% a ticket")
    assert ("5th to 95th draw - how much the draw alone moves it, same games: −22% to +6%, middle −8%."
            in r["props"])
    # a last period that is not three years long is named by its own months
    assert r["brief"][0].startswith("Last period, 2023-08 to 2024-12 (its history ends there), as live, at the live draw: 48")
    assert not any("Last 3 years" in x for x in r["props"])
    assert r["band"] == "at the real prices, 71% of the backtest's props tickets paid 3-5x"
    assert r["act"] == ("Measured, every day of the backtest: 1.90 tickets a day, a ticket on 74% of days (the props "
                        "ticket counted to 2024-12-07 only, where its history ends); v1's two kinds 0.74 a day.")
    assert r["sentence"] == ("By the prices, over the backtest's tickets: the likeliest ticket loses about 15%; "
                             "the underdog ticket loses about 15%; the props ticket loses about 15% of the stake on average.")
    # a file from before v2: its two tickets as before, unlabelled, and v2 says why it is missing
    assert "(v1)" not in r["old"] and "v1 tickets" not in r["old"] and r["oldTake"] == "Likeliest none · Underdog none"
    assert r["oldWhy"]["mixed"] == ("This data file was written before tickets v2; the next run of the page's builder "
                                    "adds them.")


def test_the_page_types_no_v2_return_and_no_verdict():
    """No price-implied figure or result word for v2 is typed: each is read
    from the data. The expected returns in sameday.py's EXPECTED stay there."""
    js = (APP / "app.js").read_text()
    for typed in ("-15%", "−15%", "-16%", "-20%", "70-80%", "about 22%", "beats the market", "profitable"):
        assert typed not in js, typed


def test_the_page_marks_every_estimate_and_leads_with_v2s_caveats():
    """Review findings on v2's page, held: an estimated multiplier is marked
    in the Record list too; v2's caveats lead (the market-is-hard-to-beat
    one as the fold's summary) and v1's sit under v1's label; the Splits tab
    says the market is hard to beat; a v1-only file says why v2 is missing;
    no result verdict ("most often", "expected to return less") is typed."""
    js = (APP / "app.js").read_text()
    assert '${t.estimated ? ` <span class="mini">est.</span>` : ""}' in js           # Record list
    assert "d.caveats_v2" in js and "d.caveats_v1" in js and 'DESK.sub("v1, the earlier rules: their caveats"' in js
    splits = js[js.index("async splits()"):js.index("method() {")]
    assert "<b>The market is hard to beat.</b>" in splits and 'at: "At the live draw: "' in splits
    assert js.count("WHY.noV2") >= 3                       # defined use, Today and Method
    assert "most often" not in js
    method = js[js.index("method() {"):]
    assert "pricesSentenceV2()" in method and "v1, the earlier rules: " in method
    builder = (ROOT / "parlays" / "engine" / "build_sameday.py").read_text()
    assert "expected to return" not in builder
