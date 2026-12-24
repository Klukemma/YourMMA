"""The apps are one family: one stylesheet, one app chrome, each copy
identical to its source in shared/, and an install path a phone can find.

The NFL app installed fine on paper and still read as "only works on the web"
to the person using it: nothing on the page said it could be installed, or
how. So the install offer is part of the page now, on both apps, and this
checks it stays there.
"""

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
APPS = {"mma": ROOT / "app", "nfl": ROOT / "nfl" / "app", "soccer": ROOT / "soccer" / "app",
        "parlays": ROOT / "parlays" / "app"}
sys.path.insert(0, str(ROOT / "scripts"))

import sync_desk  # noqa: E402


def test_every_app_carries_the_shared_design_unchanged():
    """Edit shared/desk.css or desk.js and run scripts/sync_desk.py."""
    assert sync_desk.drift() == []
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "sync_desk.py"), "--check"],
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stdout


def test_the_copies_sit_inside_the_page_and_the_script():
    for app in APPS.values():
        html = (app / "index.html").read_text()
        js = (app / "app.js").read_text()
        style = html.split("<style>")[1].split("</style>")[0]
        assert sync_desk.CSS_BEGIN in style and sync_desk.CSS_END in style
        assert js.count(sync_desk.JS_BEGIN) == 1
        # Nothing styles the page from outside the shared sheet.
        assert style.strip().startswith(sync_desk.CSS_BEGIN)


def test_the_shared_script_has_no_module_syntax():
    """It is inlined into classic scripts by both standalone builders."""
    js = (ROOT / "shared" / "desk.js").read_text()
    assert not re.search(r"^\s*(import|export)\s", js, flags=re.M)


def test_every_app_offers_install_and_explains_it_on_an_iphone():
    js = (ROOT / "shared" / "desk.js").read_text()
    assert "beforeinstallprompt" in js and "e.prompt()" in js
    assert "Add to Home Screen" in js            # Safari never fires the event
    assert "Open it in your browser" in js       # inside another app's viewer
    assert "display-mode: standalone" in js      # no offer once installed
    for app in APPS.values():
        assert "DESK.banner()" in (app / "app.js").read_text()
        assert 'id="menu-btn"' in (app / "index.html").read_text()


def test_the_sport_switch_links_each_app_to_the_others_in_one_order():
    orders = []
    for name, app in APPS.items():
        html = (app / "index.html").read_text()
        nav = re.findall(r'<nav class="switch"[^>]*>.*?</nav>', html, flags=re.S)[0]
        links = re.findall(r'href="([^"]+)"', nav)
        targets = {(app / link / "index.html").resolve() for link in links}
        others = {(a / "index.html").resolve() for n, a in APPS.items() if n != name}
        assert targets == others, (name, links)
        orders.append(re.findall(r'>(MMA|NFL|Soccer|Multi)<', nav))
    assert all(o == ["MMA", "NFL", "Soccer", "Multi"] for o in orders), orders


def test_the_mma_search_does_not_rely_on_a_datalist():
    """iOS shows a datalist badly or not at all; the picker draws its own."""
    js = (APPS["mma"] / "app.js").read_text()
    assert "<datalist" not in js and 'class="suggest"' in js


def test_the_tab_bars_have_the_same_shape():
    """Every tab is an icon in a pill over a word, in every app. Four tabs,
    or more where an app has earned them (the NFL app's Touchdowns tab: its
    touchdown lists were three taps deep and nobody found them; its Parlays
    tab, the same-game tickets). Five was the cap on the guess that a sixth
    would not fit a 320px phone; measured with six (2026-12-06, the NFL bar
    in Chromium at 320px) each tab is 47px, the bar does not scroll and no
    word is cut - with words of at most seven letters. So six is the cap,
    and at six every word stays that short."""
    for app in APPS.values():
        html = (app / "index.html").read_text()
        tabs = re.findall(r'<button role="tab" id="tab-(\w+)"', html)
        assert 4 <= len(tabs) <= 6
        assert html.count('<span class="pill"><svg') == len(tabs)
        if len(tabs) == 6:
            words = re.findall(r'<button role="tab"[^>]*>.*?</span>([^<]+)</button>', html, flags=re.S)
            assert len(words) == 6 and all(len(w.strip()) <= 7 for w in words), words


def test_every_script_parses_as_the_phone_runs_them():
    """`node --check` let a duplicate top-level declaration through; a
    browser does not, and one SyntaxError blanks every tab. Parse each script
    the way it really runs: the MMA one with its import removed, as the
    standalone builder does, the others as they are."""
    import shutil
    import pytest
    if shutil.which("node") is None:
        pytest.skip("node not installed")
    for name, app in APPS.items():
        src = (app / "app.js").read_text()
        if name == "mma":
            src = re.sub(r'^import\s+\{[^}]*\}\s+from\s+"\./matchup\.js";\s*$', "", src, flags=re.M)
        out = subprocess.run(["node", "-e", "new Function(require('fs').readFileSync(0, 'utf8'))"],
                             input=src, capture_output=True, text=True)
        assert out.returncode == 0, f"{name}: {out.stderr[-400:]}"


# ---------------------------------------------------------------- typed results (I1-11)

# A result-shaped figure: a percentage, a year, a thousands figure, a decimal
# of two or more places, or a "3-5x" multiplier.
TYPED = re.compile(r"\d%|\b(?:19|20)\d\d\b|\b\d{1,3}(?:,\d{3})+\b|\b\d+\.\d{2,}\b|\b\d+(?:-\d+)?x\b")
# Reviewed exceptions: definitions, glossary examples and fixed thresholds -
# never a measured result. Each is (app, text on the line, why it may stay).
ALLOWED = [
    ("soccer", '<th class="n">95% interval</th>', "the interval's level, fixed by the pre-registered plan, not a result"),
    ("mma", "v > 0.07", "a display threshold for the model-vs-market gap, not a result"),
    ("mma", '<b class="num">52%</b></dt>', "a glossary example of how a chance is printed"),
    ("mma", "Doubt 28%", "a glossary example"),
    ("mma", "At 50% or more", "the rule that turns a doubt figure gold, a definition"),
    ("mma", "Finish 61%", "a glossary example"),
    ("mma", "0.50 is a coin toss", "the definition of an AUC of a coin toss"),
    ("mma", "> 0.02", "a display threshold"),
    ("mma", "0.0001", "a division guard"),
    ("mma", "50%;width:", "CSS positions"),
    ("mma", "* 0.12 || 0.02", "chart padding"),
    ("mma", "Math.max(0.02", "chart padding"),
    ("mma", "50% is a coin toss", "the definition of a coin toss, drawn as the chart's rule"),
    ("nfl", "< 0.05) return \"even\"", "a display threshold"),
    ("nfl", "points_per_elo || 0.04", "the Elo scale's textbook default when the file has none"),
    ("nfl", "0.693 is a coin toss", "the log loss of a coin toss, a definition"),
    ("nfl", "it takes 52.4%", "the break-even rate at -110, arithmetic"),
    ("nfl", '<b class="num">59%</b></dt>', "a glossary example"),
    ("nfl", "const FAIR_FAR = 0.04", "A1-05's rule: a gap over four points is said as news, a fixed threshold"),
    ("nfl", "z = 1.96", "the normal quantile of a 95% Wilson interval, a definition"),
    ("soccer", "s.miss < 0.0005", "a rounding threshold"),
    ("soccer", '<b class="num">48%</b></dt>', "a glossary example"),
    ("soccer", "Over 2.5 goals 58%", "a glossary example"),
    ("soccer", "1.099", "the log loss of three even chances, a definition"),
    ("parlays", "0.005", "a rounding threshold"),
    ("parlays", "365.25", "days in a year"),
    ("parlays", "the market rates under 50%", "the definition of an underdog"),
    ("parlays", "a 45% one comes up about 1.5", "arithmetic illustrating the weighted lot"),
]


def _code(js):
    js = re.sub(r"// desk\.js:begin.*?// desk\.js:end", "", js, flags=re.S)   # checked once, in shared/
    js = re.sub(r"/\*.*?\*/", "", js, flags=re.S)
    return [ln for ln in js.splitlines() if not ln.strip().startswith("//")]


def test_no_app_types_a_result_number():
    """Rule 4: every result an app prints is read from its data. A typed
    figure goes stale silently on the next run; this names it instead."""
    found = []
    sources = {name: _code((folder / "app.js").read_text()) for name, folder in APPS.items()}
    sources["shared"] = _code((ROOT / "shared" / "desk.js").read_text())
    for name, folder in APPS.items():
        sources[f"{name} manifest"] = (folder / "manifest.json").read_text().splitlines()
    for name, lines in sources.items():
        for ln in lines:
            if not TYPED.search(ln):
                continue
            if any(app == name and text in ln for app, text, _ in ALLOWED):
                continue
            found.append(f"{name}: {ln.strip()[:120]}")
    assert found == []
    # The sibling blurbs are words only.
    for folder in APPS.values():
        assert not re.search(r'blurb: "[^"]*\d', (folder / "app.js").read_text())


def _desk(expr):
    """Evaluate an expression against shared/desk.js in node, with a stub page."""
    harness = r"""
const fs = require("fs"), vm = require("vm");
const noop = () => {};
const el = () => ({ addEventListener: noop, setAttribute: noop, querySelector: () => null, querySelectorAll: () => [], classList: { add: noop, remove: noop } });
const ctx = { console, setTimeout, clearTimeout, navigator: { userAgent: "node" }, location: { protocol: "file:", search: "" },
  document: { addEventListener: noop, getElementById: () => null, querySelector: () => null, querySelectorAll: () => [],
    documentElement: el(), body: el(), createElement: el, readyState: "complete" },
  matchMedia: () => ({ matches: false, addEventListener: noop }), addEventListener: noop };
ctx.window = ctx;
vm.createContext(ctx);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8") + "\n;this.DESK = DESK;", ctx);
process.stdout.write(JSON.stringify(vm.runInContext(process.argv[2], ctx)));
"""
    import json
    out = subprocess.run(["node", "-e", harness, "--", str(ROOT / "shared" / "desk.js"), expr],
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


def test_one_wording_for_did_betting_this_make_money():
    """I1-18: the verdict follows the range, at its edges too, and says what
    the record is; a missing piece is said, never guessed."""
    r = 'record: "Backtest", period: "2020 onward"'
    out = _desk(f"""[
      DESK.verdict({{{r}, roi: -0.002, interval: [-0.039, 0.034], bets: 2339}}),
      DESK.verdict({{{r}, roi: 0.01, interval: [0, 0.03], bets: 100}}),
      DESK.verdict({{{r}, roi: -0.05, interval: [-0.09, -0.01], bets: 100}}),
      DESK.verdict({{{r}, roi: 0.05, interval: [0.01, 0.09], bets: 100}}),
      DESK.verdict({{{r}, roi: 0.05, interval: null, bets: 100}}),
      DESK.verdict({{record: "Live record", bets: 0}}),
      DESK.verdict(null)]""")
    assert out[0] == "Backtest, 2020 onward, 2,339 bets: not distinguishable from zero."
    assert out[1].endswith(": not distinguishable from zero.")            # zero on the range's edge
    assert out[2].endswith(": lost money.")
    assert out[3].endswith("above zero in this record; with many records on these pages, one can clear zero by luck.")
    assert out[4].endswith("range not measured, so no verdict.")
    assert out[5] == "Live record: nothing settled yet." and out[6] == "This record: nothing settled yet."


def test_the_back_on_screen_recheck_waits_ten_minutes():
    """I1-13: a re-check only once ten minutes have passed since the last."""
    assert _desk("[DESK.due(0, 599999), DESK.due(0, 600000), DESK.due(1000, 1000)]") == [False, True, False]


# Tooltips a phone never shows (I1-10): each one left must only repeat what is
# on the page already - a full name, a game's line in the opened table, or a
# mark the visible legend explains. Anything else goes on screen.
TOOLTIPS = {
    "mma": ["UFC bouts only - no pro record found",      # the form legend explains the UFC mark
            "Sherdog record matched by name only",        # ... and the * mark
            "${esc(fightTip(b))}",                        # the opened bout lists each fight in full
            "A second model's chance this pick loses",    # the legend's Doubt entry
            "Fight-week news - shown, not applied"],      # the legend's News entry
    "nfl": ["${esc(gameTip(b))}", "${esc(full)}", "${esc(unpricedWhy(p))}"],   # shown in the tables / note
    "soccer": ["${esc(formTip(b))}", "${esc(PROV_TIP)}", "${esc(club.name)}", "${esc(r.club.name)}",
               "${esc(leagueLabel(m.league, w))}", "${esc(leagueLabel(r.league, w))}",
               "football-data.co.uk has not posted this match with its prices yet",   # the legend's No price yet
               "No price was posted for this match", "${esc(plural(r.provisional, "],
    "parlays": [],
}


def test_no_meaning_lives_only_in_a_tooltip():
    for name, folder in APPS.items():
        js = re.sub(r"// desk\.js:begin.*?// desk\.js:end", "", (folder / "app.js").read_text(), flags=re.S)
        for tip in re.findall(r'title="([^"]*(?:"[^"]*)?)', js):
            assert any(tip.startswith(ok) for ok in TOOLTIPS[name]), f"{name}: {tip[:80]}"
    assert "Chance: every leg landing" in (APPS["parlays"] / "app.js").read_text()
    assert "Chance: every leg landing" in (APPS["mma"] / "app.js").read_text()


def test_a_failed_update_is_said_until_a_run_succeeds():
    """F1-15: the runner's status file, in the app's words; nothing when it
    is fine or missing."""
    got = _desk('[DESK.runnerLine({failing: true, failed_at: "2026-12-21T22:39:00Z", step: "Tests"}),'
                ' DESK.runnerLine({failing: true}), DESK.runnerLine({failing: false}), DESK.runnerLine(null)]')
    assert got[0].startswith("The last update failed on ") and got[0].endswith(
        " (Tests), so these picks may be out of date.")
    assert got[1] == "The last update failed, so these picks may be out of date."
    assert got[2] == got[3] == ""


def test_ours_and_the_markets_record_read_from_the_block():
    """G1-16: the two lines, the difference with its interval, and the
    reading - all from the block; a small sample, no price, or picks that
    were the market's own price each say so instead."""
    block = ('{all: {games: 142, right: 99}, priced: 142, level: 0.95, small: false,'
             ' ours: {games: 142, right: 99, rate: 0.69718, log_loss: 0.58913},'
             ' market: {games: 142, right: 98, rate: 0.69014, log_loss: 0.59087},'
             ' diff: {mean: -0.00175, lo: -0.00551, hi: 0.00202, level: 0.95, groups: 10}}')
    got = _desk(f'[DESK.vsMarket({block}, "games", "weeks"),'
                f' DESK.vsMarket(Object.assign({block}, {{small: true}}), "matches", "weeks"),'
                ' DESK.vsMarket({all: {games: 4, right: 2}, priced: 0, market_own: 8}, "matches", "weeks"),'
                ' DESK.vsMarket({all: {games: 0, right: 0}, priced: 0, market_own: 1}, "matches", "weeks"),'
                ' DESK.vsMarket(null)]')
    text = [re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", g)).strip() for g in got]
    assert "Ours 99 of 142 right (69.7%) · log loss 0.589" in text[0]
    assert "The market's favourite , same games: 98 right (69.0%) · log loss 0.591" in text[0]
    assert ("Log loss, ours minus the market's: −0.0018, 95% interval −0.0055 to +0.0020 over 10 weeks. "
            "Below zero means ours were closer. The interval holds zero: no difference is shown.") in text[0]
    assert "A small sample - 142 matches over 10 weeks: the interval is rough" in text[1]
    assert "holds zero" not in text[1]
    assert text[2] == ("No price was logged, so there is no market record beside these. 8 picks were the "
                       "market's own price, cut removed: left out, as there is nothing to compare.")
    assert text[3] == "1 pick was the market's own price, cut removed: left out, as there is nothing to compare."
    assert text[4] == ""


def test_an_old_input_is_named_only_when_an_event_is_close():
    """F1-16: a source past its limit with an event within 24 h shows the
    line and names the source; the same source with nothing within 48 h
    shows nothing; fresh sources show nothing; a source with no time says
    why, when an event is close."""
    now = "Date.parse('2026-12-22T12:00:00Z')"
    old = '[{name: "The books\' prices", at: "2026-12-21T05:00:00Z", limit_h: 24}]'
    fresh = '[{name: "The books\' prices", at: "2026-12-22T09:00:00Z", limit_h: 24}]'
    none = '[{name: "News", at: null, limit_h: 24, why: "none read yet"}]'
    soon, far = '["2026-12-23T02:00:00Z"]', '["2026-12-25T02:00:00Z"]'
    got = _desk(f"[DESK.staleLine({old}, {soon}, {now}), DESK.staleLine({old}, {far}, {now}),"
                f" DESK.staleLine({fresh}, {soon}, {now}), DESK.staleLine({none}, {soon}, {now}),"
                f" DESK.staleLine({old}, ['2026-12-20T02:00:00Z'], {now})]")
    assert got[0] == "Before the next start: The books' prices 31 h old."
    assert got[1] == "" and got[2] == "" and got[4] == ""
    assert got[3] == "Before the next start: News: none read yet."


def test_no_text_is_set_under_eleven_pixels():
    # H1-17: a home-screen web app has no page zoom, and the small print
    # ("est.", the books' prices, form dots) is what a bet is read from.
    pages = [ROOT / "shared" / "desk.css"] + [d / "index.html" for d in APPS.values()]
    small = [(p.relative_to(ROOT).as_posix(), m.group(0)) for p in pages
             for m in re.finditer(r"font-size:\s*([0-9.]+)px", p.read_text()) if float(m.group(1)) < 11]
    assert small == []
    # The phone's "more contrast" setting darkens the faint text.
    assert "@media (prefers-contrast:more)" in (ROOT / "shared" / "desk.css").read_text()


def test_g1_20_the_expected_range_line_prints_the_blocks_own_numbers_and_words():
    """Every number, the word's sentence and the caveat come from the
    export's block; with nothing settled, its reason; no block, nothing."""
    b = ('{right: 95, settled: 130, lo: 88, hi: 101, level: 0.9, word: "inside", scope: "in the 2026 season",'
         ' sentence: "That is inside the range.", caveat: "Outside the range means X."}')
    out = _desk(f'[DESK.expectedRange({b}), DESK.expectedRange({{settled: 0, reason: "nothing settled yet",'
                f' scope: "in the 2027 season"}}), DESK.expectedRange(null)]')
    assert "<b>95 of 130 right</b> in the 2026 season; our chances expected 88–101 (90% range). That is inside the range." in out[0]
    assert "Outside the range means X." in out[0]
    assert "Expected range in the 2027 season: nothing settled yet." in out[1] and out[2] == ""


# ---------------------------------------------------------------- the quick view
# The owner: "a day filter so I can see what games are today no matter the
# league, and which have high confidence ... and across the high confidence
# the ones with the best payouts on top" - in soccer, the NFL and MMA alike.

def test_the_quick_view_puts_the_biggest_payout_first_and_the_unpriced_last():
    out = _desk('DESK.byPayout([{n:"a",d:1.4},{n:"b",d:null},{n:"c",d:2.1},{n:"d",d:1.4},{n:"e"}], (x) => x.d ?? null).map((x) => x.n)')
    assert out == ["c", "a", "d", "b", "e"]


def test_the_quick_view_reads_days_on_the_phones_own_calendar():
    now = "new Date(2026, 11, 23, 15, 0).getTime()"
    at = lambda d, h: f"new Date(2026, 11, {d}, {h}, 30).toISOString()"
    out = _desk(f'[[23,1],[23,23],[24,0],[29,12],[31,12],[22,23]].map(([d,h]) => DESK.dayOf(new Date(2026, 11, d, h, 30).toISOString(), {now}))')
    assert out == ["today", "today", "tomorrow", "week", "later", "past"]
    assert _desk(f'["today","tomorrow","week","all"].map((k) => DESK.inDay(k, {at(24, 9)}, {now}))') == [False, True, True, True]
    assert _desk(f'DESK.dayOf(null, {now})') is None


def test_the_quick_bar_marks_the_choice_and_counts_and_defaults_with_storage_blocked():
    html = _desk('DESK.quickBar({day: "today", high: true}, {all: null, today: 7, tomorrow: 0, week: 150, high: 3})')
    assert 'data-qday="today" aria-pressed="true">Today <span class="num">7</span>' in html
    assert 'data-qday="all" aria-pressed="false">All</button>' in html          # no count on All
    assert 'data-qday="tomorrow" aria-pressed="false">Tomorrow <span class="num">0</span>' in html
    assert 'data-qhigh aria-pressed="true">High confidence <span class="num">3</span>' in html
    # No session storage on this page: the default, the whole view.
    assert _desk('DESK.quickGet("x")') == {"day": "all", "high": False, "dog": False}
    assert _desk('DESK.quickOn({day: "all", high: false})') is False


def test_every_app_offers_the_quick_view_with_the_market_caveat():
    for app in ("app/app.js", "nfl/app/app.js", "soccer/app/app.js"):
        code = (ROOT / app).read_text().split("// desk.js:end", 1)[1]
        assert "DESK.quickBar(" in code and "DESK.byPayout(" in code and "DESK.quickClick(" in code, app
        assert "it is not a better bet by itself, and the market is hard to beat" in code, app


def test_an_upset_is_an_underdog_paying_well_with_a_decent_chance_and_its_note_says_how_measured():
    # The owner: "high paying underdogs with a decent chance to pull an upset".
    assert _desk("[[3.0, 0.35], [2.4, 0.4], [3.4, 0.28], [null, 0.4], [2.6, null]].map(([d, c]) => DESK.isUpset(d, c))") \
        == [True, False, False, False, False]
    # The record's own bar wins over the app's default.
    assert _desk("DESK.isUpset(2.6, 0.33, DESK.upsetRule({min_decimal: 2.8, min_chance: 0.3}))") is False
    bare = _desk("DESK.upsetNote(null)")
    assert "+150 or more (2.5 decimal)" in bare and "30% or more" in bare
    assert "not measured yet" in bare and "the market is hard to beat" in bare
    done = _desk('DESK.upsetNote({min_decimal: 2.5, min_chance: 0.3, sentence: "Such underdogs won 41 of 120."})')
    assert "Such underdogs won 41 of 120." in done and "not measured yet" not in done


def test_every_app_offers_the_upsets_filter_from_its_own_record():
    for app, rec in (("app/app.js", "upset_record"), ("nfl/app/app.js", "d.upset_record"), ("soccer/app/app.js", "d.upset_record")):
        code = (ROOT / app).read_text().split("// desk.js:end", 1)[1]
        assert "function dogOf(" in code and "DESK.isUpset(" in code and "DESK.upsetNote(" in code and rec in code, app


# ---------------------------------------------------------------- decimal odds (I1-04)

_STORE = 'this.localStorage = {{ v: {{"desk.odds": {mode}}}, getItem(k) {{ return this.v[k] ?? null; }}, setItem(k, x) {{ this.v[k] = String(x); }} }};'


def _odds(expr, mode=None):
    """expr against desk.js with the odds choice stored as mode (None: no
    localStorage at all, as with storage blocked)."""
    setup = "" if mode is None else _STORE.format(mode=f'"{mode}"')
    return _desk(f"(() => {{ {setup} return {expr}; }})()")


def test_the_odds_formatter_prints_american_and_the_decimal_beside_it_when_asked():
    prices = "[170, -150, 100, -110, 0, null, undefined, '', 'x', 149.6].map((a) => DESK.odds(a))"
    off = _odds(prices, "american")
    assert off == ["+170", "−150", "+100", "−110", "0", "—", "—", "—", "—", "+150"]
    on = _odds(prices, "decimal")
    assert on[:4] == ["+170 (2.70)", "−150 (1.67)", "+100 (2.00)", "−110 (1.91)"]
    assert on[4:9] == ["0", "—", "—", "—", "—"]        # no price, no decimal invented
    # The caller's exact decimal wins; one printed beside it already is not
    # printed twice; inside brackets the decimal follows a dot.
    assert _odds('DESK.odds(150, { dec: 2.48 })', "decimal") == "+150 (2.48)"
    assert _odds('DESK.odds(150, { bare: true })', "decimal") == "+150"
    assert _odds('DESK.odds(-200, { inner: true })', "decimal") == "−200 · 1.50"
    assert _odds('DESK.odds(150, { dec: 2.48, inner: true })', "american") == "+150"


def test_the_odds_choice_defaults_off_and_holds_for_the_visit_with_storage_blocked():
    # No localStorage on this page: off, and no error.
    assert _odds("[DESK.oddsDecimal(), DESK.odds(170)]") == [False, "+170"]
    # Switched on with storage blocked: it holds in memory for this visit.
    assert _odds("(DESK.setOdds(true), [DESK.oddsDecimal(), DESK.odds(170)])") == [True, "+170 (2.70)"]
    assert _odds("(DESK.setOdds(true), DESK.setOdds(false), DESK.odds(170))") == "+170"
    # With storage, the choice is kept on the phone under one key for all four apps.
    assert _odds('(DESK.setOdds(true), localStorage.getItem("desk.odds"))', "american") == "decimal"
    # The upset note's price is unchanged by it: its decimal is printed beside it.
    assert "+150 or more (2.5 decimal)" in _odds("DESK.upsetNote(null)", "decimal")


def test_every_app_prints_its_prices_through_the_shared_formatter():
    js = (ROOT / "shared" / "desk.js").read_text()
    assert 'data-odds-set="american"' in js and 'data-odds-set="decimal"' in js   # the switch, in every app's menu
    for name, app in APPS.items():
        code = (app / "app.js").read_text().split("// desk.js:end", 1)[1]
        assert re.search(r"const odds = \([^)]*\) => DESK\.odds\(", code), name
        # No other hand-made American price: a "+" put before a positive price.
        assert not re.search(r'[?:] `\+\$\{(?:o|a|Math\.round\(o\))\}`', code), name
        # A price printed inside brackets never gets a second pair inside them.
        for m in re.finditer(r"\(\$\{(?:esc\()?odds\(", code):
            call = code[m.end():m.end() + 120]
            assert "bare: true" in call or "inner: true" in call, (name, code[m.start():m.start() + 120])


# ---------------------------------------------------------------- one installed window (I1-02)

def test_the_four_apps_install_as_one_app_scoped_to_the_whole_site():
    import json
    from urllib.parse import urljoin
    man_path = APPS["mma"] / "manifest.json"
    man = json.loads(man_path.read_text())
    # MMA's id and address are kept, so an existing MMA install updates in place.
    assert man["id"] == "yourmma-fight-desk"
    for base in ("https://klukemma.github.io/YourMMA/app/manifest.json", "http://127.0.0.1:8765/app/manifest.json"):
        root = base.rsplit("/app/", 1)[0] + "/"
        scope = urljoin(base, man["scope"])
        assert scope == root, (base, scope)
        start = urljoin(base, man["start_url"])
        assert start.startswith(scope) and start.startswith(root + "app/") and "open=last" in start
        for sc in man["shortcuts"]:
            assert urljoin(base, sc["url"]).startswith(scope), sc
    # Every page links that one manifest, and every app sits inside its scope.
    for name, app in APPS.items():
        html = (app / "index.html").read_text()
        links = re.findall(r'<link rel="manifest" href="([^"]+)">', html)
        assert len(links) == 1 and (app / links[0]).resolve() == man_path.resolve(), (name, links)
        assert app.resolve().is_relative_to((man_path.parent / man["scope"]).resolve()), name
    # The shortcuts open the other three apps, with icons that exist.
    targets = {(man_path.parent / sc["url"]).resolve() for sc in man["shortcuts"]}
    assert {APPS[n].resolve() for n in ("nfl", "soccer", "parlays")} <= targets
    for sc in man["shortcuts"]:
        for ic in sc.get("icons", []):
            assert (man_path.parent / ic["src"]).exists(), ic
    # The start page goes on to the app used last, one of the four only.
    js = (ROOT / "shared" / "desk.js").read_text()
    assert '"desk.last"' in js and 'get("open") === "last"' in js and "four.includes(last)" in js
