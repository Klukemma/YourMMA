"""The phone app: installable, offline, its own cache and storage on the
origin it shares with the MMA app, and its one formula matching Python's."""

from html import escape as html_escape
import json
import math
import os
import re
import shutil
import struct
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

import nfl_elo as ne

APP = Path(__file__).resolve().parents[2] / "app"


def _png_size(path):
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    return struct.unpack(">II", data[16:24])


def test_manifest_icons_exist_at_the_sizes_claimed():
    manifest = json.loads((APP / "manifest.json").read_text())
    assert manifest["start_url"] == "." and manifest["scope"] == "."
    purposes = set()
    for icon in manifest["icons"]:
        w, h = (int(x) for x in icon["sizes"].split("x"))
        assert _png_size(APP / icon["src"]) == (w, h)
        purposes.add(icon["purpose"])
    assert {"any", "maskable"} <= purposes
    assert _png_size(APP / "icons" / "apple-touch-icon.png") == (180, 180)


def test_the_page_is_installable_on_both_platforms():
    html = (APP / "index.html").read_text()
    # I1-02: the one manifest all four apps share, scoped to the whole site.
    assert '<link rel="manifest" href="../../app/manifest.json">' in html
    assert 'rel="apple-touch-icon"' in html and 'apple-mobile-web-app-capable' in html
    assert html.count('name="theme-color"') == 2
    assert '<script type="module" src="app.js"></script>' in html


def test_the_service_worker_keeps_to_its_own_caches():
    sw = (APP / "sw.js").read_text()
    # The MMA worker deletes every "yourmma-" cache on activate.
    assert re.search(r'const CACHE = "yournfl-v\d+"', sw)
    assert 'startsWith("yournfl-")' in sw and "yourmma-" not in sw.split("*/")[-1].replace("yourmma-\" cache", "")
    # The data, and the offline page that carries data inside it, network first.
    assert 'url.pathname.includes("/data/") || url.pathname.endsWith("/yournfl.html")) return networkFirst' in sw
    for path in re.findall(r'^\s+"([^"]+)",?$', sw.split("const SHELL = [")[1].split("];")[0], flags=re.M):
        assert (APP / path).exists() or path == "./", path


def test_the_app_has_its_own_storage_key_and_no_module_syntax():
    js = (APP / "app.js").read_text()
    assert '"yournfl.tab"' in js and "yourmma.tab" not in js
    assert not re.search(r"^\s*(import|export)\s", js, flags=re.M)
    assert 'register("sw.js")' in js and 'location.protocol.startsWith("http")' in js
    assert "window.__YOURNFL_DATA__" in js


def test_every_team_row_shows_the_record_and_the_opened_game_its_last_five():
    js = (APP / "app.js").read_text()
    # The owner wants complete cards (this replaces H1-03's slimmer card):
    # the closed card shows the record and the last-five dots; the opened
    # game the full last-five table.
    assert "formLine(g[`${side}_form`])" in js and "recLine(g[`${side}_form`])" not in js
    assert "formDetail(g.away, g.away_form, g.season)" in js and "formDetail(g.home, g.home_form, g.season)" in js


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_the_apps_elo_chance_matches_python():
    js = (APP / "app.js").read_text()
    fn = re.search(r"function eloChance\(a, b\) \{[^}]*\}", js).group(0)
    pairs = [(1650, 1500), (1400, 1600), (1505, 1505), (1720, 1380)]
    script = fn + "\nconsole.log(JSON.stringify(" + json.dumps(pairs) + ".map(([a,b]) => eloChance(a,b))));"
    out = json.loads(subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True).stdout)
    for (a, b), p in zip(pairs, out):
        assert p == pytest.approx(ne.expected(a - b), abs=1e-12)


def test_no_data_string_can_end_the_offline_pages_script(tmp_path):
    import nfl_standalone
    data = tmp_path / "data"
    data.mkdir()
    for name in nfl_standalone.PAYLOADS:
        (data / f"{name}.json").write_text(json.dumps({"x": "A <!--<script> B </script> C"}))
    html = nfl_standalone.build(tmp_path / "x.html", data).read_text()
    blob = html.split("window.__YOURNFL_DATA__ = ")[1].split(";</script>")[0]
    assert "<" not in blob and json.loads(blob)["week"]["x"] == "A <!--<script> B </script> C"


def test_the_shared_design_is_the_mma_apps_too():
    """The NFL runner runs only these tests, so it checks its own copy of the
    shared stylesheet and app chrome against the source as well."""
    shared = APP.parents[1] / "shared"
    html = (APP / "index.html").read_text()
    js = (APP / "app.js").read_text()
    css_block = html.split("/* desk.css:begin")[1].split("/* desk.css:end */")[0]
    js_block = js.split("// desk.js:begin")[1].split("// desk.js:end")[0]
    assert css_block.split("\n", 1)[1].strip() == (shared / "desk.css").read_text().strip()
    assert js_block.split("\n", 1)[1].strip() == (shared / "desk.js").read_text().strip()
    assert "DESK.banner()" in js and "beforeinstallprompt" in js


# ---------------------------------------------------------------- same-game tickets
#
# The app's tickets are drawn in node from a week.json the engine's own
# functions build: an upcoming game priced from the TD fixture, one with no
# TD price bought, a final game whose logged tickets are graded, and one with
# none logged. The page runs with a stub document; what it would put on the
# screen is read back as each view's HTML. The tickets are the live rule's
# (nfl_predict.LIVE_VERSION, sgp-v2): KC is a confident pick, three of its
# and LV's players clear the TD floor, and KC's rookie Sam Tight is the
# pick's team's rookie, so all four are built.

TICKETS_FIX = Path(__file__).resolve().parent / "fixtures" / "odds"
TICKETS_CLOCK = datetime(2026, 10, 24, 12, 0, tzinfo=timezone.utc)
TICKETS_KICKOFF = pd.Timestamp("2026-10-25 20:25")
TICKETS_MARKET = {"source": "the-odds-api", "home_ml": -250.0, "away_ml": 205.0,
                  "spread": 6.5, "spread_price_home": -110.0, "spread_price_away": -110.0,
                  "spread_price_source": "the-odds-api", "total": 47.5, "total_price_over": -108.0,
                  "total_price_under": -112.0, "total_price_source": "the-odds-api"}
TICKETS_HOME = [("kc1", "Tom Runner", 0.58), ("kc2", "Sam Tight", 0.49), ("kc3", "Nicholas Name", 0.22)]
TICKETS_AWAY = [("lv1", "Max Wide", 0.46), ("lv2", "DJ Catcher", 0.27)]
TICKETS_FIRST = {"kc1": 2020, "kc2": 2026, "kc3": 2023, "lv1": 2026, "lv2": 2022}   # kc2, lv1: rookies

RENDER_JS = r"""
const fs = require("fs"), vm = require("vm");
const [appPath, dataPath, storePath] = process.argv.slice(2);
const els = {};
const mk = (id) => ({ id, innerHTML: "", hidden: false, attrs: {}, style: {}, tabIndex: 0, textContent: "",
  setAttribute(k, v) { this.attrs[k] = String(v); }, getAttribute(k) { return this.attrs[k] ?? null; },
  removeAttribute(k) { delete this.attrs[k]; }, addEventListener() {}, querySelectorAll() { return []; },
  querySelector() { return null; }, focus() {}, click() {} });
const store = new Map(Object.entries(JSON.parse(fs.readFileSync(storePath, "utf8"))));
const ctx = { console, URLSearchParams, setTimeout, clearTimeout, setInterval: () => 0,
  navigator: { userAgent: "node", platform: "", maxTouchPoints: 0 },
  location: { protocol: "file:", search: "", href: "file:///yournfl.html" },
  document: { getElementById: (id) => els[id] || (els[id] = mk(id)), querySelectorAll: () => [],
    querySelector: () => null, addEventListener() {}, documentElement: mk("html"), readyState: "complete",
    body: { children: [], appendChild() {} }, createElement: () => mk("x") } };
if (process.env.NO_STORAGE) Object.defineProperty(ctx, "localStorage", { get() { throw new Error("blocked"); } });
else ctx.localStorage = { getItem: (k) => (store.has(k) ? store.get(k) : null), setItem: (k, v) => store.set(k, String(v)),
  get length() { return store.size; }, key: (i) => [...store.keys()][i] ?? null };
Object.assign(ctx, { window: ctx, matchMedia: () => ({ matches: false }), addEventListener() {}, scrollTo() {},
  __YOURNFL_DATA__: { week: JSON.parse(fs.readFileSync(dataPath, "utf8")) }, __YOURNFL_EAGER__: true,
  requestAnimationFrame: (f) => 0 });
vm.createContext(ctx);
vm.runInContext(fs.readFileSync(appPath, "utf8"), ctx, { filename: "app.js" });
(async () => {
  await vm.runInContext("BOOT.week()", ctx);
  await vm.runInContext("BOOT.parlays()", ctx);
  await vm.runInContext("BOOT.td()", ctx);
  const inputs = JSON.parse(process.env.ODDS_INPUTS || "[]");
  const parsed = vm.runInContext(`(${JSON.stringify(inputs)}).map(parseOdds)`, ctx);
  const stakes = vm.runInContext(`(${process.env.STAKE_INPUTS || "[]"}).map(parseStake)`, ctx);
  // EVAL: an expression run after the views are drawn (the app's own functions).
  const evaled = process.env.EVAL ? vm.runInContext(process.env.EVAL, ctx) : null;
  process.stdout.write(JSON.stringify({ week: els["view-week"].innerHTML, parlays: els["view-parlays"].innerHTML,
    td: els["view-td"].innerHTML, parsed, stakes, evaled, store: Object.fromEntries(store) }));
})().catch((e) => { console.error(e); process.exit(1); });
"""


def _ticket_list(rows):
    return [{"gsis_id": g, "name": n, "position": "WR", "prob": p, "tds_season": 0, "games_season": 0,
             "status": "active", "rank": i + 1, "group": "3+"} for i, (g, n, p) in enumerate(rows)]


def _ticket_game(game_id, home="KC", away="LV", **kw):
    g = {"game_id": game_id, "season": 2026, "week": 7, "game_type": "REG",
         "kickoff": "2026-10-25T20:25:00Z", "status": "upcoming", "home": home, "away": away,
         "home_name": "Kansas City Chiefs", "away_name": "Las Vegas Raiders", "pick": home,
         "pick_prob": 0.8, "home_prob": 0.8, "market": dict(TICKETS_MARKET),
         "home_td_all": _ticket_list(TICKETS_HOME), "away_td_all": _ticket_list(TICKETS_AWAY)}
    g.update(kw)
    return g


def _td_fixture_prices(game):
    """The anytime-TD prices nfl_odds matches to a KC-LV game's listed
    players from the fixture event: four priced, one with none under his name."""
    import nfl_odds as no
    import nfl_predict as npd
    cache = no.empty()
    key, entry = no.parse_td_event(json.loads((TICKETS_FIX / "td_event.json").read_text()))
    no.merge_td(cache, key, entry, now=TICKETS_CLOCK)
    return no.td_prices_for(cache, "LV", "KC", TICKETS_KICKOFF, npd._td_names(game, {}), now=TICKETS_CLOCK)


def _sgp_week(history="committed"):
    """(week.json, the four games) with same-game tickets, as nfl_predict.run writes them."""
    import nfl_export as nx
    import nfl_predict as npd
    import nfl_sgp as sgp
    priced = _ticket_game("2026_07_LV_KC")
    prices = _td_fixture_prices(priced)
    priced["tickets"] = npd.game_tickets(priced, priced["market"], prices, TICKETS_FIRST)
    # No TD price bought for this one, and no rookie on either side.
    unpriced = _ticket_game("2026_07_LV_KC2", home_td_all=_ticket_list(TICKETS_HOME[::2]),
                            away_td_all=_ticket_list(TICKETS_AWAY[1:]))
    unpriced["tickets"] = npd.game_tickets(unpriced, unpriced["market"], {}, TICKETS_FIRST)
    final = _ticket_game("2026_06_LV_KC", status="final", score={"home": 27, "away": 20}, week=6,
                         kickoff="2026-10-18T20:25:00Z")
    result = sgp.outcome("KC", "LV", 27, 20, players={"kc1": 1, "kc2": 0, "kc3": 0, "lv1": 0, "lv2": 1})
    final["tickets"] = [sgp.grade_ticket(t, result) for t in npd.game_tickets(final, final["market"], prices,
                                                                             TICKETS_FIRST)]
    final["tickets_graded"] = True
    none = _ticket_game("2026_06_LV_KC2", status="final", score={"home": 10, "away": 13}, week=6,
                        kickoff="2026-10-18T17:00:00Z", tickets=None, tickets_reason=npd.NO_TICKETS_LOGGED)
    log = {"picks": {g["game_id"]: {"kickoff": g["kickoff"], "tickets": g["tickets"],
                                    "tickets_graded": g.get("tickets_graded", False)}
                     for g in (priced, unpriced, final)}}
    hist = nx.load_sgp_history(nx.SGP2_HISTORY) if history == "committed" else history
    v1 = nx.load_sgp_history() if history == "committed" else None
    week = {"season": 2026, "week": 7, "label": "Week 7", "games": [final, none, priced, unpriced],
            "caveats": {}, "sgp": json.loads(json.dumps(nx.sgp_block(log, hist, v1)))}
    return json.loads(json.dumps(week)), {"priced": priced, "unpriced": unpriced, "final": final, "none": none}


def _render(tmp_path, week, store=None, no_storage=False, odds_inputs=(), stake_inputs=(), evaluate=None):
    (tmp_path / "week.json").write_text(json.dumps(week))
    (tmp_path / "store.json").write_text(json.dumps(store or {}))
    (tmp_path / "render.js").write_text(RENDER_JS)
    env = dict(os.environ, ODDS_INPUTS=json.dumps(list(odds_inputs)), STAKE_INPUTS=json.dumps(list(stake_inputs)))
    if no_storage:
        env["NO_STORAGE"] = "1"
    if evaluate:
        env["EVAL"] = evaluate
    out = subprocess.run(["node", str(tmp_path / "render.js"), str(APP / "app.js"), str(tmp_path / "week.json"),
                          str(tmp_path / "store.json")], capture_output=True, text=True, env=env)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


def _fixed(x, d):
    """JavaScript's Number.prototype.toFixed(d): the exact double, a tie
    rounded away from zero - Python's format rounds a tie to even, so
    0.5625 * 100 is "56.3" in the app and "56.2" in an f-string."""
    from decimal import ROUND_HALF_UP, Decimal
    return str(Decimal(float(x)).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP))


def _pct(x, d=1):
    return f"{_fixed(x * 100, d)}%"


def _bar(x):
    """The app's barPct: whole when it is one, else to a tenth."""
    return _pct(x, 1 if round(x * 1000) % 10 else 0)


def _signed(x, d=1):
    r = float(_fixed(x, d))
    return _fixed(0, d) if r == 0 else f"{'+' if r > 0 else '−'}{_fixed(abs(r), d)}"


def _ticket_html(html, game_id, kind):
    """One ticket card's HTML: from its card to the next."""
    import nfl_sgp2 as sgp2
    marker = f'data-sgp-id="{game_id}|{kind}|{sgp2.VERSION}|'
    assert marker in html, (game_id, kind)
    at = html.index(marker)
    starts = [m.start() for m in re.finditer(r'<div class="tkt(?: off)?" data-kind="', html)]
    start = max(i for i in starts if i < at)
    nxt = min((i for i in starts if i > at), default=None)
    return html[start:nxt]


needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")


def test_the_parlays_tab_is_wired_like_every_other_tab():
    html = (APP / "index.html").read_text()
    js = (APP / "app.js").read_text()
    names = json.loads(re.search(r"DESK\.tabs\((\[[^\]]*\])", js).group(1))
    assert "parlays" in names
    for name in names:
        assert f'id="view-{name}"' in html and f'id="tab-{name}"' in html and f"aria-controls=\"view-{name}\"" in html
        assert re.search(rf"\b{name}\(\) \{{", js), name          # BOOT[name]
    assert 'DESK.sub(esc(sgpTitle(g)), sgpSection(g, d))' in js    # the game's detail


def test_the_tickets_code_types_no_number_the_payload_could_give():
    """Every figure beside a ticket or a meter is read from week.json: no
    percentage, dollar amount or season is typed into the tickets' code."""
    js = (APP / "app.js").read_text()
    block = js.split("// sgp:begin")[1].split("// sgp:end")[0]
    code = re.sub(r"^\s*//.*$", "", block, flags=re.M)
    assert not re.findall(r"\d%|\$\d|\b(?:19|20)\d\d\b", code)
    assert "s.stake" in code and "localStorage" not in code      # the stake from the payload; storage via DESK.store
    assert "fetch(" not in code and "XMLHttpRequest" not in code and "sendBeacon" not in code


@needs_node
def test_each_ticket_shows_its_legs_chance_and_est_payout_from_the_payload(tmp_path):
    import nfl_sgp as sgp
    week, games = _sgp_week()
    out = _render(tmp_path, week)
    s, page = week["sgp"], out["parlays"]
    stake = s["stake"]
    for t in games["priced"]["tickets"]:
        card = _ticket_html(page, "2026_07_LV_KC", t["kind"])
        assert t["built"], t["kind"]
        assert f'<b class="num">{_pct(t["chance"])}</b> <span class="mini">the product of the legs\' chances</span>' in card
        assert f'returns <b class="num">${stake * t["est_payout"]:.2f}</b> <span class="est">est.</span>' in card
        import nfl_sgp_links as links                     # C1-01: the linked chance when its test passed
        lc = links.linked_chance(t, s["links"])
        assert (f'Fair odds at the product chance: <b class="num">{1 / t["chance"]:.2f}</b>' if lc is None else
                f'Est. chance with same-game links: <b class="num">{_pct(lc)}</b> <span class="est">est.</span> · '
                f'fair odds <b class="num">{1 / lc:.2f}</b>') in card
        for leg in t["legs"]:
            assert f'<span class="num lead">{_pct(leg["chance"], 0)}</span>' in card
            assert f'<span class="mini num"> {leg["decimal"]:.2f}</span> <span class="est">est.</span>' in card
            if leg.get("best_american") is not None:       # a book's own price is not Stake's either
                best = int(leg["best_american"])
                assert f'best {"+" if best > 0 else "−"}{abs(best)} <span class="est">est.</span>' in card
        # Beside the product: the kind's measured hit rate, from the history.
        h = s["history"]
        whole = max(h["periods"].items(), key=lambda p: p[1][1] - p[1][0])[0]
        m = h["kinds"][t["kind"]]["meters"][whole]
        assert f'tickets hit <b>{_pct(m["hit_rate"])}</b>' in card and f'said {_pct(m["mean_chance"])}' in card
    # Every price on the page is marked est.: none is Stake's.
    prices = page.split('<span class="mini num"> ')[1:]
    assert prices and all(chunk.split("</span>", 1)[1].startswith(' <span class="est">est.</span>') for chunk in prices)
    # The rookie ticket is the pick's team's rookie's TD and the pick's win.
    rookie = _ticket_html(page, "2026_07_LV_KC", "rookie")
    assert "Sam Tight" in rookie and '<span class="tag accent">Rookie</span>' in rookie and "KC to win" in rookie
    assert sgp.NO_EDGE.replace("'", "&#39;") in page


@needs_node
def test_a_missing_price_or_an_unbuilt_ticket_says_why(tmp_path):
    import nfl_odds as no
    week, games = _sgp_week()
    page = _render(tmp_path, week)["parlays"]
    for t in games["unpriced"]["tickets"]:
        if not t["built"]:
            off = page.split(f'data-kind="{t["kind"]}"')
            assert any(f"<b>Not built:</b> {t['reason']}" in chunk.replace("&#39;", "'") for chunk in off), t["kind"]
            continue
        card = _ticket_html(page, "2026_07_LV_KC2", t["kind"])
        assert t["est_payout"] is None and f"no est. payout: {t['est_payout_reason']}" in card
        assert f"no price: {no.TD_PRICE_MISSING['none']}" in card
    assert not any(t["built"] for t in games["unpriced"]["tickets"] if t["kind"] == "rookie")
    assert f'<div class="mini">{games["none"]["tickets_reason"]}</div>' in page


@needs_node
def test_a_graded_ticket_shows_each_legs_result_and_the_live_meters_mark_their_roi_est(tmp_path):
    import nfl_sgp as sgp
    week, games = _sgp_week()
    out = _render(tmp_path, week)
    page = out["parlays"]
    small = next(t for t in games["final"]["tickets"] if t["kind"] == "small")
    assert small["result"] == sgp.WON
    card = _ticket_html(page, "2026_06_LV_KC", "small")
    assert '<span class="tag good">Won</span>' in card
    assert f"returned ${week['sgp']['stake'] * small['payout']:.2f}" in card
    live = week["sgp"]["live"]["kinds"]
    for kind in sgp.KINDS:
        m = live[kind]
        meters = page.split(f'<div class="panel sgpm" data-kind="{kind}">')[1].split('<div class="panel sgpm"')[0]
        assert f'<b class="num">{m["won"]}</b> won of <b class="num">{m["tickets"]}</b> built' in meters
        if m["roi"] is not None:
            assert f'ROI <b class="num">{_signed(m["roi"] * 100)}%</b> <span class="est">est.</span>' in meters
        else:
            assert f"no return: {m['roi_reason']}" in meters
    assert any(live[k]["roi"] is not None for k in sgp.KINDS)
    # The history's return is missing, and its reason is the payload's.
    h = week["sgp"]["history"]
    assert h["available"] and f"no return: {h['roi_reason']}" in page
    assert week["sgp"]["caveats"]["bias"] in page
    # The week tab's detail carries the same tickets.
    assert "Parlays · 4 of 4 built" in out["week"] and 'data-sgp-id="2026_07_LV_KC|small|' in out["week"]


@needs_node
def test_stakes_quote_gives_the_exact_payout_and_stays_on_the_phone(tmp_path):
    import nfl_sgp as sgp
    import nfl_sgp2 as sgp2
    week, games = _sgp_week()
    t = next(x for x in games["priced"]["tickets"] if x["kind"] == "small")
    key = "|".join(["2026_07_LV_KC", "small", sgp2.VERSION, "+".join(leg["key"] for leg in t["legs"])])
    page = _render(tmp_path, week, store={f"yournfl.sgp.{key}": json.dumps({"odds": "+450", "stake": "20"})})["parlays"]
    card = _ticket_html(page, "2026_07_LV_KC", "small")
    dec = sgp.decimal_from_american(450)
    assert f'Pays <b class="num">${20 * dec:.2f}</b> · profit <b class="num">+${20 * dec - 20:.2f}</b>' in card
    assert f"implies {_pct(1 / dec)}" in card and 'value="+450"' in card and 'value="20"' in card
    # Untyped, a box offers the payload's stake per ticket; with no storage at all the page still draws.
    other = _ticket_html(page, "2026_07_LV_KC", "medium")
    assert f'value="{week["sgp"]["stake"]:g}"' in other
    blocked = _render(tmp_path, week, no_storage=True)["parlays"]
    assert "Parlays" in blocked and 'value="+450"' not in blocked
    # C1-01: the fair-odds line is the linked chance's when its test passed, else the product's
    assert ("Est. chance with same-game links" if week["sgp"]["links"]["ships"] else "Fair odds at the product chance") in blocked


@needs_node
def test_the_apps_reading_of_typed_odds_matches_python(tmp_path):
    import nfl_sgp as sgp
    week, _ = _sgp_week(history=None)
    signed = ["+450", "-120", "\u2212120", "+100", "-100", "+99", "-99.5", "+1250", "+1,250"]
    plain = ["4.50", "4,5", "1.01", "1", "0.9", "12"]
    bad = ["abc", "4.5x", "++450"]
    parsed = _render(tmp_path, week, odds_inputs=signed + plain + bad + [""])["parsed"]
    for text, p in zip(signed, parsed):
        want = sgp.decimal_from_american(float(text.replace("\u2212", "-").replace(",", "")))
        assert (p.get("decimal") is None) == (want is None) and (want is None or p["decimal"] == pytest.approx(want)), text
    for text, p in zip(plain, parsed[len(signed):]):
        v = float(text.replace(",", "."))
        assert (p.get("decimal") == pytest.approx(v)) if v > 1 else ("error" in p), text
    assert all("error" in p for p in parsed[len(signed) + len(plain):-1]) and parsed[-1] is None


@needs_node
def test_a_typed_amount_reads_a_thousands_comma_as_dollars(tmp_path):
    """The amount box is in dollars: "1,000" is a thousand, not one. Only a
    comma before groups of exactly three digits is a thousands separator;
    any other single comma is a decimal point, and anything else is refused."""
    week, _ = _sgp_week(history=None)
    cases = {"20": 20, "$20": 20, "20.50": 20.5, "10,50": 10.5, "1,5": 1.5, "1,000": 1000, "2,500": 2500,
             "$1,000.50": 1000.5, "12,345,678": 12345678, "0,500": 0.5, "1,00": 1.0,
             "1,0000": 1.0, "1,000,00": None, "1,2,3": None, "0": None, "abc": None, "": None}
    stakes = _render(tmp_path, week, stake_inputs=list(cases))["stakes"]
    for (text, want), got in zip(cases.items(), stakes):
        assert got == (pytest.approx(want) if want is not None else None), text


@needs_node
def test_the_week_tabs_tickets_carry_the_backtests_known_bias(tmp_path):
    """Each card quotes the backtest's hit rate for its kind, so the bias
    the rule says goes where the meter is is said in the game's detail too."""
    week, _ = _sgp_week()
    out = _render(tmp_path, week)
    bias = week["sgp"]["caveats"]["bias"]
    assert "tickets hit <b>" in out["week"]
    assert bias in out["week"] and bias in out["parlays"]


@needs_node
def test_the_est_payouts_correction_is_shown_wherever_v1_calls_it_an_upper_bound(tmp_path):
    """v1's words call the est. payout and the live return an upper bound on
    what Stake pays; legs that pull against each other can be priced above
    the product, so the correction found after the rule was fixed is shown
    beside those words, which stay as they were registered."""
    import nfl_sgp as sgp
    week, _ = _sgp_week()
    out = _render(tmp_path, week)
    cav = week["sgp"]["caveats"]
    assert cav["est"] == sgp.EST_PAYOUT and cav["live"] == sgp.LIVE_ROI and cav["est_erratum"] == sgp.EST_ERRATUM
    esc = lambda x: x.replace("'", "&#39;")   # noqa: E731
    for view in ("week", "parlays"):
        page = out[view]
        assert esc(sgp.EST_PAYOUT) in page, view
        assert page.count(esc(sgp.EST_ERRATUM)) >= page.count(esc(sgp.EST_PAYOUT)), view
    meters = out["parlays"].split('id="sgp-meters"')[1]
    live = meters.index(esc(sgp.LIVE_ROI))
    assert esc(sgp.EST_ERRATUM) in meters[live:]
    assert "upper bound" not in (APP / "app.js").read_text()


@needs_node
def test_a_chance_bins_edges_are_printed_exactly(tmp_path):
    """A bin edge of 2.5% reads 2.5%, not a rounded 3% that a ticket shown
    at 2.6% would contradict. v2's history on file has no such edge among
    its bins (its tickets are the likelier ones), so one is added to a copy
    of it: what is tested is the printing, not the data."""
    import nfl_export as nx
    hist = nx.load_sgp_history(nx.SGP2_HISTORY)
    large = hist["kinds"]["large"]
    large["chance_bins"] = [dict(large["chance_bins"][0], lo=0.0, hi=0.025)] + large["chance_bins"]
    week, _ = _sgp_week(history=hist)
    page = _render(tmp_path, week)["parlays"]

    def edge(x):
        d = next(d for d in range(3) if abs(round(x * 100, d) - x * 100) < 1e-9)
        return f"{x * 100:.{d}f}%"
    kinds = week["sgp"]["history"]["kinds"]
    bins = [b for k in kinds.values() for b in k.get("chance_bins") or []]
    assert any(abs(b["hi"] * 1000 - round(b["hi"] * 1000)) < 1e-9 and round(b["hi"] * 1000) % 10 for b in bins)
    for b in bins:
        assert f'<td class="n">{edge(b["lo"])}-{edge(b["hi"])}</td>' in page, b


@needs_node
def test_with_no_backtest_or_no_tickets_the_page_says_why(tmp_path):
    week, _ = _sgp_week(history=None)
    page = _render(tmp_path, week)["parlays"]
    assert week["sgp"]["history"]["reason"] in page
    old = dict(week, games=[{k: v for k, v in g.items() if k not in ("tickets", "tickets_reason")}
                            for g in week["games"]])
    old.pop("sgp")
    out = _render(tmp_path, old)
    assert "before the same-game tickets existed" in out["parlays"] and "Parlays ·" not in out["week"]


# ---------------------------------------------------------------- v2 in the app
#
# The same week grown by the games v2 changes: one not confident (its four
# v2 tickets unbuilt for the one reason), one not confident with v1's tickets
# logged before v1 was retired, and a final whose only tickets are v1's,
# graded - each as nfl_predict.show_tickets shows it, the sgp block built
# from a log of all of them.

def _esc(x):
    return str(x).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;") \
        .replace("'", "&#39;")


def _cap(x):
    return x if re.match(r"v\d", x) else x[:1].upper() + x[1:]


def _american(x):
    """American odds as app.js's odds() prints them (Math.round, a typographic minus)."""
    import math
    r = math.floor(x + 0.5)
    return f"+{r}" if r > 0 else f"−{abs(r)}" if r < 0 else "0"


def _v2_week():
    import nfl_export as nx
    import nfl_predict as npd
    import nfl_sgp as sgp
    _, base = _sgp_week()
    games = dict(base)
    shaky = _ticket_game("2026_07_NYJ_BUF", home="BUF", away="NYJ", home_prob=0.55, pick="BUF", pick_prob=0.55)
    npd.show_tickets(shaky, npd.game_tickets(shaky, shaky["market"], {}, TICKETS_FIRST))
    both = _ticket_game("2026_07_MIA_NE", home="NE", away="MIA", home_prob=0.4, pick="MIA", pick_prob=0.6)
    npd.show_tickets(both, npd.game_tickets(both, both["market"], {}, TICKETS_FIRST, version=sgp.VERSION)
                     + npd.game_tickets(both, both["market"], {}, TICKETS_FIRST))
    old = _ticket_game("2026_06_SEA_SF", home="SF", away="SEA", status="final", week=6,
                       kickoff="2026-10-18T23:05:00Z", score={"home": 24, "away": 17})
    result = sgp.outcome("SF", "SEA", 24, 17, players={"kc1": 1, "kc2": 0, "kc3": 0, "lv1": 0, "lv2": 0})
    npd.show_tickets(old, [sgp.grade_ticket(t, result) for t in npd.game_tickets(
        old, old["market"], {}, TICKETS_FIRST, version=sgp.VERSION)])
    old["tickets_graded"] = True
    games.update(shaky=shaky, both=both, old=old)
    for g in (games["priced"], games["unpriced"], games["final"]):
        npd.show_tickets(g, g["tickets"])
    log = {"picks": {g["game_id"]: {"kickoff": g["kickoff"], "tickets": (g.get("tickets") or []) + (g.get("tickets_v1") or []),
                                    "tickets_graded": g.get("tickets_graded", False)}
                     for g in games.values() if g.get("tickets") or g.get("tickets_v1")}}
    order = ["final", "old", "none", "priced", "both", "shaky", "unpriced"]
    week = {"season": 2026, "week": 7, "label": "Week 7", "games": [games[k] for k in order], "caveats": {},
            "sgp": nx.sgp_block(log, nx.load_sgp_history(nx.SGP2_HISTORY), nx.load_sgp_history())}
    return json.loads(json.dumps(week)), json.loads(json.dumps(games))


def _card_of(html, game_id, kind, version):
    """One ticket card of a given rule's version: from its card to the next."""
    marker = f'data-sgp-id="{game_id}|{kind}|{version}|'
    assert marker in html, (game_id, kind, version)
    at = html.index(marker)
    starts = [m.start() for m in re.finditer(r'<div class="tkt(?: off)?" data-kind="', html)]
    start = max(i for i in starts if i < at)
    nxt = min((i for i in starts if i > at), default=None)
    return html[start:nxt]


@needs_node
def test_a_game_that_is_not_confident_says_why_once_and_the_confident_ones_come_first(tmp_path):
    import nfl_sgp2 as sgp2
    week, games = _v2_week()
    out = _render(tmp_path, week)
    page, wk = out["parlays"], out["week"]
    reason = sgp2.not_confident(sgp2.CONFIDENT)
    assert games["shaky"]["tickets_reason"] == reason == games["both"]["tickets_reason"]
    assert not any(t["built"] for t in games["shaky"]["tickets"])
    for view in (page, wk):
        # Once for each of the two games, never as four unbuilt tickets.
        assert view.count(f'<div class="mini">{_esc(reason)}</div>') == 2
        assert f"<b>Not built:</b> {_esc(reason)}" not in view
        assert 'data-sgp-id="2026_07_NYJ_BUF|' not in view and 'data-sgp-id="2026_07_MIA_NE|small|sgp-v2|' not in view
    assert "Parlays · none built" in wk and "Parlays · none built · v1 retired" in wk
    # The pick beside the reason, from the tickets the payload logged.
    t = games["shaky"]["tickets"][0]
    assert f'pick</span> <b>{t["pick"]}</b> <span class="num">{_pct(t["pick_prob"])}</span>' in page
    assert f'Pick <b>{t["pick"]}</b> <span class="num">{_pct(t["pick_prob"])}</span> · confident from {_bar(t["confident"])}' in wk
    # Confident games first, then the other cards, then the one-line list.
    confident = page.index('data-sgp-id="2026_07_LV_KC|small|sgp-v2|')
    v1_only = page.index('data-sgp-id="2026_07_MIA_NE|small|sgp-v1|')
    listed = page.index('<div class="card sgpothers">')
    assert confident < v1_only < listed < page.index(f'<div class="mini">{_esc(reason)}</div>', listed)
    n_confident = sum(any(t.get("confident_game") for t in g.get("tickets") or []) for g in week["games"])
    assert page.count('<span class="tag good">Confident</span>') == n_confident
    assert f"{n_confident} of {len(week['games'])} games here are confident" in page


@needs_node
def test_v1s_kept_tickets_are_folded_under_v2s_and_read_beside_v1s_meters(tmp_path):
    import nfl_predict as npd
    import nfl_sgp as sgp
    week, games = _v2_week()
    out = _render(tmp_path, week)
    page = out["parlays"]
    v1 = week["sgp"]["v1"]
    assert v1["retired"] and _esc(v1["retired_note"]) in page and _esc(v1["retired_note"]) in out["week"]
    for key in ("both", "old"):
        kept = games[key]["tickets_v1"]
        assert f"v1 (retired) · {sum(t['built'] for t in kept)} of {len(kept)} built" in page
    # A v1 ticket quotes v1's history, not v2's, and carries no "built by another rule" line.
    h = v1["history"]
    whole = max(h["periods"].items(), key=lambda p: p[1][1] - p[1][0])[0]
    m = h["kinds"]["small"]["meters"][whole]
    card = _card_of(page, "2026_07_MIA_NE", "small", sgp.VERSION)
    assert f'tickets hit <b>{_pct(m["hit_rate"])}</b> of {m["won"] + m["lost"]:,}' in card
    assert "Built by rule" not in card
    # The final with only v1's tickets: the payload's reason, and v1's graded ticket under it.
    assert games["old"]["tickets"] is None and games["old"]["tickets_reason"] == npd.NO_LIVE_TICKETS_LOGGED
    assert f'<div class="mini">{_esc(npd.NO_LIVE_TICKETS_LOGGED)}</div>' in page
    small = next(t for t in games["old"]["tickets_v1"] if t["kind"] == "small")
    chip = {sgp.WON: "Won", sgp.LOST: "Lost"}[small["result"]]
    assert f">{chip}</span>" in _card_of(page, "2026_06_SEA_SF", "small", sgp.VERSION)
    # v1's own meters, folded under v2's: its live record of these logged tickets.
    meters = page.split('id="sgp-meters"')[1]
    assert "v1 (retired) · how its tickets have done" in meters
    for kind in sgp.KINDS:
        lm = v1["live"]["kinds"][kind]
        panel = meters.split(f'<div class="panel sgpm" data-kind="{kind}">')[2].split('<div class="panel sgpm"')[0]
        assert f'<b class="num">{lm["won"]}</b> won of <b class="num">{lm["tickets"]}</b> built' in panel


@needs_node
def test_v2s_meters_carry_the_coverage_and_the_chosen_pair_is_the_payloads(tmp_path):
    week, _ = _v2_week()
    page = _render(tmp_path, week)["parlays"]
    s = week["sgp"]
    h, c = s["history"], s["caveats"]
    whole = max(h["periods"].items(), key=lambda p: p[1][1] - p[1][0])[0]
    for kind in s["kinds"]:
        panel = page.split(f'<div class="panel sgpm" data-kind="{kind}">')[1].split('<div class="panel sgpm"')[0]
        cov = h["kinds"][kind]["coverage"][whole]
        assert f"built in {_pct(cov)} of {h['games'][whole]:,} games" in panel
        m = h["kinds"][kind]["meters"][whole]
        assert f'hit <b>{_pct(m["hit_rate"])}</b> <span class="mini">· product said {_pct(m["mean_chance"])}</span>' in panel
        assert f"no return: {_esc(m['roi_reason'])}" in panel
    assert f", {h['confident_games'][whole]:,} of them confident" in page
    assert f", {s['live']['confident_games']:,} of them confident" in page
    # The pair, the rule's sentence on how it was chosen, and the DEV figures that chose it.
    ch = h["chosen"]
    dev = ch["dev"]["small"]
    assert (s["confident"], s["td_floor"]) == (ch["confident"], ch["td_floor"])
    assert f'the pick\'s chance is <b class="num">{_bar(s["confident"])}</b> or more' in page
    assert f'only at <b class="num">{_bar(s["td_floor"])}</b> or more' in page
    assert _esc(_cap(c["rules"]["chosen"])) in page and _esc(c["edge_v2"]) in page
    assert (f"built in {_pct(dev['coverage'])} of {ch['dev']['games']:,} games and hit {_pct(dev['hit_rate'])} "
            f"({dev['won']} of {dev['won'] + dev['lost']})") in page
    assert f"{ch['cleared']} of {ch['pairs']} pairs built it in {_pct(ch['coverage_min'], 0)} or more" in page
    assert "chose the pair" in page and "untouched" in page
    # Every pair of the grid, per period - the chosen one marked - report-only.
    grid = page.split("Every pair of the grid, and v2 beside v1")[1]
    periods = [n for n in h["periods"] if n != whole]
    table = grid.split('class="tight sgpgrid"')[1].split("</table>")[0]
    assert table.count("<tr") == len(h["grid"]["rows"]) + 1
    for r in h["grid"]["rows"]:
        label = f"{_bar(r['confident'])} · {_bar(r['td_floor'])}"
        row = table.split(f'<td class="nowrap">{label}')[1].split("</tr>")[0]
        for n in periods:
            sm = r["periods"][n]["small"]
            assert f'{_pct(sm["hit_rate"])}<div class="mini">in {_pct(sm["coverage"], 0)}</div>' in row, (label, n)
    chosen = f'<tr class="chosen"><td class="nowrap">{_bar(s["confident"])} · {_bar(s["td_floor"])}'
    assert table.count('<tr class="chosen">') == 1 and chosen in table
    assert _esc(_cap(h["alt_small"]["rule"])) in grid and _esc(_cap(h["v1_same_games"]["note"])) in grid
    # v2's rule sentences in the rule's fold.
    for k, sentence in c["rules"].items():
        assert _esc(sentence) in page, k


@needs_node
def test_what_was_found_after_v2s_rule_was_fixed_is_said_beside_the_choice_in_the_payloads_words(tmp_path):
    """The rule's "hit rate always rises" claim, counted against DEV's grid,
    beside the pair it chose; and what "untouched" covers - beside the rule's
    sentence, under SMALL's period table (where the untouched row is) and
    beside SMALL the other way."""
    import nfl_sgp2 as sgp2
    week, _ = _v2_week()
    page = _render(tmp_path, week)["parlays"]
    s = week["sgp"]
    h, c = s["history"], s["caveats"]
    assert c["untouched"] == sgp2.UNTOUCHED_NOTE
    chosen = page.split('<div class="panel sgpchosen">')[1].split('<div class="panel')[0]
    assert f'<div class="mini sgprises">{_esc(h["chosen"]["rises"]["note"])}</div>' in chosen
    untouched = f'<div class="mini sgpuntouched">{_esc(c["untouched"])}</div>'
    assert untouched in chosen
    meters = page.split('id="sgp-meters"')[1].split('<div class="panel sgpchosen">')[0]
    panel = lambda kind: meters.split(f'<div class="panel sgpm" data-kind="{kind}">')[1].split(  # noqa: E731
        '<div class="panel sgpm"')[0]
    assert untouched in panel("small")
    for kind in ("rookie", "medium", "large"):
        assert "sgpuntouched" not in panel(kind), kind
    alt = page.split("the other way · report-only")[1].split("</table>")[0]
    assert untouched in alt
    # v1's retired meters have no "untouched" span, so no such note.
    v1 = page.split("v1 (retired) · how its tickets have done")[1]
    assert "sgpuntouched" not in v1 and "sgprises" not in v1


def _odds_week():
    """The v2 week with each game's TD lists as nfl_predict.run shows them:
    the top 3 beside the whole list, each player's anytime-TD price - the
    priced game's from the fixture, none bought for the other - and the
    final's logged before the lists kept one."""
    import nfl_export as nx
    import nfl_predict as npd
    week, _ = _v2_week()
    by_id = {g["game_id"]: g for g in week["games"]}
    for gid in ("2026_07_LV_KC", "2026_07_LV_KC2", "2026_06_LV_KC"):
        g = by_id[gid]
        for side in ("home", "away"):
            g[f"{side}_td"] = [dict(p) for p in g[f"{side}_td_all"][:npd.TD_SHOWN]]
    npd.attach_td_prices(by_id["2026_07_LV_KC"], _td_fixture_prices(by_id["2026_07_LV_KC"]))
    npd.attach_td_prices(by_id["2026_07_LV_KC2"], {})
    npd.show_td_prices(by_id["2026_06_LV_KC"])
    week["caveats"] = {"td_odds": nx.CAVEATS["td_odds"]}
    return json.loads(json.dumps(week)), by_id


def _td_row(html, name):
    at = html.index(f"<b>{_esc(name)}</b>")
    start = html.rindex('<li class="tdp">', 0, at)
    end = html.find('<li class="tdp">', at)
    return html[start:end if end > 0 else None]


@needs_node
def test_every_td_scorer_shows_his_odds_beside_our_chance_or_why_not(tmp_path):
    import nfl_odds as no
    import nfl_predict as npd
    week, games = _odds_week()
    out = _render(tmp_path, week)
    td = out["td"]
    cards = td.split('<div class="card tdgame"')[1:]
    shown = [g for g in week["games"] if g.get("home_td") or g.get("away_td")]
    assert len(cards) == len(shown)
    by_card = dict(zip((g["game_id"] for g in shown), cards))
    priced = games["2026_07_LV_KC"]
    for side in ("home", "away"):
        for p in priced[f"{side}_td_all"]:
            row = _td_row(by_card[priced["game_id"]], p["name"])
            assert f'<span class="num lead">{_pct(p["prob"], 0)}</span>' in row
            o = p["price"]
            if o["american"] is not None:
                assert f'<span class="num">{_american(o["american"])}</span> <span class="est">est.</span>' in row
                assert f'books <span class="num">{_pct(o["implied"], 0)}</span>' in row
                assert "no odds" not in row
            else:
                assert f"no odds: {_esc(o['missing'])}" in row and "books" not in row
    assert any(p["price"]["american"] is None for p in priced["home_td_all"])
    assert all(p["price"]["american"] is not None for p in priced["away_td_all"])
    # One reason for a whole list is said once above it, not beside every player.
    for gid, why in (("2026_07_LV_KC2", no.TD_PRICE_MISSING["none"]), ("2026_06_LV_KC", npd.NO_TD_PRICE_LOGGED)):
        card = by_card[gid]
        assert card.count(f'<div class="mini tdnoodds">Odds: {_esc(why)}</div>') == 2, gid
        assert "no odds:" not in card and "books <span" not in card and "tdodds" not in card
    # Every price beside a scorer is marked est., and the note beside the odds is the payload's.
    for view in ("td", "week"):
        chunks = out[view].split('<span class="end tdodds"')[1:]
        assert chunks and all('<span class="est">est.</span>' in c.split("</li>")[0] for c in chunks), view
        assert _esc(week["caveats"]["td_odds"]) in out[view], view
    # A ticket's TD leg says the chance its price implies, as the lists do.
    for t in priced["tickets"]:
        card = _card_of(out["parlays"], priced["game_id"], t["kind"], t["version"])
        for leg in t["legs"]:
            if leg["kind"] == "TD" and leg.get("implied") is not None:
                assert f'books {_pct(leg["implied"], 0)}' in card


def _local_stamp(iso):
    """app.js's localStamp in the same node, locale and time zone as _render."""
    script = ("console.log(new Date(process.argv[1]).toLocaleString(undefined, "
              "{ weekday: 'short', day: 'numeric', month: 'short', hour: 'numeric', minute: '2-digit' }))")
    return subprocess.run(["node", "-e", script, iso], capture_output=True, text=True, check=True).stdout.strip()


@needs_node
def test_each_scorers_odds_say_in_plain_view_how_many_books_the_best_price_and_when_seen(tmp_path):
    """A tooltip is never seen on a phone, the app's main screen: how many
    books quoted him, the best price (marked est., as a ticket leg's is) and
    when the price was seen are mini text under his name - and a price from
    one book says in words that it is not a consensus."""
    week, _ = _odds_week()
    game = next(g for g in week["games"] if g["game_id"] == "2026_07_LV_KC")
    priced = [p for p in game["away_td_all"] if p["price"]["american"] is not None]
    many, one = priced[0], priced[1]                # one list, so one panel holds both
    assert many["price"]["books"] >= 2
    for lst in ("away_td_all", "home_td_all", "away_td", "home_td"):
        for p in game[lst]:
            if p["gsis_id"] == one["gsis_id"]:
                p["price"].update(books=1, best_american=p["price"]["american"], best_book="One Book")
    out = _render(tmp_path, week)
    for view in ("td", "week"):
        # The priced game's own touchdown list: the one panel with the one-book price in it.
        card = next(c for c in out[view].split('<div class="panel"><div class="eyebrow">') if "One Book" in c)
        row = _td_row(card, many["name"])
        o = many["price"]
        assert "title=" not in row.split('<span class="end tdodds"')[1].split(">")[0], view
        assert f"odds: {o['books']} books" in row, view
        assert (f'best <span class="num">{_american(o["best_american"])}</span> <span class="est">est.</span>'
                f' ({_esc(o["best_book"])})') in row, view
        assert f"seen {_esc(_local_stamp(o['as_of']))}" in row, view
        single = _td_row(card, one["name"])
        assert "odds: one book's price, not a consensus (One Book)" in single, view
        assert "best <span" not in single and f"seen {_esc(_local_stamp(one['price']['as_of']))}" in single, view


def _last5_week():
    """_odds_week() with each listed player's last games attached as
    nfl_predict.run attaches them (nfl_form.attach_player_last5), from a small
    schedule: Tom Runner has five before week 7 - one of them last season, for
    DEN - Sam Tight two, the rest none. KC's week-5 game has snap counts and
    no box score yet."""
    import nfl_form as nform
    week, _ = _odds_week()
    games = pd.DataFrame([
        ("2025_17_DEN_LV", 2025, "REG", "2025-12-28 21:25", "LV", "DEN", 20, 23),
        ("2026_01_KC_LAC", 2026, "REG", "2026-09-10 00:15", "LAC", "KC", 20, 23),
        ("2026_02_BUF_KC", 2026, "REG", "2026-09-20 17:00", "KC", "BUF", 31, 31),
        ("2026_04_KC_DEN", 2026, "REG", "2026-10-04 20:25", "DEN", "KC", 10, 30),
        ("2026_05_LV_KC", 2026, "REG", "2026-10-11 17:00", "KC", "LV", 27, 3),
        ("2026_06_LV_KC", 2026, "REG", "2026-10-18 20:25", "KC", "LV", 27, 20),
    ], columns=["game_id", "season", "game_type", "kickoff", "home", "away", "home_score", "away_score"])
    games["kickoff"] = pd.to_datetime(games["kickoff"])
    games["played"], games["neutral"] = True, 0
    cols = ["game_id", "gsis_id", "team", "carries", "targets", "receptions", "rushing_yards",
            "receiving_yards", "rushing_tds", "receiving_tds", "has_stats"]
    lines = pd.DataFrame([
        ("2025_17_DEN_LV", "kc1", "DEN", 11, 1, 1, 47, 6, 1, 0, True),
        ("2026_01_KC_LAC", "kc1", "KC", 14, 3, 2, 61, 18, 0, 0, True),
        ("2026_02_BUF_KC", "kc1", "KC", 19, 2, 2, 83, 11, 0, 1, True),
        ("2026_04_KC_DEN", "kc1", "KC", 17, 4, 3, 72, 24, 2, 0, True),
        ("2026_04_KC_DEN", "kc2", "KC", 0, 7, 5, 0, 66, 0, 0, True),
        ("2026_05_LV_KC", "kc1", "KC", 0, 0, 0, 0, 0, 0, 0, False),
        ("2026_06_LV_KC", "kc1", "KC", 22, 2, 1, 104, 9, 1, 0, True),
        ("2026_06_LV_KC", "kc2", "KC", 1, 6, 4, 3, 51, 0, 1, True),
    ], columns=cols)
    lines["name"], lines["position"], lines["offense_pct"], lines["in_snaps"] = lines["gsis_id"], "RB", 0.6, True
    history = nform.PlayerHistory(lines, games)
    for g in week["games"]:
        nform.attach_player_last5(g, history)
    return json.loads(json.dumps(week))


def _short_day(iso):
    """app.js's shortDay in the same node, locale and time zone as _render."""
    script = ("console.log(new Date(`${process.argv[1]}T12:00:00Z`).toLocaleDateString(undefined, "
              "{ month: 'short', day: 'numeric', timeZone: 'UTC' }))")
    return subprocess.run(["node", "-e", script, iso], capture_output=True, text=True, check=True).stdout.strip()


@needs_node
def test_each_scorers_last_games_are_folded_under_him_from_the_payload(tmp_path):
    week = _last5_week()
    out = _render(tmp_path, week)
    game = next(g for g in week["games"] if g["game_id"] == "2026_07_LV_KC")
    runner = next(p for p in game["home_td_all"] if p["gsis_id"] == "kc1")
    tight = next(p for p in game["home_td_all"] if p["gsis_id"] == "kc2")
    none = next(p for p in game["home_td_all"] if p["gsis_id"] == "kc3")
    assert len(runner["last5"]) == 5 and runner["last5_reason"] is None
    assert len(tight["last5"]) == 2 and tight["last5_reason"] == "2 NFL games on file"
    assert none["last5"] == [] and none["last5_reason"] == "no NFL games on file"
    marker = {"td": '<div class="card tdgame"', "week": '<details class="match"'}
    for view in ("td", "week"):
        # The week-7 game with the whole list: the one card where Sam Tight has two games.
        cards = [c for c in out[view].split(marker[view])[1:] if "Last 2 games" in c]
        assert len(cards) == 1, view
        card = cards[0]
        row = _td_row(card, runner["name"])
        fold = row.split('<details class="tdl5">')[1].split("</details>")[0]
        assert '<summary><span>Last 5 games</span><span class="more">Show</span></summary>' in fold, view
        trs = fold.split("<tbody>")[1].split("<tr>")[1:]
        assert len(trs) == 5, view
        for tr, b in zip(trs, runner["last5"]):
            assert f"<td>{_esc(_short_day(b['date']))}" in tr
            assert f'<td class="n">{b["carries"]}/{b["targets"]}<span class="mini">{b["receptions"]} rec</span></td>' in tr
            assert f'<td class="n">{b["yards"]}</td>' in tr
            assert f'<td class="n{" yes" if b["scored"] else ""}">{b["tds"]}</td>' in tr
            where = "@" if b["home"] is False else ""
            assert f"<td>{where}{b['opponent']}" in tr
        # Last season's game, played for another team, says both.
        old = trs[-1]
        assert '<span class="mini">2025</span>' in old and '<span class="mini">for DEN</span>' in old
        assert "for KC" not in fold and fold.count('<span class="mini">2025</span>') == 1
        short = _td_row(card, tight["name"])
        assert "Last 2 games <span class=\"mini\">· 2 NFL games on file</span>" in short, view
        assert short.split("<tbody>")[1].count("<tr>") == 2
        empty = _td_row(card, none["name"])
        assert '<div class="tdl5 mini">Last games: no NFL games on file</div>' in empty and "<table" not in empty
        # The week-5 box score is not in: said once above each team's list, from the payload.
        for side, where in (("home", ""), ("away", "@")):
            missing = game[f"{side}_td_last5_missing"]
            assert [(m["opponent"], m["home"]) for m in missing] == [(game["away" if side == "home" else "home"],
                                                                      side == "home")]
            note = (f"No box score on file yet for {_esc(_short_day(missing[0]['date']))} {where}"
                    f"{missing[0]['opponent']}: each player's last games leave it out.")
            assert card.count(note) == 1, (view, side)
    # The game already played reads only what came before its own kickoff.
    final = next(g for g in week["games"] if g["game_id"] == "2026_06_LV_KC")
    first = next(p for p in final["home_td_all"] if p["gsis_id"] == "kc1")
    assert [b["date"] for b in first["last5"]][0] == "2026-10-04" and first["last5_reason"] == "4 NFL games on file"


def _form_week():
    """_odds_week() with each team's last games and our call before each,
    as nfl_predict.run builds them (nfl_form.form with the pick log): KC won
    at home as our favourite, lost at DEN as our favourite (the away side,
    1 - DEN's chance) and won a playoff game last season before the log
    began; LV lost at KC as our underdog and won at NE with a line logged
    after kickoff."""
    import nfl_form as nform
    week, _ = _odds_week()
    games = pd.DataFrame([
        ("2025_19_HOU_KC", 2025, 19, "WC", "2026-01-11 01:00", "KC", "HOU", 24, 10),
        ("2026_04_KC_DEN", 2026, 4, "REG", "2026-10-04 17:00", "DEN", "KC", 30, 20),
        ("2026_04_LV_NE", 2026, 4, "REG", "2026-10-04 20:25", "NE", "LV", 13, 21),
        ("2026_05_LV_KC", 2026, 5, "REG", "2026-10-11 17:00", "KC", "LV", 27, 3),
    ], columns=["game_id", "season", "week", "game_type", "kickoff", "home", "away", "home_score", "away_score"])
    games["kickoff"] = pd.to_datetime(games["kickoff"])
    games["played"], games["neutral"] = True, 0
    picks = {
        "2026_05_LV_KC": {"home": "KC", "away": "LV", "home_prob": 0.7, "last_logged": "2026-10-11T12:00:00Z"},
        "2026_04_KC_DEN": {"home": "DEN", "away": "KC", "home_prob": 0.45, "last_logged": "2026-10-04T12:00:00Z"},
        "2026_04_LV_NE": {"home": "NE", "away": "LV", "home_prob": 0.6, "last_logged": "2026-10-04T21:00:00Z"},
    }
    for g in week["games"]:
        kick = pd.Timestamp(g["kickoff"])
        for side in ("home", "away"):
            g[f"{side}_form"] = nform.form(games, g[side], kick, g["season"], picks=picks)
    return json.loads(json.dumps(week))


@needs_node
def test_each_teams_last_games_show_the_result_score_and_our_call_before_kickoff(tmp_path):
    import nfl_form as nform
    week = _form_week()
    page = _render(tmp_path, week)["week"]
    game = next(g for g in week["games"] if g["game_id"] == "2026_07_LV_KC")
    expect = {"KC": [("", "W", "27-3", "favourite", 0.7), ("@", "L", "20-30", "favourite", 0.55),
                     ("", "W", "24-10", None, nform.NOT_LOGGED)],
              "LV": [("@", "L", "3-27", "underdog", 0.3), ("@", "W", "21-13", None, nform.LOGGED_LATE)]}
    for side in ("away", "home"):
        code, form = game[side], game[f"{side}_form"]
        n = len(form["last5"])
        panel = page.split(f'<div class="eyebrow">{code} · last {n}</div>')[1].split("</table>")[0]
        assert "<th>Our call</th>" in panel
        trs = panel.split("<tbody>")[1].split("<tr>")[1:]
        assert len(trs) == n == len(expect[code])
        for tr, b, (mark, result, score, word, call) in zip(trs, form["last5"], expect[code]):
            assert (b["result"], b["score"]) == (result, score)
            assert f"<td>{_esc(_short_day(b['date']))}" in tr and f"<td>{mark}{b['opponent']}</td>" in tr
            assert f'<span class="res {result.lower()}"' in tr and f">{result}</span>" in tr
            assert f'<td class="n">{score}</td>' in tr
            if word:
                assert b["our_prob"] == pytest.approx(call)
                assert f'<td class="call">{word} <span class="num">{_pct(b["our_prob"], 1)}</span></td>' in tr
            else:
                assert b["our_prob"] is None
                assert f'<td class="call"><span class="mini">{call}</span></td>' in tr
    # Last season's playoff game says its year and its round, from the payload.
    old = page.split(f'<div class="eyebrow">KC · last 3</div>')[1].split("</table>")[0].split("<tr>")[-1]
    assert '<span class="mini">2026</span><span class="mini">WC</span>' in old
    # The record and the dots are still on the card.
    assert '<span class="rec num">' in page and '<span class="last5">' in page
    # A file written before the calls were draws the table without the column.
    for g in week["games"]:
        for side in ("home", "away"):
            for b in g[f"{side}_form"]["last5"]:
                for k in ("our_prob", "our_favourite", "logged_at", "our_reason", "game_id"):
                    b.pop(k)
    old_page = _render(tmp_path, week)["week"]
    assert "Our call" not in old_page and '<table class="tight f5">' in old_page


@needs_node
def test_a_week_written_before_the_odds_or_v2_still_draws_and_says_so(tmp_path):
    """The committed week.json may be the runner's output from before v2 and
    the TD odds: the app draws it, and says the odds are not in the file."""
    week = json.loads((APP / "data" / "week.json").read_text())
    out = _render(tmp_path, week)
    assert "Parlays" in out["parlays"] and "Touchdowns" in out["td"]
    lists = [p for g in week["games"] for k in ("home_td_all", "away_td_all") for p in g.get(k) or []]
    if not any("price" in p for p in lists):
        assert "written before the touchdown lists carried the books" in out["td"]
    old, _ = _sgp_week()
    assert "written before the touchdown lists carried the books" in _render(tmp_path, old)["td"]


def test_the_odds_and_parlays_tab_code_types_no_number_the_payload_could_give():
    """The odds beside each scorer and the Parlays tab's own lines read every
    figure from week.json, as the tickets' block does."""
    js = (APP / "app.js").read_text()
    odds = js.split("// The books' anytime-TD price beside our chance")[1].split("// One line on the closed card")[0]
    tab = js.split("async parlays() {")[1].split("async teams() {")[0]
    for name, block in (("odds", odds), ("parlays", tab)):
        code = re.sub(r"^\s*//.*$", "", block, flags=re.M)
        assert not re.findall(r"\d%|\$\d|\b(?:19|20)\d\d\b|[+−-]\d{3}\b", code), name
        assert "fetch(" not in code and "localStorage" not in code, name


@needs_node
def test_the_td_against_the_books_card_shows_the_payloads_numbers_marked_est(tmp_path):
    """Every number on the card is the payload's (nfl_export.td_vs_books),
    every return is marked est., and an empty group or record says so."""
    import sys
    import nfl_export as nx
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_nfl_td_vs_books import _log
    payload = nx.td_vs_books(_log())
    head = RENDER_JS.split("(async () => {")[0]
    script = head + "process.stdout.write(vm.runInContext(`tdBooksCard(${process.env.BOOKS})`, ctx));\n"
    (tmp_path / "week.json").write_text("{}")
    (tmp_path / "store.json").write_text("{}")
    (tmp_path / "books.js").write_text(script)

    def card(p):
        out = subprocess.run(["node", str(tmp_path / "books.js"), str(APP / "app.js"), str(tmp_path / "week.json"),
                              str(tmp_path / "store.json")], capture_output=True, text=True,
                             env=dict(os.environ, BOOKS=json.dumps(p)))
        assert out.returncode == 0, out.stderr
        return out.stdout

    html = card(payload)
    for key, label in (("top3", "Our top 3"), ("all", "Every priced player")):
        g = payload["groups"][key]
        row = html.split(label)[1].split("</tr>")[0]
        assert f"{g['n']} picks, {g['games']} games" in row
        assert _pct(g["rate"], 0) in row and _pct(g["ours"], 0) in row and _pct(g["books"], 0) in row
        assert f"{_signed(g['roi'] * 100)}%" in row and '<span class="est">est.</span>' in row
        assert f"{_signed(g['roi_low'] * 100)}% to {_signed(g['roi_high'] * 100)}%" in row
    assert _esc(nx.TD_VS_BOOKS_DEFINITION) in html
    assert "2026 week 14 (1 week)" in html
    assert "No graded touchdown pick with a price yet." in card(nx.td_vs_books({"picks": {}}))
    one = nx.td_vs_books({"picks": {k: v for k, v in _log()["picks"].items() if k == "2026_14_LV_KC"}})
    assert "no interval: one game" in card(one)


# ---------------------------------------------------------------- late season and the lines' sides

def _lines_game(**kw):
    return _ticket_game("2026_07_LV_KC", model_spread=-9.0, market_spread=-6.5, model_total=50.5,
                        market_total=47.5, spread_pick={"team": "KC", "line": -6.5, "edge": 2.5},
                        total_pick={"side": "OVER", "line": 47.5, "edge": 3.0}, **kw)


@needs_node
def test_the_models_side_on_the_lines_shows_only_once_its_gate_opened(tmp_path):
    week = {"season": 2026, "week": 7, "label": "Week 7", "games": [_lines_game()],
            "caveats": {"lines": "THE LINES NOTE"}, "spread_enabled_at": None, "total_enabled_at": None}
    html = _render(tmp_path, week)["week"]
    # Gates shut (today's data): the numbers stay, no side, and the note sits in the fold.
    assert "Model's side" not in html
    assert "model: " in html and "THE LINES NOTE" in html
    assert html.index("THE LINES NOTE") > html.index("How the number is built")
    week["spread_enabled_at"] = 2.0
    html = _render(tmp_path, week)["week"]
    assert html.count("Model's side") == 1 and "Model's side: KC" in html
    week.update(spread_enabled_at=None, total_enabled_at=1.5)
    html = _render(tmp_path, week)["week"]
    assert html.count("Model's side") == 1 and "Model's side: over" in html


def test_the_rest_caveat_is_only_for_the_regular_seasons_last_two_weeks():
    import nfl_export as nx
    confirm = "2020-2025"
    bt = {"periods": {"confirm": [2020, 2025]},
          "winner": {"blend": {confirm: {"accuracy": 0.66, "market_accuracy": 0.66}}},
          "spread": {confirm: {"0": {"hit_rate": 0.5}}}, "total": {confirm: {"0": {"hit_rate": 0.5}}},
          "value": {"enabled_at": None}}
    for week, game_type, want in [(16, "REG", False), (17, "REG", True), (18, "REG", True),
                                  (19, "WC", False), (17, None, False), (None, None, False)]:
        assert ("rest" in nx.caveats(bt, week=week, game_type=game_type)) is want, (week, game_type)
    assert nx.caveats(bt, week=17, game_type="REG")["rest"] == nx.REST


@needs_node
def test_the_late_season_rest_warning_sits_once_above_each_list_with_the_price_times(tmp_path):
    import nfl_export as nx
    early = _ticket_game("2026_17_LV_KC", week=17, kickoff="2099-01-03T18:00:00Z")
    late = _ticket_game("2026_17_LV_KC2", week=17, kickoff="2099-01-03T21:25:00Z")
    early["market"]["as_of"], late["market"]["as_of"] = "2099-01-01T15:00:00Z", "2099-01-02T15:00:00Z"
    week = {"season": 2026, "week": 17, "label": "Week 17", "games": [early, late], "caveats": {"rest": nx.REST}}
    out = _render(tmp_path, week)
    for tab in ("week", "td", "parlays"):
        assert out[tab].count(nx.REST) == 1, tab
        note = out[tab].split(nx.REST, 1)[1].split("</div>", 1)[0]
        assert note.startswith(" Prices are from ") and " to " in note, (tab, note)
    # One price time: said once. None: said so, never a made-up time.
    late["market"]["as_of"] = early["market"]["as_of"]
    note = _render(tmp_path, week)["week"].split(nx.REST, 1)[1].split("</div>", 1)[0]
    assert note.startswith(" Prices are from ") and " to " not in note
    for g in (early, late):
        g["market"].pop("as_of")
    assert "No prices fetched yet for the games still to play." in _render(tmp_path, week)["week"]
    # Week 16: no line anywhere.
    week["caveats"] = {}
    out = _render(tmp_path, week)
    assert not any('warnbox rest' in out[tab] for tab in ("week", "td", "parlays"))


# ---------------------------------------------------------------- the phone redesign (H1)

def test_the_live_week_and_band_code_types_no_result():
    """H1-16: the band, calibration and value sentences come from week.json;
    nothing in the live-week code is a typed percentage or season."""
    js = (APP / "app.js").read_text()
    for start, end in (("// live:begin", "// live:end"), ("function bandSaid(", "function gameRow("),
                       ("function upsetCard(", "// ---------------------------------------------------------------- the live week")):
        block = js.split(start)[1].split(end)[0]
        code = re.sub(r"^\s*//.*$", "", block, flags=re.M)
        assert not re.findall(r"\d%|\b(?:19|20)\d\d\b", code), start
    for typed in ("about 60% won about 59%", "lost money in 2016-2025", "of 2016-2025 games"):
        assert typed not in js


@needs_node
def test_the_band_sentences_follow_the_files_figures(tmp_path):
    g = _ticket_game("2026_07_LV_KC", tier="SOLID", kickoff="2099-10-25T20:25:00Z")
    tiers = {"SOLID": {"hit_rate": 0.7123, "mean_prob": 0.7345, "picks": 4321},
             "LEAN": {"hit_rate": 0.5555, "mean_prob": 0.5666, "picks": 1234}}
    week = {"season": 2026, "week": 7, "label": "Week 7", "games": [g], "tiers": tiers,
            "caveats": {"tiers": "THE TIERS CAVEAT"}}
    html = _render(tmp_path, week)["week"]
    # The tag's label, the Band row and the Upset watch fold all read the file.
    assert html.count("picks in this band won 71.2% of 4,321 backtest picks") == 2
    assert "SOLID said 73.5%, won 71.2% of 4,321 picks; LEAN said 56.7%, won 55.5% of 1,234 picks." in html
    assert "THE TIERS CAVEAT" in html
    week["tiers"] = {}
    html = _render(tmp_path, week)["week"]
    assert "SOLID: no measured record in this file" in html and "This file carries no band record." in html


@needs_node
def test_the_method_sentence_on_betting_is_the_files_own(tmp_path):
    week = {"season": 2026, "week": 7, "label": "Week 7", "games": [], "caveats": {"value_off": "THE VALUE CAVEAT"}}
    out = _render(tmp_path, week, evaluate="[valueOffSentence(WEEK), valueOffSentence(null)]")["evaled"]
    assert out[0] == "THE VALUE CAVEAT"
    assert "could not be loaded" in out[1] and "%" not in out[1]


@needs_node
def test_finished_games_keep_their_full_card_in_their_day(tmp_path):
    done = _ticket_game("2026_07_LV_KC", kickoff="2020-10-25T17:00:00Z", status="final", score={"home": 27, "away": 20})
    lost = _ticket_game("2026_07_DEN_SF", home="SF", away="DEN", kickoff="2020-10-25T17:00:00Z", status="final",
                        score={"home": 10, "away": 13})
    ahead = _ticket_game("2026_07_NYJ_BUF", home="BUF", away="NYJ", kickoff="2099-10-25T20:25:00Z")
    week = {"season": 2026, "week": 7, "label": "Week 7", "games": [done, lost, ahead]}
    html = _render(tmp_path, week)["week"]
    # The owner wants every game's complete card (this replaces H1-04's
    # "Results so far" fold): finished games stay in their day.
    assert 'id="week-results"' not in html and "Results so far" not in html
    days = html.split('id="week-days"')[1]
    for gid in ("2026_07_NYJ_BUF", "2026_07_LV_KC", "2026_07_DEN_SF"):
        assert f'data-game="{gid}"' in days
    assert 'data-status="final" data-game="2026_07_LV_KC"' in days
    hero = html.split('class="hero"')[1].split("</div>")[0:4]
    assert "1 of 2 picks right so far" in " ".join(hero)
    assert 'data-filter="final"' in html


@needs_node
def test_the_closed_card_shows_the_record_and_last_five_and_the_opened_game_the_table(tmp_path):
    form = {"record": {"wins": 9, "losses": 4, "ties": 0},
            "last5": [{"result": "W", "code": "7", "score": "27-20", "opponent": "DEN", "home": True,
                       "date": "2026-10-18", "season": 2026, "week": 6, "game_type": "REG"}]}
    g = _ticket_game("2026_07_LV_KC", kickoff="2099-10-25T20:25:00Z", home_form=form)
    html = _render(tmp_path, {"season": 2026, "week": 7, "label": "Week 7", "games": [g]})["week"]
    closed, opened = html.split("</summary>", 1)
    # Complete cards: the record and the last-five dots on the closed card.
    assert '<span class="rec num">9-4</span>' in closed and 'class="res w"' in closed
    assert 'class="res w"' in opened and "27-20" in opened


@needs_node
def test_a_games_detail_drawn_on_open_equals_the_eager_one(tmp_path):
    g = _ticket_game("2026_07_LV_KC", kickoff="2099-10-25T20:25:00Z")
    out = _render(tmp_path, {"season": 2026, "week": 7, "label": "Week 7", "games": [g]},
                  evaluate='DETAILS.get("2026_07_LV_KC")()')
    eager = out["week"].split('data-detail>', 1)[1]
    assert out["evaled"].strip() and out["evaled"] in eager


@needs_node
def test_the_countdown_and_the_next_kickoff_follow_the_clock(tmp_path):
    k = "2099-01-01T18:00:00.000Z"
    t = "Date.parse('2099-01-01T18:00:00Z')"
    expr = (f"[countdown('{k}', {t} - 59e3), countdown('{k}', {t} - 60 * 6e4), countdown('{k}', {t} - 85 * 6e4),"
            f" countdown('{k}', {t} - (2 * 1440 + 4 * 60 + 30) * 6e4), countdown('{k}', {t}), countdown('{k}', {t} + 6e4),"
            f" nextKick(WEEK.games, {t} - 85 * 6e4), nextKick(WEEK.games, {t} + 6e4)]")
    g = _ticket_game("2099_01_LV_KC", kickoff="2099-01-01T18:00:00Z")
    out = _render(tmp_path, {"season": 2098, "week": 18, "label": "Week 18", "games": [g]}, evaluate=expr)["evaled"]
    assert out[:6] == ["in under a minute", "in 1h 0m", "in 1h 25m", "in 2d 4h", "past scheduled kickoff",
                       "past scheduled kickoff"]
    assert out[6] == "Next kickoff: <b>LV @ KC</b> in 1h 25m" and out[7] == ""


@needs_node
def test_since_your_last_look_lists_status_first_and_only_for_the_same_week(tmp_path):
    g = _ticket_game("2026_07_LV_KC", kickoff="2099-10-25T20:25:00Z", market_spread=-6.5, market_total=47.5,
                     alerts=[{"team": "KC", "name": "Travis Kelce", "status": "out", "position": "TE"}])
    week = {"season": 2026, "week": 7, "label": "Week 7", "generated": "2026-10-24T12:00:00Z", "games": [g]}
    old = {"season": 2026, "week": 7, "generated": "2026-10-23T12:00:00Z", "at": "2026-10-23T13:00:00Z",
           "games": {"2026_07_LV_KC": {"name": "LV @ KC", "pick": "KC", "qb": ["", ""], "alerts": [],
                                       "spread": -7.0, "total": 47.5}}}
    out = _render(tmp_path, week, store={"yournfl.snap": json.dumps(old)})
    line = out["week"].split('id="since"')[1].split("</div>")[0]
    assert "1 player-status change, 1 line move" in line
    assert line.index("Travis Kelce") < line.index("spread moved -7.0 → -6.5")
    assert "(the market moving)" in line and "total moved" not in line
    # A new week says nothing and keeps the new snapshot; so does a first visit.
    old["week"] = 6
    out = _render(tmp_path, week, store={"yournfl.snap": json.dumps(old)})
    assert 'id="since"' not in out["week"] and json.loads(out["store"]["yournfl.snap"])["week"] == 7
    out = _render(tmp_path, week)
    assert 'id="since"' not in out["week"] and "yournfl.snap" in out["store"]
    # Blocked storage: no line and no error.
    assert 'id="since"' not in _render(tmp_path, week, no_storage=True)["week"]


@needs_node
def test_parlays_shows_both_warnings_first_and_folds_the_history_under_the_tickets(tmp_path):
    week, _ = _sgp_week()
    page = _render(tmp_path, week)["parlays"]
    c = week["sgp"]["caveats"]
    first = page.index('class="card sgpgame"') if 'class="card sgpgame"' in page else page.index("sgpgame")
    for w in (c["edge"], c["bias"]):
        i = page.index(html_escape(w, quote=False))
        assert i < first and "<details" not in page[:i].split("</details>")[-1]
    assert page.index('id="sgp-meters"') > first
    assert '<details class="cardfold"><summary><div class="cf-head"><h2>How each kind has done</h2>' in page


@needs_node
def test_td_search_finds_players_by_name_or_team_from_the_loaded_lists(tmp_path):
    g = _ticket_game("2026_07_LV_KC", kickoff="2099-10-25T20:25:00Z")
    gone = _ticket_game("2026_07_NYJ_BUF", home="BUF", away="NYJ", kickoff="2020-10-25T17:00:00Z", status="final")
    week = {"season": 2026, "week": 7, "label": "Week 7", "games": [g, gone]}
    name = TICKETS_HOME[0][1]
    expr = (f"[tdMatches(WEEK.games, {json.dumps(name[:4])}).map((h) => h.p.name),"
            " tdMatches(WEEK.games, 'kc').length, tdMatches(WEEK.games, 'k'),"
            " tdMatches(WEEK.games, 'buf').every((h) => h.started), tdHitsHtml(tdMatches(WEEK.games, 'buf'))]")
    out = _render(tmp_path, week, evaluate=expr)["evaled"]
    assert name in out[0]
    assert out[1] >= len(TICKETS_HOME) and out[2] is None and out[3] is True
    assert "In games already started · " in out[4]


@needs_node
def test_the_books_fair_price_per_side_and_stakes_check_refuse_what_cannot_be_compared(tmp_path):
    """A1-05 step 1: each side's fair chance is week.json's own (the
    market's moneyline chance; the spread's and total's prices at the line
    with the cut removed); a missing one says why; prices over a day old,
    another line, or a quarterback on the report give no verdict; a gap
    over four points is said as news, not as a percentage; no 'bet' word,
    and the market-is-hard-to-beat line is there."""
    week, _ = _sgp_week()
    now = "2026-10-24T12:00:00Z"
    game = {"game_id": "g", "home": "KC", "away": "LV", "pick": "KC", "status": "upcoming",
            "kickoff": "2026-10-25T20:25:00Z", "market_prob": 0.7,
            "home_qb": {"name": "Pat Thrower"}, "away_qb": {"name": "Gus Arm"},
            "market": {"source": "the-odds-api", "books": 6, "as_of": "2026-10-24T09:00:00Z",
                       "spread": 3.5, "spread_price_home": -110, "spread_price_away": -110, "spread_price_books": 4,
                       "total": 44.5, "total_price_over": None, "total_price_under": None, "total_price_books": 0,
                       "total_price_missing": "no book priced both sides at the line"}}
    stale = dict(game, market=dict(game["market"], as_of="2026-10-23T06:00:00Z"))
    listed = dict(game, home_qb={"name": "Pat Thrower", "injury_status": "Questionable"})
    cases = {
        "home_ml": (game, {"side": "ml-home", "odds": "1.50"}),
        "far": (game, {"side": "ml-home", "odds": "1.30"}),
        "spread": (game, {"side": "sp-away", "line": "3.5", "odds": "-105"}),
        "other_line": (game, {"side": "sp-away", "line": "+4", "odds": "-105"}),
        "no_line": (game, {"side": "sp-home", "odds": "-105"}),
        "total": (game, {"side": "to-over", "line": "44.5", "odds": "-110"}),
        "stale": (stale, {"side": "ml-home", "odds": "1.50"}),
        "qb": (listed, {"side": "ml-home", "odds": "1.50"}),
    }
    t = "new Date('%s').getTime()" % now
    expr = ("({sides: fairSides(%s), panel: fairPanel(%s), checks: Object.fromEntries(Object.entries(%s)"
            ".map(([k, [g, v]]) => [k, fairCheck(g, v, %s)]))})") % (
        json.dumps(game), json.dumps(game), json.dumps(cases), t)
    out = _render(tmp_path, week, evaluate=expr)["evaled"]
    sides = {s["key"]: s for s in out["sides"]}
    assert sides["ml-home"]["chance"] == 0.7 and abs(sides["ml-away"]["chance"] - 0.3) < 1e-12
    assert abs(sides["sp-home"]["chance"] - 0.5) < 1e-12 and sides["sp-home"]["label"] == "KC −3.5"
    assert sides["sp-away"]["label"] == "LV +3.5" and sides["sp-away"]["from"] == "4 books"
    assert sides["to-over"]["chance"] is None and sides["to-over"]["why"] == "no book priced both sides at the line"
    c = out["checks"]
    # 1.50 x 0.70 = 1.05: 5.0% above; Stake's 66.7% is within four points of 70.0%.
    assert "<b class=\"num\">5.0%</b> above the books' fair price" in c["home_ml"] and "est." in c["home_ml"]
    assert "Stake is far from the books (76.9% against 70.0%)" in c["far"] and "%</b> above" not in c["far"]
    assert "below the books' fair price" in c["spread"]           # -105 = 1.952 x 0.5 = 0.976
    assert "A different line is a different price: the books priced LV +3.5. No verdict." in c["other_line"]
    assert "Type Stake's line for KC −3.5." in c["no_line"]
    assert "No fair price for Over 44.5: no book priced both sides at the line." in c["total"]
    assert "over a day old: no verdict" in c["stale"]
    assert "Pat Thrower is listed Questionable" in c["qb"] and "no verdict" in c["qb"]
    panel = out["panel"]
    assert "The market is hard to beat" in panel and "no book priced both sides at the line" in panel
    for text in [panel, *c.values()]:
        assert not re.search(r"\bbets?\b", re.sub(r"<[^>]+>", " ", text), re.I)


@needs_node
def test_a_quote_too_short_for_even_the_bands_most_generous_hit_rate_is_said_and_nothing_else_is(tmp_path):
    """C1-13: the band's hit rate and count are the replay file's; the top of
    its 95% Wilson interval is computed in the page; the line appears only
    when quote x that top < 1; a band under 100 tickets stays silent; and
    there is no other branch - a long price adds nothing."""
    week, _ = _sgp_week()
    kinds = week["sgp"]["history"]["kinds"]
    big = next((k, b) for k in ("small", "medium", "large") for b in kinds[k]["chance_bins"] if b["tickets"] >= 100)
    few = next((k, b) for k in ("rookie", "small", "medium", "large") for b in kinds[k]["chance_bins"] if b["tickets"] < 100)
    kind, b = big
    z, n, p = 1.96, b["tickets"], b["hit_rate"]
    hi = (p + z * z / (2 * n) + z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n)
    mid = (b["lo"] + b["hi"]) / 2
    short, fair = 1 / hi - 0.01, 1 / hi + 0.01           # just under and just over the breakeven that hi gives
    expr = ("(() => { const s = WEEK.sgp; const at = (k, c, d) => stakeResult(String(d), '10', chanceBin(k, c, s));"
            " return {short: at(%r, %r, %r), fair: at(%r, %r, %r), long: at(%r, %r, 50),"
            " few: at(%r, %r, 1.01), bin: chanceBin(%r, %r, s)}; })()") % (
        kind, mid, round(short, 4), kind, mid, round(fair, 4), kind, mid,
        few[0], (few[1]["lo"] + few[1]["hi"]) / 2, kind, mid)
    out = _render(tmp_path, week, evaluate=expr)["evaled"]
    assert out["bin"] == b
    want = (f"Even the replay's most generous reading (up to {_pct(hi)}) is under Stake's breakeven "
            f"{_pct(1 / round(short, 4))}: this slip pays less than its measured hit rate is worth.")
    assert want in out["short"]
    for k in ("fair", "long", "few"):
        assert "most generous" not in out[k] and "Pays" in out[k]
    assert not re.search(r"value|edge|good price", out["long"], re.I)


@needs_node
def test_the_stake_box_fair_odds_use_the_same_game_links_when_their_test_passed(tmp_path):
    """C1-01: with sgp.links shipping, each built ticket's stake box shows the
    linked chance and its fair odds, computed in the page exactly as
    nfl_sgp_links.linked_chance computes it; without it, the product line
    stays and says why."""
    import nfl_sgp_links as links
    week, games = _sgp_week()
    built = [t for t in games["priced"]["tickets"] if t["built"]]
    fake = {"ships": True, "pairs": list(links.PAIRS), "clip": [0.001, 0.999], "words": "WORDS", "reason": None,
            "coefficients": {k: {"a": -0.1, "b": 1.05, "n_over": 0.2, "n_under": -0.15, "n_own": 0.05,
                                 "n_other": -0.3, "n_tdtd": 0.1} for k in ("small", "medium", "large", "rookie")}}
    on = json.loads(json.dumps(week))
    on["sgp"]["links"] = fake
    expr = "WEEK.games.find((g) => g.game_id === '2026_07_LV_KC').tickets.filter((t) => t.built).map((t) => [linkedChance(t, WEEK.sgp), fairLine(t, WEEK.sgp, 1 / t.chance)])"
    got = _render(tmp_path, on, evaluate=expr)["evaled"]
    assert len(got) == len(built) > 0
    for (lc, line), t in zip(got, built):
        assert abs(lc - links.linked_chance(t, fake)) < 1e-12
        assert "Est. chance with same-game links" in line and "WORDS" in line and "product chance" not in line
    off = json.loads(json.dumps(week))
    off["sgp"]["links"] = {"ships": False, "reason": "the same-game links test did not pass"}
    line = _render(tmp_path, off, evaluate="fairLine(WEEK.games.find((g) => g.game_id === '2026_07_LV_KC').tickets.find((t) => t.built), WEEK.sgp, 2.5)")["evaled"]
    assert "Fair odds at the product chance" in line and "did not pass" in line


@needs_node
def test_a_differing_v3_medium_rides_beside_v2s_with_its_own_quote_box(tmp_path):
    """C1-02: v2's MEDIUM carries v3's where it differs (priced, its shape,
    flagged shadow); the stake box shows its slip and a second odds box
    whose journal entry names v2's box as its pair - and nothing once the
    payload says the test has decided."""
    import nfl_sgp3 as sgp3
    week, games = _sgp_week()
    m = next(t for t in games["priced"]["tickets"] if t["kind"] == "medium")
    v = m["shadow_v3"]
    assert v["shadow"] and v["version"] == sgp3.VERSION and v["shape"] == sgp3.shape(v) and v["built"]
    assert all("american" in leg for leg in v["legs"]) and sgp3.keys(v) != sgp3.keys(m)
    assert not any(t.get("shadow_v3") for t in games["priced"]["tickets"] if t["kind"] != "medium")
    v2id = "|".join(["2026_07_LV_KC", "medium", m["version"], "+".join(leg["key"] for leg in m["legs"])])
    v3id = "|".join(["2026_07_LV_KC", "medium", v["version"], "+".join(leg["key"] for leg in v["legs"])])
    page = _render(tmp_path, week)["parlays"]
    card = _ticket_html(page, "2026_07_LV_KC", "medium")
    assert f'data-sgp-id="{v3id}"' in card and f'data-pair="{v2id}"' in card and "Odds on Stake (v3 slip)" in card
    assert week["sgp"]["v3"]["text"] in card.replace("&#39;", "'")
    off = json.loads(json.dumps(week))
    off["sgp"]["v3"]["show"] = False
    assert "v3 slip" not in _ticket_html(_render(tmp_path, off)["parlays"], "2026_07_LV_KC", "medium")


@needs_node
def test_the_quote_journal_keeps_what_each_quote_was_for_and_my_quotes_reads_only_it(tmp_path):
    """C1-14: an entry keeps the kind, est. payout, shape, game, kickoff and
    when the odds were typed; My quotes says "No quotes yet" when empty, and
    every figure is from the stored entries: per kind and shape the count,
    and the median of quote / est. payout only from QUOTE_MIN entries with an
    est. payout. Nothing in the journal's code reaches the network."""
    import statistics
    import nfl_sgp3 as sgp3
    week, games = _sgp_week()
    empty = _render(tmp_path, week)["parlays"]
    assert "My quotes" in empty and "No quotes yet" in empty
    # The shape the page saves is nfl_sgp3's.
    tickets = [t for g in games.values() for t in g.get("tickets") or [] if t["built"]]
    got = _render(tmp_path, week, evaluate="WEEK.games.flatMap((g) => (g.tickets || []).filter((t) => t.built).map(quoteShape))")["evaled"]
    assert got == [sgp3.shape(t) for g in week["games"] for t in g.get("tickets") or [] if t["built"]] and tickets
    small = [("+450", 5.0), ("+400", 5.2), ("4.2", 5.0), ("+300", 4.4), ("+500", 6.1), ("+380", 5.0)]
    store = {f"yournfl.sgp.g{i}|small|sgp-v2|TD:a+WIN:KC": json.dumps(
        {"odds": o, "stake": "10", "kind": "small", "est_payout": e, "shape": "TD(own)+WIN", "game_id": f"g{i}",
         "version": "sgp-v2", "kickoff": "2026-10-25T20:25:00Z", "typed": f"2026-10-24T10:0{i}:00Z"})
        for i, (o, e) in enumerate(small)}
    store.update({f"yournfl.sgp.h{i}|medium|sgp-v2|TD:a+WIN:KC+TOTAL:OVER": json.dumps(
        {"odds": "+900", "kind": "medium", "est_payout": 11.0, "shape": "TD(own)+WIN+OVER", "game_id": f"h{i}"})
        for i in range(4)})
    store["yournfl.sgp.x|large|sgp-v2|k"] = json.dumps({"odds": "abc", "kind": "large"})       # no price: not a quote
    out = _render(tmp_path, week, store=store, evaluate="({s: quoteSummary(quoteEntries()), body: quotesBody(WEEK.sgp)})")
    s, body = out["evaled"]["s"], out["evaled"]["body"]
    import nfl_sgp as sgp
    dec = lambda o: sgp.decimal_from_american(float(o)) if o[0] in "+-" else float(o)  # noqa: E731
    want = statistics.median(dec(o) / e for o, e in small)
    kinds = {g["key"]: g for g in s["kinds"]}
    assert s["quotes"] == 10 and kinds["small"]["quotes"] == 6 and abs(kinds["small"]["median"] - want) < 1e-12
    assert kinds["medium"]["quotes"] == 4 and kinds["medium"]["median"] is None
    shapes = {g["key"]: g for g in s["shapes"]}
    assert shapes["TD(own)+WIN+OVER"]["median"] is None and shapes["TD(own)+WIN+OVER"]["quotes"] == 4
    assert f"{want:.2f}" in body and "No quotes yet" not in body and "Copy all 10 quotes" in body
    # typed is when the odds changed, not the amount.
    rec = ("(() => { const box = {getAttribute: (k) => ({'data-kind': 'small', 'data-est': '5', 'data-shape': 'TD(own)+WIN',"
           " 'data-game': 'g', 'data-version': 'sgp-v2', 'data-kickoff': 'K'})[k] ?? null};"
           " return [quoteRecord(box, '+450', '20', {odds: '+450', typed: 'T0'}, 'T1'),"
           " quoteRecord(box, '+500', '20', {odds: '+450', typed: 'T0'}, 'T1')]; })()")
    same, moved = _render(tmp_path, week, evaluate=rec)["evaled"]
    assert same["typed"] == "T0" and moved["typed"] == "T1" and same["est_payout"] == 5 and same["pair"] is None
    src = (APP / "app.js").read_text()
    journal = src[src.index("// C1-14: the quote journal"):src.index("// C1-13: the replay's chance band")]
    assert not re.search(r"fetch\(|XMLHttpRequest|sendBeacon|WebSocket|navigator\.share", journal)


@needs_node
def test_the_pages_pair_count_is_the_tests(tmp_path):
    """C1-02's pairs on the phone are sgp3_medium_test.pairs' games."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
    import sgp3_medium_test as smt
    week, _ = _sgp_week()
    k = "2026-10-25T20:25:00Z"
    rows = [("a2", "g1", "sgp-v2", "+500", "2026-10-24T10:00:00Z", None), ("a3", "g1", "sgp-v3", "+400", "2026-10-24T10:01:00Z", "a2"),
            ("b2", "g2", "sgp-v2", "+500", "2026-10-24T10:00:00Z", None), ("b3", "g2", "sgp-v3", "+400", "2026-10-25T21:00:00Z", "b2"),
            ("c3", "g3", "sgp-v3", "+400", "2026-10-24T10:00:00Z", "zz")]
    store = {f"yournfl.sgp.{i}": json.dumps({"odds": o, "kind": "medium", "version": v, "game_id": g, "typed": ty,
                                             "kickoff": k, "pair": pr}) for i, g, v, o, ty, pr in rows}
    got = _render(tmp_path, week, store=store, evaluate="[quotePairs(quoteEntries(), 'sgp-v3'), quoteEntries()]")["evaled"]
    assert got[0] == len(smt.pairs(got[1])) == 1


@needs_node
def test_before_staking_says_no_edge_the_shared_legs_and_losing_runs_from_the_file(tmp_path):
    """C1-20: the Kelly line carries the payload's no-edge words; the
    overlap is the replay block's (or says why it is missing); each kind's
    losing-run chance is computed exactly in the page and matches a
    simulation at that hit rate within half a point."""
    import numpy as np
    week, _ = _sgp_week()
    with_block = json.loads(json.dumps(week))
    with_block["sgp"]["history"]["overlap"] = {
        "report_only": True, "medium_when_small_lost": {"both_graded": 1016, "small_lost": 548, "medium_won": 2},
        "any_won": {"games": 1016, "won": 513, "independent": 0.61558}, "rates": {}}
    expr = ("({panel: stakingPanel(WEEK.sgp), runs: [0.46063, 0.21063, 0.037445].map((p) => [runChance(p, 20, 5),"
            " runChance(p, 20, 10)])})")
    out = _render(tmp_path, with_block, evaluate=expr)
    panel, runs = out["evaled"]["panel"], out["evaled"]["runs"]
    text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", panel))
    assert "the Kelly stake" in text and "is zero: any stake is entertainment" in text
    assert week["sgp"]["caveats"]["edge_v2"] in text
    assert "MEDIUM won 2 of the 548 games where SMALL lost (0.36%)" in text
    assert "won in 50.5% of 1,016 games" in text and "would give 61.6%" in text
    rng = np.random.default_rng(7)
    for p, (five, ten) in zip([0.46063, 0.21063, 0.037445], runs):
        lost = rng.random((200_000, 20)) >= p
        longest = np.zeros(len(lost), dtype=int)
        cur = np.zeros(len(lost), dtype=int)
        for i in range(20):
            cur = np.where(lost[:, i], cur + 1, 0)
            longest = np.maximum(longest, cur)
        assert abs(five - (longest >= 5).mean()) < 0.005 and abs(ten - (longest >= 10).mean()) < 0.005
    # Before the replay keeps the block: the reason, never a number. The
    # live file may hold the block by now, so the test takes it out itself.
    without = json.loads(json.dumps(week))
    without["sgp"]["history"].pop("overlap", None)
    plain = _render(tmp_path, without, evaluate="stakingPanel(WEEK.sgp)")["evaled"]
    assert "not on file yet" in plain and "MEDIUM won" not in plain


def test_every_price_shown_has_its_age_or_why_not(tmp_path):
    """F1-20: the books' price shows when it was fetched; the schedule's
    posted line, which keeps no time, shows when we first saw it as it is
    (at least that old) - or why there is no time."""
    week, _ = _sgp_week()
    base = {"game_id": "g", "home": "KC", "away": "LV", "status": "upcoming", "kickoff": "2026-10-25T20:25:00Z"}
    games = {
        "paid": dict(base, market={"source": "the-odds-api", "as_of": "2026-10-24T09:00:00Z", "books": 6}),
        "free": dict(base, market={"source": "nflverse", "as_of": None, "seen_since": "2026-10-23T15:00:00Z",
                                   "age_reason": None}),
        "unnoted": dict(base, market={"source": "nflverse", "as_of": None, "seen_since": None,
                                      "age_reason": "the schedule's posted line keeps no time, and this run has not noted it yet"}),
    }
    expr = "Object.fromEntries(Object.entries(%s).map(([k, g]) => [k, gameRow(g, WEEK)]))" % json.dumps(games)
    out = _render(tmp_path, week, evaluate=expr)["evaled"]
    assert "Prices" in out["paid"]
    assert _esc(_local_stamp("2026-10-24T09:00:00Z")) in out["paid"]
    assert ("unchanged since we first saw it " + _esc(_local_stamp("2026-10-23T15:00:00Z"))) in out["free"]
    assert "at least that old" in out["free"]
    assert "has not noted it yet" in out["unnoted"]


@needs_node
def test_past_cards_leave_out_todays_team_records_and_every_card_can_open_all(tmp_path):
    g = _ticket_game("2026_07_LV_KC", kickoff="2020-10-25T17:00:00Z", status="final", score={"home": 27, "away": 20})
    week = {"season": 2026, "week": 7, "label": "Week 7", "games": [g]}
    expr = ("(() => { HISTORY = {teams: {KC: {live: {winner: [1, 2], total: [1, 2]}}, LV: {live: {winner: [2, 2], total: [0, 2]}}}};"
            " const past = Object.assign({}, WEEK, {__past: true});"
            " return {past: gameRow(WEEK.games[0], past), live: gameRow(WEEK.games[0], WEEK),"
            " detail: DETAILS.get(WEEK.games[0].game_id)()}; })()")
    out = _render(tmp_path, week, evaluate=expr)["evaled"]
    # A past week's card: no records that run to today, no team-history sheet.
    assert 'class="tmini"' in out["live"] and 'data-sheet="hist"' in out["live"]
    assert 'class="tmini"' not in out["past"] and 'data-sheet="hist"' not in out["past"]
    # The opened card has the one switch for every section.
    assert "data-openall" in out["detail"]


@needs_node
def test_the_shortlist_says_a_starred_ticket_was_rebuilt(tmp_path):
    # H1-01: a ticket starred before a later run rebuilt it shows the new legs.
    week, _ = _sgp_week()
    g = next(x for x in week["games"] if any(t.get("built") for t in x.get("tickets") or []))
    t = next(t for t in g["tickets"] if t.get("built"))
    key = f"{week['season']}-{week.get('game_type', 'REG')}-{int(week['week']):02d}"
    item = {"id": f"tkt:{g['game_id']}:{t['kind']}", "at": 0.5, "sig": "an older build"}
    store = {"yournfl.stars": json.dumps({"week": key, "label": week.get("label"), "items": [item]})}
    out = _render(tmp_path, week, store=store, evaluate=f"starRow(stars().items[0])")["evaled"]
    assert "Rebuilt since you starred it" in out and 'class="tkt"' in out and "when starred" in out
    # The same build says nothing.
    same = _render(tmp_path, week, store=store,
                   evaluate=f"(() => {{ const it = stars().items[0]; it.sig = starTarget(it.id).sig; return starRow(it); }})()")["evaled"]
    assert "Rebuilt" not in same and 'class="tkt"' in same


@needs_node
def test_last_weeks_stars_are_cleared_with_a_notice(tmp_path):
    g = _ticket_game("2026_07_LV_KC", kickoff="2099-10-25T20:25:00Z")
    week = {"season": 2026, "week": 7, "game_type": "REG", "label": "Week 7", "games": [g]}
    old = {"week": "2026-REG-06", "label": "Week 6", "items": [{"id": "pick:2026_06_LV_KC", "at": 0.7, "sig": None}]}
    out = _render(tmp_path, week, store={"yournfl.stars": json.dumps(old)}, evaluate="stars()")["evaled"]
    assert out["week"] == "2026-REG-07" and out["items"] == [] and out["cleared"] == "Week 6"


@needs_node
def test_stars_work_with_phone_storage_blocked(tmp_path):
    g = _ticket_game("2026_07_LV_KC", kickoff="2099-10-25T20:25:00Z")
    week = {"season": 2026, "week": 7, "game_type": "REG", "label": "Week 7", "games": [g]}
    expr = ("(() => { toggleStar('pick:2026_07_LV_KC'); const one = stars().items.length;"
            " const row = starRow(stars().items[0]); toggleStar('pick:2026_07_LV_KC');"
            " return {one, row, none: stars().items.length, btn: pickStar(WEEK.games[0])}; })()")
    out = _render(tmp_path, week, no_storage=True, evaluate=expr)["evaled"]
    assert out["one"] == 1 and out["none"] == 0
    assert "to win" in out["row"] and "80.0%" in out["row"]
    assert 'data-star="pick:2026_07_LV_KC"' in out["btn"]
    # Only a pick, a scorer and a ticket can be starred: no spread or total star.
    js = (APP / "app.js").read_text()
    assert set(re.findall(r"starBtn\(`(\w+):", js)) == {"pick", "td", "tkt"}


@needs_node
def test_a_final_card_grades_ours_the_market_and_the_model_and_shows_our_score_beside_the_final(tmp_path):
    g = _ticket_game("2026_07_LV_KC", kickoff="2020-10-25T17:00:00Z", status="final", score={"home": 17, "away": 24},
                     model_prob=0.45, market_prob=0.78, model_spread=7.0, model_total=45.0)
    html = _render(tmp_path, {"season": 2026, "week": 7, "label": "Week 7", "games": [g]})["week"]
    closed = html.split("</summary>", 1)[0]
    assert '<span class="k">Picks</span>' in closed and "ours <b>KC</b>" in closed and "market <b>KC</b>" in closed
    assert "model alone <b>LV</b>" in closed
    assert '<span class="k">Score</span>' in closed and "final 24–17" in closed and "ours LV 19–26 KC" in closed
    assert "off by 4.0 on the total, 14.0 on the margin" in closed
    # A game still to play has neither row.
    up = _ticket_game("2026_07_NYJ_BUF", home="BUF", away="NYJ", kickoff="2099-10-25T20:25:00Z")
    html2 = _render(tmp_path, {"season": 2026, "week": 7, "label": "Week 7", "games": [up]})["week"]
    assert '<span class="k">Picks</span>' not in html2 and '<span class="k">Score</span>' not in html2


@needs_node
def test_a_ticket_td_leg_shows_the_players_injury_status_exactly_when_he_is_listed(tmp_path):
    """C1-08: the badge is the game's injury report, by gsis id: on every TD
    leg of a listed player, on no other leg."""
    week, games = _sgp_week()
    game = next(g for g in week["games"] if g["game_id"] == "2026_07_LV_KC")
    tds = [leg for t in game["tickets"] for leg in t["legs"] if leg["kind"] == "TD" and leg.get("gsis_id")]
    assert len({leg["gsis_id"] for leg in tds}) >= 2
    listed = tds[0]["gsis_id"]
    game["injury_status"] = {listed: "Questionable", "00-NOT-ON-A-LEG": "Out"}
    page = _render(tmp_path, week)["parlays"]
    for t in game["tickets"]:
        card = _ticket_html(page, "2026_07_LV_KC", t["kind"])
        for leg in t["legs"]:
            item = card.split(f"<b>{leg.get('name') or leg.get('label')}</b>", 1)[1].split("</li>", 1)[0] \
                if leg["kind"] == "TD" else ""
            if leg["kind"] == "TD" and leg.get("gsis_id") == listed:
                assert '<span class="st questionable" data-leg-status>Questionable</span>' in item
            elif leg["kind"] == "TD":
                assert "data-leg-status" not in item
    assert page.count("data-leg-status") == sum(
        1 for t in game["tickets"] for leg in t["legs"] if leg["kind"] == "TD" and leg.get("gsis_id") == listed)
    # A game without the field (an older week.json) shows no badge.
    del game["injury_status"]
    assert "data-leg-status" not in _render(tmp_path, week)["parlays"]


@needs_node
def test_the_quick_view_lists_strong_and_solid_picks_biggest_payout_first(tmp_path):
    # The owner: high-confidence picks, the best payouts on top.
    m = lambda home_ml, away_ml, **kw: dict(TICKETS_MARKET, home_ml=home_ml, away_ml=away_ml, **kw)
    games = [
        _ticket_game("2099_01_LV_KC", kickoff="2099-01-05T18:00:00Z", tier="STRONG", pick_prob=0.8,
                     market=m(-300.0, 250.0, best_home_ml=-280.0, best_home_book="BookA")),
        _ticket_game("2099_01_NYJ_BUF", home="BUF", away="NYJ", kickoff="2099-01-05T21:00:00Z", tier="SOLID",
                     pick="BUF", pick_prob=0.68, market=m(-180.0, 150.0)),
        _ticket_game("2099_01_DAL_PHI", home="PHI", away="DAL", kickoff="2099-01-06T01:00:00Z", tier="LEAN",
                     pick="PHI", pick_prob=0.58, market=m(-130.0, 110.0)),
        _ticket_game("2099_01_CHI_GB", home="GB", away="CHI", kickoff="2099-01-06T18:00:00Z", tier="SOLID",
                     pick="GB", pick_prob=0.7, market={}),
    ]
    week = {"season": 2098, "week": 18, "label": "Week 18", "games": games,
            "tiers": {"STRONG": {"hit_rate": 0.82, "picks": 573}, "SOLID": {"hit_rate": 0.73, "picks": 770}}}
    out = _render(tmp_path, week, evaluate='quickWeek(WEEK.games, WEEK, {day: "all", high: true})')["evaled"]
    html = out["html"]
    order = [html.index(f'data-game="{g}"') for g in ("2099_01_NYJ_BUF", "2099_01_LV_KC", "2099_01_CHI_GB")]
    assert order == sorted(order)                       # -180 pays more than -280; no price last
    assert 'data-game="2099_01_DAL_PHI"' not in html    # a LEAN pick is not high confidence
    assert "pays <b>−280</b>" in html and "best: BookA" in html and "no price on file" in html
    assert "the tier was right 82% of 573 past picks" in html
    assert 'data-qhigh aria-pressed="true">High confidence <span class="num">3</span>' in out["bar"]
    # Off, the week is drawn as before.
    assert _render(tmp_path, week, evaluate='quickWeek(WEEK.games, WEEK, {day: "all", high: false}).html')["evaled"] is None


# ---------------------------------------------------------------- the first touchdown

FIRST_TD_RECORD = {"shipped": "M", "basis": "the market's spread and total", "judged": [2006, 2025],
                   "likelier": {"games": 900, "mean_chance": 0.6038, "observed": 0.5947},
                   "likelier_bins": [{"from": 0.0, "to": 0.55, "games": 400, "mean_chance": 0.525, "observed": 0.5503},
                                     {"from": 0.55, "to": 0.6, "games": 300, "mean_chance": 0.578, "observed": 0.5764},
                                     {"from": 0.6, "to": 0.65, "games": 120, "mean_chance": 0.625, "observed": 0.5867},
                                     {"from": 0.65, "to": 1.0, "games": 80, "mean_chance": 0.708, "observed": 0.675}]}


def _first_td(**kw):
    f = {"arm": "M", "basis": "the market's spread and total", "home": 0.62, "away": 0.37, "none": 0.01,
         "likelier": "KC", "total": 47.5, "spread": 6.5, "fitted_on": "2003-2025"}
    f.update(kw)
    return f


@needs_node
def test_the_first_td_row_shows_each_sides_chance_and_the_bins_record_from_the_file(tmp_path):
    week = {"season": 2026, "week": 7, "label": "Week 7", "first_td": FIRST_TD_RECORD,
            "games": [_lines_game(first_td=_first_td())]}
    closed = _render(tmp_path, week)["week"].split("</summary>", 1)[0]
    assert closed.count('<span class="k">First TD</span>') == 1
    assert '<b class="nowrap">KC 62%</b> · <span class="nowrap">LV 37%</span> · <span class="nowrap">no TD 1.0%</span>' in closed
    assert ("from the market&#39;s spread and total · given 60%–65%, the likelier side scored first in 58.7% "
            "of 120 games (2006–2025)") in closed
    # The open-ended bins read as words, from the bins' own edges.
    week["games"] = [_lines_game(first_td=_first_td(home=0.3, away=0.69, likelier="LV"))]
    closed = _render(tmp_path, week)["week"].split("</summary>", 1)[0]
    assert '<b class="nowrap">LV 69%</b> · <span class="nowrap">KC 30%</span>' in closed and "given 65% or more, the likelier side scored first in 67.5% of 80" in closed


@needs_node
def test_the_first_td_row_says_why_when_there_is_no_chance_and_grades_a_final(tmp_path):
    week = {"season": 2026, "week": 7, "label": "Week 7", "first_td": FIRST_TD_RECORD,
            "games": [_lines_game(first_td=_first_td(home=None, away=None, none=None, likelier=None,
                                                     reason="no market spread and total on file for this game"))]}
    closed = _render(tmp_path, week)["week"].split("</summary>", 1)[0]
    assert "no market spread and total on file for this game" in closed
    final = _lines_game(status="final", kickoff="2020-10-25T20:25:00Z", score={"home": 24, "away": 17},
                        first_td=_first_td(scored_first="LV", likelier_scored=False))
    week["games"] = [final]
    closed = _render(tmp_path, week)["week"].split("</summary>", 1)[0]
    assert '· first: LV <span class="tag bad">✗</span>' in closed
    # A test that shipped nothing, or a week written before it: no row at all.
    for rec in ({"shipped": None, "reason": "the pre-registered test failed, so no chance is shown"}, None):
        week = {"season": 2026, "week": 7, "label": "Week 7", "games": [_lines_game(first_td=_first_td())]}
        if rec:
            week["first_td"] = rec
        assert "First TD" not in _render(tmp_path, week)["week"]


@needs_node
def test_the_upsets_filter_lists_underdogs_paying_well_with_a_decent_chance_biggest_payout_first(tmp_path):
    m = lambda home_ml, away_ml, **kw: dict(TICKETS_MARKET, home_ml=home_ml, away_ml=away_ml, **kw)
    games = [
        # LV +205 at 30% clears the bar; +240 below it on chance does not.
        _ticket_game("2099_01_LV_KC", kickoff="2099-01-05T18:00:00Z", home_prob=0.7, market_prob=0.68, model_prob=0.66,
                     market=m(-250.0, 205.0)),
        _ticket_game("2099_01_NYJ_BUF", home="BUF", away="NYJ", kickoff="2099-01-05T21:00:00Z", home_prob=0.75,
                     market=m(-300.0, 240.0)),
        # The home side as the underdog, at its best price and book.
        _ticket_game("2099_01_DAL_PHI", home="PHI", away="DAL", kickoff="2099-01-06T01:00:00Z", pick="DAL",
                     home_prob=0.36, market_prob=0.37, market=m(160.0, -190.0, best_home_ml=175.0, best_home_book="BookB")),
        _ticket_game("2099_01_CHI_GB", home="GB", away="CHI", kickoff="2099-01-06T18:00:00Z", home_prob=0.55,
                     market=m(-130.0, 110.0)),
    ]
    week = {"season": 2098, "week": 18, "label": "Week 18", "games": games}
    out = _render(tmp_path, week, evaluate='quickWeek(WEEK.games, WEEK, {day: "all", high: false, dog: true})')["evaled"]
    html = out["html"]
    assert html.index('data-game="2099_01_LV_KC"') < html.index('data-game="2099_01_DAL_PHI"')   # +205 before +175
    assert 'data-game="2099_01_NYJ_BUF"' not in html and 'data-game="2099_01_CHI_GB"' not in html
    assert "LV · ours 30% · market 32% · model alone 34%" in html and "pays <b>+205</b>" in html
    assert "PHI · ours 36%" in html and "pays <b>+175</b>" in html and "best: BookB" in html
    assert "not measured yet" in html
    assert 'data-qdog aria-pressed="true">Upsets <span class="num">2</span>' in out["bar"]
    # With the record on file, its sentence replaces the missing-number reason.
    week["upset_record"] = {"min_decimal": 2.5, "min_chance": 0.3, "sentence": "Such underdogs won 1 of 3."}
    html2 = _render(tmp_path, week, evaluate='quickWeek(WEEK.games, WEEK, {day: "all", high: false, dog: true}).html')["evaled"]
    assert "Such underdogs won 1 of 3." in html2 and "not measured yet" not in html2


# ---------------------------------------------------------------- betting history

def _trend(games, ats, ou, ftd, log):
    return {"games": games,
            "ats": {"record": ats, "home": [1, 0, 0], "away": [0, 1, 1], "fav": [1, 0, 0], "dog": [0, 1, 1],
                    "avg_by": 1.25, "no_line": 0, "recent": ["P", "L", "W"]},
            "ou": {"record": ou, "home": [1, 0, 0], "away": [0, 2, 0], "avg_total": 44.5, "avg_line": 42.75,
                   "no_line": 0, "recent": ["U", "U", "O"]},
            "first_td": dict(ftd, recent=["them", None, "us"]), "log": log}


@needs_node
def test_the_betting_history_shows_each_teams_spread_total_and_first_td_record_and_says_it_is_priced_in(tmp_path):
    log = [{"week": 2, "game_type": "REG", "opp": "DEN", "home": False, "score": [24, 27], "line": -3.0, "cover": "P",
            "total_line": 43.0, "total": 51, "ou": "O", "first_td": "them"}]
    trends = {"season": 2026, "note": "History, not a forecast: priced in.",
              "teams": {"KC": _trend(3, [1, 1, 1], [1, 2, 0], {"us": 1, "them": 1, "none": 0, "not_on_file": 1}, log)},
              "league": {"games": 40, "home_ats": [18, 20, 2], "fav_ats": [21, 17, 2], "ou": [22, 18, 0],
                         "home_first_td": [24, 16, 0]}}
    week = {"season": 2026, "week": 7, "label": "Week 7", "trends": trends, "games": [_lines_game()]}
    html = _render(tmp_path, week, evaluate="trendsSection(WEEK.games[0], WEEK)")["evaled"]
    assert "<b>1–1–1</b> <span class=\"mini\">50%</span> covered · beat the line by +1.3 a game on average" in html
    assert "<b>over 1–2</b> <span class=\"mini\">33%</span> · scored 44.5 a game together against a line of 42.8" in html
    assert "<b>scored first 1 of 2</b> <span class=\"mini\">50%</span> · gave it up 1" in html
    assert "1 without the play-by-play" in html
    assert "Wk 2 @ DEN 24–27" in html and "+3.0 <span class=\"tag flat\">P</span>" in html
    assert "51 vs 43 <span class=\"tag flat\">O</span>" in html and "first TD <span class=\"tag bad\">2nd</span>" in html
    # A team with no games on file says so; the league line and the caveat show.
    assert "No games played this season on file." in html                       # LV
    assert "home sides covered 18–20–2 <span class=\"mini\">47%</span>" in html
    assert "the home side scored the first touchdown in 60%" in html
    assert "History, not a forecast: priced in." in html
    # A week written before the history: nothing at all.
    del week["trends"]
    assert _render(tmp_path, week, evaluate="trendsSection(WEEK.games[0], WEEK)")["evaled"] == ""


@needs_node
def test_the_teams_boards_rank_every_team_by_its_rate_with_the_league_average_between(tmp_path):
    def team(ats, ou, us, them):
        return {"games": sum(ats), "ats": {"record": ats, "home": [0, 0, 0], "away": [0, 0, 0], "fav": [0, 0, 0],
                                           "dog": [0, 0, 0], "avg_by": 0.5, "no_line": 0, "recent": ["W"]},
                "ou": {"record": ou, "home": [0, 0, 0], "away": [0, 0, 0], "avg_total": 40.0, "avg_line": 41.0,
                       "no_line": 0, "recent": ["U"]},
                "first_td": {"us": us, "them": them, "none": 0, "not_on_file": 0, "recent": ["us"]}, "log": []}
    trends = {"season": 2026, "note": "History, not a forecast.",
              "teams": {"KC": team([3, 1, 0], [1, 3, 0], 1, 3), "LV": team([1, 3, 0], [3, 1, 0], 3, 1),
                        "DEN": team([2, 2, 0], [2, 2, 0], 2, 2)},
              "league": {"games": 6, "home_ats": [3, 3, 0], "fav_ats": [4, 2, 0], "ou": [3, 3, 0], "home_first_td": [3, 3, 0]}}
    week = {"season": 2026, "week": 7, "label": "Week 7", "trends": trends,
            "games": [_lines_game()]}          # market_spread -6.5 (the home side's margin), total 47.5
    out = _render(tmp_path, week, evaluate='[trendsBoard(WEEK, "spread"), trendsBoard(WEEK, "ou"), trendsBoard(WEEK, "ftd")]')["evaled"]
    spread, ou, ftd = out
    order = lambda html: [html.index(f'data-team="{t}"') if f'data-team="{t}"' in html else html.index(f">{t}<") for t in ("KC", "DEN", "LV")]
    assert order(spread) == sorted(order(spread))                       # 75%, 50%, 25%
    assert spread.index("League average 50%") > spread.index(">DEN<") or "League average 50%" in spread
    assert "<b>3–1</b><b class=\"tr-rate\">75%</b>" in spread
    assert "how often it covered the spread this season, 6 games" in spread and "favourites 4–2" in spread
    assert "<b>over 3–1</b><b class=\"tr-rate\">75%</b>" in ou and ou.index(">LV<") < ou.index(">KC<")
    assert "<b>3 of 4</b><b class=\"tr-rate\">75%</b>" in ftd and "gave it up 1" in ftd
    # The week's line from each team's own side.
    assert "Week 7: vs LV · +6.5 · total 47.5" in spread and "Week 7: @ KC · −6.5 · total 47.5" in spread
    assert 'data-tmode="ou" aria-pressed="false"' in spread and 'data-tmode="spread" aria-pressed="true"' in spread
    assert "History, not a forecast." in spread
    # No trends in the file: says when they come.
    del week["trends"]
    assert "show after the next weekly run" in _render(tmp_path, week, evaluate='trendsBoard(WEEK, "spread")')["evaled"]


@needs_node
def test_every_game_front_shows_both_teams_season_against_the_line_and_a_way_to_the_boards(tmp_path):
    week = {"season": 2026, "week": 7, "label": "Week 7", "games": [_lines_game()],
            "trends": {"season": 2026, "note": "n", "league": {},
                       "teams": {"KC": _trend(3, [2, 1, 0], [1, 2, 0], {"us": 2, "them": 1, "none": 0, "not_on_file": 0}, []),
                                 "LV": _trend(3, [1, 2, 0], [2, 1, 0], {"us": 0, "them": 3, "none": 0, "not_on_file": 0}, [])}}}
    closed = _render(tmp_path, week)["week"].split("</summary>", 1)[0]
    assert "This season against the line" in closed
    assert '<span class="k">Covered the spread</span><span class="n">1–2 <span class="mini">33%</span></span><span class="n">2–1 <span class="mini">67%</span></span>' in closed
    assert '<span class="k">Scored the first TD</span><span class="n">0/3 <span class="mini">0%</span></span><span class="n">2/3 <span class="mini">67%</span></span>' in closed
    assert 'data-trends-go="spread"' in closed


@needs_node
def test_the_bet_board_shows_each_side_its_price_and_what_a_hundred_wins_with_our_pick_marked(tmp_path):
    market = {"home_ml": -180.0, "away_ml": 150.0, "best_home_ml": -170.0, "best_away_ml": 160.0,
              "best_home_book": "BookA", "best_away_book": "BookB", "books": 8, "as_of": "2026-10-24T14:00:00Z",
              "spread": -6.5, "spread_price_home": -110.0, "spread_price_away": -105.0, "spread_price_books": 7,
              "total": 47.5, "total_price_over": -108.0, "total_price_under": None, "total_price_books": 6}
    g = _lines_game(market=market, pick="KC", home_prob=0.64, market_prob=0.62)
    week = {"season": 2026, "week": 7, "label": "Week 7", "games": [g]}
    closed = _render(tmp_path, week)["week"].split("</summary>", 1)[0]
    board = closed.split('<div class="betboard"', 1)[1]
    # Moneyline at the best price, its book, our chance and the market's; KC our pick.
    assert '<span class="bt-side">KC</span><b class="bt-price">−170</b>' in board and "$100 wins <b>$59</b>" in board
    assert '<span class="bt-side">LV</span><b class="bt-price">+160</b>' in board and "$100 wins <b>$160</b>" in board
    assert "ours 64% · market 62%<br>best: BookA" in board and "ours 36% · market 38%<br>best: BookB" in board
    # Our pick on the spread and the total is the side the model's line agrees with
    # (_lines_game: KC +6.5, the over), marked even before their gates open.
    assert board.count("bt-pick") == 3 and board.count('aria-label="Our pick"') == 3
    # The spread from each side (market spread -6.5 is the home side's margin) and the total.
    assert '<span class="bt-side">LV −6.5</span><b class="bt-price">−105</b>' in board and "$100 wins <b>$95</b>" in board
    assert '<span class="bt-side">KC +6.5</span><b class="bt-price">−110</b>' in board and "$100 wins <b>$91</b>" in board
    assert '<span class="bt-side">Over 47.5</span><b class="bt-price">−108</b>' in board and "$100 wins <b>$93</b>" in board
    assert '<span class="bt-side">Under 47.5</span><b class="bt-price">—</b>' in board and "no price on file" in board
    assert "our pick is the side the model&#39;s own line agrees with" in board or "our pick is the side the model's own line agrees with" in board
    # With the backtest's record on file, each marked side carries its record at
    # the pick's gap (spread edge 2.5 reaches the 1.5 bucket; total edge 3.0 the 3
    # bucket) from the latest period, and the rate its price needs.
    week["line_record"] = {
        "spread": {"2006-2015": {"0": {"bets": 900, "hit_rate": 0.55}},
                   "2016-2025": {"0": {"bets": 2000, "hit_rate": 0.498}, "1.5": {"bets": 1200, "hit_rate": 0.511},
                                 "3": {"bets": 600, "hit_rate": 0.53}}},
        "total": {"2016-2025": {"0": {"bets": 2100, "hit_rate": 0.501}, "3": {"bets": 450, "hit_rate": 0.522}}}}
    board = _render(tmp_path, week)["week"].split("</summary>", 1)[0].split('<div class="betboard"', 1)[1]
    assert "won 51.1% of 1,200 past bets (2016-2025) · this price needs 52.4%" in board        # KC +6.5 at -110
    assert "won 52.2% of 450 past bets (2016-2025) · this price needs 51.9%" in board          # over at -108
    # Gates open: the same sides, without the lean sentence.
    week.update(spread_enabled_at="2026-10-01", total_enabled_at="2026-10-01")
    board = _render(tmp_path, week)["week"].split("</summary>", 1)[0].split('<div class="betboard"', 1)[1]
    assert board.count("bt-pick") == 3 and "own line agrees with" not in board
    # A final keeps its board, graded on the score at the line each tile shows:
    # KC won 24-17 (moneyline KC; KC +6.5 covered; 41 points, so the under).
    week["games"] = [_lines_game(market=market, pick="KC", home_prob=0.64, market_prob=0.62, status="final",
                                 kickoff="2020-10-25T20:25:00Z", score={"home": 24, "away": 17})]
    html = _render(tmp_path, week)["week"]
    board = html.split('<div class="betboard"', 1)[1].split("</details>", 1)[0]
    assert "Bet board · how it paid" in board and "prices before kickoff" in board
    import re
    won = re.findall(r'<div class="bt[^"]*\bbt-won\b[^"]*"[^>]*>\s*<div class="bt-top"><span class="bt-side">([^<]*)<', board)
    assert sorted(won) == ["KC", "KC +6.5", "Under 47.5"]
    assert "$100 won <b>$59</b>" in board and "$100 won <b>$91</b>" in board and board.count("$100 lost") == 3
    assert board.count("our pick ✓ won") == 2 and board.count("our pick ✗ lost") == 1   # KC twice; the over lost
    assert "final: LV 17–24 KC" in board and "final: KC by 7.0" in board and "final: 41" in board
    assert "past bets" not in board                                   # a final shows its result, not the record
    assert "Won: the side that paid on the final score" in board
    # A push: the line lands on the margin - both tiles give the stake back.
    pushed = dict(market, spread=-7.0)
    week["games"] = [_lines_game(market=pushed, status="final", kickoff="2020-10-25T20:25:00Z", score={"home": 17, "away": 24})]
    board = _render(tmp_path, week)["week"].split('<div class="betboard"', 1)[1]
    assert board.count("push: the $100 back") == 2 and board.count(">Push</span>") == 2


@needs_node
def test_each_game_shows_its_weather_what_reads_it_and_the_tests_verdict_from_the_payload(tmp_path):
    wx = {"roofed": False, "source": "Open-Meteo forecast", "wind_mph": 16.4, "precip_mm": 2.3, "temp_f": 35,
          "fetched_at": "2026-10-24T14:00:00Z", "window_hours": 3}
    g = _lines_game(weather=wx, total_weather=True, td_weather=True, model_total_no_weather=53.2)
    week = {"season": 2026, "week": 7, "label": "Week 7", "games": [g],
            "weather_model": {"total": {"verdict": "FAIL"}, "td": {"verdict": "FAIL"}},
            "line_record": {"total": {"2016-2025": {"0": {"bets": 2100, "hit_rate": 0.501}, "3": {"bets": 450, "hit_rate": 0.522}}},
                            "total_weather": {"2024-2026": {"0": {"bets": 700, "hit_rate": 0.511}, "3": {"bets": 180, "hit_rate": 0.533}}}}}
    closed = _render(tmp_path, week)["week"].split("</summary>", 1)[0]
    row = closed.split('<span class="k">Weather</span>', 1)[1].split("</div>", 1)[0]
    assert "Rough weather" in row and "35°F" in row and "wind 16 mph" in row and "rain 2.3 mm" in row
    assert "Open-Meteo forecast for the first 3 hours" in row
    assert "read by the model's total and the touchdown chances (not proven: their tests did not pass)" in html_escape(row, quote=False) \
        or "read by the model&#39;s total and the touchdown chances (not proven: their tests did not pass)" in row
    board = closed.split('<div class="betboard"', 1)[1]
    # The total row: the weather total, the one without beside it, and the weather total's own record.
    assert "model: 50.5 with the weather (53.2 without)" in board
    assert "won 53.3% of 180 past bets (2024-2026)" in board and "2016-2025" not in board
    # The verdicts come from the payload: a pass reads as one, each its own when they differ.
    week["weather_model"] = {"total": {"verdict": "PASS"}, "td": {"verdict": "FAIL"}}
    row = _render(tmp_path, week)["week"].split('<span class="k">Weather</span>', 1)[1].split("</div>", 1)[0]
    assert "(its test passed) and the touchdown chances (not proven: its test did not pass)" in row
    # Under a roof; a total without weather keeps the backtest's record and no "with the weather".
    week["games"] = [_lines_game(weather={"roofed": True, "roof": "dome"}, total_weather=False, td_weather=False)]
    closed = _render(tmp_path, week)["week"].split("</summary>", 1)[0]
    assert "Under a roof" in closed and "a dome: no weather on the field" in closed
    assert "the model does not read it for this game" in closed and "with the weather" not in closed
    assert "(2016-2025)" in closed
    # No forecast yet: says why, never a 0.
    week["games"] = [_lines_game(weather={"roofed": False, "missing": "no forecast on file yet: Open-Meteo forecasts 16 days ahead"})]
    row = _render(tmp_path, week)["week"].split('<span class="k">Weather</span>', 1)[1].split("</div>", 1)[0]
    assert "no forecast on file yet" in row and "0 mph" not in row
