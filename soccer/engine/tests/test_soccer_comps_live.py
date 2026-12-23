"""soccer_comps_live: the European cups and ESPN's other leagues on the app -
on made-up results, folders and files only."""
import json

import pandas as pd

import espn_history as eh
import soccer_comps as sc
import soccer_comps_live as L
import soccer_predict as sp

FAIL = {"pass": False, "why": "the model did not beat both baselines in both periods",
        "dev": {"seasons": [2009, 2016], "matches": 900, "model": 1.01, "base": 1.05, "home": 1.0, "acc_model": 0.5,
                "acc_base": 0.45},
        "confirm": {"seasons": [2017, 2025], "matches": 800, "model": 1.02, "base": 1.06, "home": 1.03,
                    "acc_model": 0.49, "acc_base": 0.44}}
PASS = dict(FAIL, **{"pass": True, "why": None})


def row(eid, kick, hid="1", aid="2", state="pre", hg="", ag="", hg90="", ag90="", comp="UCL", season=2026, odds=None,
        status="STATUS_SCHEDULED"):
    r = {c: "" for c in eh.COLUMNS}
    r.update(event_id=eid, slug=sc.COMPS[comp].slug, season=season, phase="league-phase", kickoff_utc=kick,
             status=status, state=state, completed=str(state == "post"), home_id=hid, home=f"Club {hid}",
             home_abbr=f"C{hid}", away_id=aid, away=f"Club {aid}", away_abbr=f"C{aid}", hg=hg, ag=ag, hg90=hg90,
             ag90=ag90, venue_country="Spain", seen_at="2026-12-01T00:00:00Z")
    if odds:
        r.update(book="Bet 365", odds_h=odds[0], odds_d=odds[1], odds_a=odds[2])
    r["comp"] = comp
    return r


def test_a_competition_with_no_test_result_waits_for_a_price_and_says_why(tmp_path):
    ver, params, measured = L.verdicts(tmp_path / "none.json")
    assert ver["UCL"]["pass"] is None and params == L.DEFAULT_PARAMS and not measured
    e = L.entry(row("9", "2026-12-10T20:00Z"), {"p_h": 0.5, "p_d": 0.3, "p_a": 0.2}, "UCL", ver["UCL"], {})
    assert e["pick"] is None and e["p_h"] is None and e["model"]["p_h"] == 0.5
    assert e["no_pick_reason"].startswith(L.WAITS) and "not been measured" in e["no_pick_reason"]


def test_the_test_decides_the_pick_and_a_book_price_is_the_market_marked_est(tmp_path):
    p = tmp_path / "comps_test.json"
    p.write_text(json.dumps({"chosen": {"k_league": 5, "unknown_l": -200}, "cups": {"UCL": {"verdict": PASS, **PASS},
                                                                                     "UEL": {"verdict": FAIL, **FAIL}}}))
    ver, params, measured = L.verdicts(p)
    assert params == (5.0, -200.0) and measured and ver["UCL"]["pass"] and ver["UEL"]["pass"] is False
    g = {"p_h": 0.2, "p_d": 0.3, "p_a": 0.5}
    e = L.entry(row("1", "2026-12-10T20:00Z"), g, "UCL", ver["UCL"], {})
    assert e["pick"] == "A" and e["basis"] == "model" and e["market"] is None
    e = L.entry(row("2", "2026-12-10T20:00Z", comp="UEL"), g, "UEL", ver["UEL"], {})
    assert e["pick"] is None and "1.0200" in e["no_pick_reason"] and "1.0300" in e["no_pick_reason"]
    e = L.entry(row("3", "2026-12-10T20:00Z", comp="UEL", odds=("1.80", "3.60", "4.50")), g, "UEL", ver["UEL"], {})
    assert e["pick"] == "H" and e["basis"] == "raw" and "est." in e["price_source"] and "est." in e["pick_note"]
    assert abs(sum(e["market"].values()) - 1) < 1e-9


def test_a_logged_match_freezes_at_kickoff_and_is_graded_on_its_90_minutes():
    log = {"picks": {}}
    v = {"pass": True}
    e = L.entry(row("1", "2026-12-10T20:00Z"), {"p_h": 0.6, "p_d": 0.25, "p_a": 0.15}, "UCL", v, {})
    assert L.log_entries(log, [e], pd.Timestamp("2026-12-09")) == 1
    late = dict(e, pick="A")
    assert L.log_entries(log, [late], pd.Timestamp("2026-12-10T21:00")) == 0
    assert log["picks"]["UCL-1"]["pick"] == "H"
    done = [row("1", "2026-12-10T20:00Z", state="post", hg="1", ag="1", hg90="0", ag90="0", status="STATUS_FINAL_AET")]
    assert L.grade(log, done, pd.Timestamp("2026-12-11")) == 1
    p = log["picks"]["UCL-1"]
    assert p["final"]["result"] == "D" and p["correct"] is False
    log2 = {"picks": {"UCL-2": dict(p, match_id="UCL-2", event_id="2", final=None, correct=None)}}
    et = [row("2", "2026-12-10T20:00Z", state="post", hg="2", ag="1", status="STATUS_FINAL_AET")]
    L.grade(log2, et, pd.Timestamp("2026-12-11"))
    assert "extra time" in log2["picks"]["UCL-2"]["void"]
    log3 = {"picks": {"UCL-3": dict(p, match_id="UCL-3", event_id="3", final=None, correct=None)}}
    off = [row("3", "2026-12-10T20:00Z", state="post", status="STATUS_POSTPONED")]
    L.grade(log3, off, pd.Timestamp("2026-12-20"))
    assert "void" not in log3["picks"]["UCL-3"]
    L.grade(log3, off, pd.Timestamp("2027-01-05"))
    assert "21 days" in log3["picks"]["UCL-3"]["void"]


def test_the_competitions_join_the_app_files_beside_the_leagues(tmp_path):
    root = tmp_path / "hist"
    rows = [row(str(i), f"2026-11-{10 + i:02d}T20:00Z", hid=str(i), aid=str(i + 10), state="post", hg="2", ag="0",
                hg90="2", ag90="0", status="STATUS_FULL_TIME") for i in range(1, 6)]
    rows.append(row("50", "2026-12-12T20:00Z", hid="1", aid="2"))
    rows.append(row("60", "2024-05-01T18:00Z", comp="KSA", season=2023, state="post", hg="1", ag="0", hg90="1",
                    ag90="0", status="STATUS_FULL_TIME"))
    for r in rows:
        eh.write_season(eh.read_season(r["slug"], r["season"], root) + [{k: r[k] for k in eh.COLUMNS}], r["slug"],
                        r["season"], root)
    out = tmp_path / "app"
    out.mkdir()
    (out / "matches.json").write_text(json.dumps({"leagues": {"E0": {"name": "Premier League"}}, "league_order": ["E0"],
                                                  "groups": {"top": {"codes": ["E0"]}}, "matches": [{"league": "E0"}],
                                                  "results": [], "not_in_app": {},
                                                  "caveats": {"model": "Every league's pick is its own market's price."}}))
    (out / "performance.json").write_text(json.dumps({"backtest": {"by_league": [{"code": "E0"}]},
                                                      "track_record": {"by_league": {"E0": {"settled": 3}}}}))
    fd = pd.DataFrame({"league": ["E0"], "date": ["2026-11-01"], "home": ["Arsenal"], "away": ["Chelsea"], "hg": [1],
                       "ag": [0], "result": ["H"]})
    got = L.add(out, pd.Timestamp("2026-12-11T12:00"), matches=fd, log_path=tmp_path / "log.json",
                result_path=tmp_path / "none.json", root=root)
    assert got["codes"] == ["UCL"] and got["upcoming"] == 1
    m = json.loads((out / "matches.json").read_text())
    assert m["league_order"] == ["E0", "UCL"] and m["groups"]["cups"]["codes"] == ["UCL"]
    assert m["leagues"]["UCL"]["group"] == "cups" and m["leagues"]["UCL"]["short"] == "UCL"
    assert any(c.startswith(L.WAITS) for c in m["leagues"]["UCL"]["caveats"])
    card = [x for x in m["matches"] if x["league"] == "UCL"][0]
    assert card["pick"] is None and card["home_form"][0]["result"] == "W"
    assert "KSA" in m["not_in_app"] and "UEL" in m["not_in_app"] and m["matches"][0] == {"league": "E0"}
    perf = json.loads((out / "performance.json").read_text())
    assert [r["code"] for r in perf["backtest"]["by_league"]] == ["E0", "UCL"]
    assert "not_measured" in perf["backtest"]["by_league"][1] and perf["track_record"]["by_league"]["E0"]["settled"] == 3
    assert json.loads((tmp_path / "log.json").read_text())["picks"]["UCL-50"]["pick"] is None
    # a second run changes nothing it already added
    L.add(out, pd.Timestamp("2026-12-11T12:00"), matches=fd, log_path=tmp_path / "log.json",
          result_path=tmp_path / "none.json", root=root)
    m2 = json.loads((out / "matches.json").read_text())
    assert m2["league_order"] == m["league_order"] and len(m2["matches"]) == len(m["matches"])
    # the model caveat on top says these are not priced by the market, once
    cav = m2["caveats"]["model"]
    assert cav.startswith("Every league's pick is its own market's price.") and cav.count(L.COMPS_NOTE) == 1
    assert "Champions League has no pick until a price is posted" in cav and cav == m["caveats"]["model"]


def test_a_failure_never_fails_the_predict_run(monkeypatch):
    import soccer_comps_live
    lines = []

    def boom(*a, **k):
        raise RuntimeError("no history")
    monkeypatch.setattr(soccer_comps_live, "add", boom)
    sp.comps(sync=False, out_dir="nowhere", log=lines.append)
    assert "not added" in lines[-1] and "RuntimeError" in lines[-1]


def test_the_refresh_asks_the_days_ahead_and_keeps_the_prices(tmp_path, monkeypatch):
    root = tmp_path / "hist"
    eh.save_index({"uefa.champions": {"2026": {"complete": False, "route": "days"}}}, root / "index.json")
    asked = []
    ev = {"id": "77", "season": {"year": 2026, "slug": "league-phase"}, "date": "2026-12-12T20:00Z",
          "competitions": [{"date": "2026-12-12T20:00Z", "status": {"type": {"name": "STATUS_SCHEDULED", "state": "pre",
                                                                              "completed": False}},
                            "competitors": [{"homeAway": "home", "team": {"id": "1", "displayName": "A"}},
                                            {"homeAway": "away", "team": {"id": "2", "displayName": "B"}}],
                            "odds": [{"provider": {"name": "Bet 365"}, "homeTeamOdds": {"value": 2.0},
                                      "drawOdds": {"value": 3.5}, "awayTeamOdds": {"value": 3.8}}]}]}

    def fetch(url):
        asked.append(url)
        return 200, json.dumps({"events": [ev] if "20261212" in url and "uefa.champions/" in url else []})
    monkeypatch.setattr(eh, "sync", lambda **k: None)
    L.refresh(pd.Timestamp("2026-12-11").date(), log=lambda m: None, fetch=fetch, root=root,
              prices_root=tmp_path / "prices", pause=0)
    assert sum("uefa.champions/" in u for u in asked) == L.AHEAD.days + 1
    assert [r["event_id"] for r in eh.read_season("uefa.champions", 2026, root)] == ["77"]
    assert list((tmp_path / "prices").rglob("*.csv.gz"))


def test_the_paid_prices_match_only_by_kickoff_and_both_names_and_never_log_the_key(tmp_path, monkeypatch):
    root = tmp_path / "hist"
    r = row("5", "2026-12-12T20:00Z", hid="1", aid="2")
    r.update(home="Bayern München", away="Paris Saint-Germain")
    eh.write_season([{k: r[k] for k in eh.COLUMNS}], r["slug"], 2026, root)
    ev = {"id": "x", "commence_time": "2026-12-12T20:00:00Z", "home_team": "Bayern Munchen",
          "away_team": "Paris Saint Germain",
          "bookmakers": [{"title": "A", "markets": [{"key": "h2h", "outcomes": [
              {"name": "Bayern Munchen", "price": 2.0}, {"name": "Draw", "price": 3.6},
              {"name": "Paris Saint Germain", "price": 3.4}]}]},
              {"title": "B", "markets": [{"key": "h2h", "outcomes": [
                  {"name": "Bayern Munchen", "price": 2.2}, {"name": "Draw", "price": 3.4},
                  {"name": "Paris Saint Germain", "price": 3.2}]}]}]}
    other = dict(ev, id="y", home_team="Bayern", away_team="PSG")
    urls, lines = [], []

    def fetch(url):
        urls.append(url)
        return 200, json.dumps([ev, other] if "champs" in url else [])
    n = L.odds_api(pd.Timestamp("2026-12-11").date(), log=lines.append, fetch=fetch, root=root, api_key="SECRET",
                   prices_root=tmp_path / "prices")
    assert n == 1 and len(urls) == 1 and "soccer_uefa_champs_league" in urls[0]
    got = eh.read_season("uefa.champions", 2026, root)[0]
    assert got["book"] == "The Odds API (2 books' average)" and float(got["odds_h"]) == 2.1
    assert "Bayern v PSG" in lines[-1] and not any("SECRET" in x for x in lines)
    assert list((tmp_path / "prices").rglob("*odds-api-comps.csv.gz"))
    monkeypatch.delenv("ODDS_API_KEY", raising=False)
    assert L.odds_api(pd.Timestamp("2026-12-11").date(), log=lines.append, fetch=fetch, root=root,
                      prices_root=tmp_path / "prices") == 0 and len(urls) == 1
