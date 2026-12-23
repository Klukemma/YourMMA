"""Tests for the JSON the phone app reads.

The app cannot check its own inputs, so anything wrong here is wrong on a
phone screen with no way to tell. Most of these are about the difference
between a missing number and a confident zero.
"""

import json
import math
import sys
from pathlib import Path

import pandas as pd
import pytest

ENGINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENGINE))

import app_export as ax


def test_a_missing_number_is_null_and_never_zero():
    """0.0 on a phone reads as "we measured zero". null reads as "we did not
    measure it", which is the fact. This is the same inversion feature_spec
    exists to prevent, one layer further out."""
    assert ax._clean(float("nan")) is None
    assert ax._clean(float("inf")) is None
    assert ax._clean(None) is None
    assert ax._clean(0.0) == 0.0


def test_the_payload_never_contains_nan(tmp_path):
    """json.dumps writes bare NaN by default, which is not valid JSON and
    makes JSON.parse throw in the browser - a blank screen, not an error."""
    payload = ax.card_payload(
        "Card", "2026-01-01",
        [{"number": 1, "red": "A", "blue": "B", "win_prob": float("nan"),
          "confidence": None}])
    written = ax.write_all(tmp_path, {"card": payload})
    text = written[0].read_text()
    assert "NaN" not in text
    reloaded = json.loads(text)
    assert reloaded["fights"][0]["win_prob"] is None


def test_a_refused_fight_keeps_its_reason():
    """"No data" is an answer the app has to be able to show, and the reason
    is what turns it into something the user can fix - usually a misspelling."""
    payload = ax.card_payload(
        "Card", "2026-01-01", [],
        skipped=[{"fight": "A vs B", "reason": "No data for 'A'"}])
    assert payload["skipped"][0]["reason"] == "No data for 'A'"


def test_every_card_carries_the_caveats():
    """A probability shown with no context is how -1.8% gets mistaken for an
    edge. The app renders these; it does not get to omit them."""
    payload = ax.card_payload("Card", "2026-01-01", [])
    for key in ("model", "simulation", "parlay", "parlay_profiles"):
        assert len(payload["caveats"][key]) > 60


def test_the_simulation_reports_which_rates_were_assumed():
    payload = ax.card_payload("Card", "2026-01-01", [{
        "red": "A", "blue": "B",
        "simulation": {"red_win": 0.6, "blue_win": 0.4, "draw": 0.0,
                       "imputed_red": ["td_acc"], "imputed_blue": ["td_acc",
                                                                  "td_def"]},
    }])
    assert payload["fights"][0]["simulation"]["assumed"] == ["td_acc", "td_def"]


def test_a_fight_without_a_simulation_says_so_rather_than_inventing_one():
    payload = ax.card_payload("Card", "2026-01-01",
                              [{"red": "A", "blue": "B", "simulation": None}])
    assert payload["fights"][0]["simulation"] is None


def test_a_parlay_multiplies_its_legs_and_prices_them():
    parlays = ax.parlay_payload([
        {"matchup": "A vs B", "pick": "A", "prob": 0.5, "tier": "LOCK"},
        {"matchup": "C vs D", "pick": "C", "prob": 0.5, "tier": "LOCK"},
    ])
    assert len(parlays) == 1
    assert parlays[0]["combined_prob"] == pytest.approx(0.25)
    # Break-even on a 25% shot is +300.
    assert parlays[0]["fair_odds"] == 300


def test_a_parlay_leg_with_no_probability_gives_no_combined_number():
    """Multiplying through a missing leg would quietly drop it and overstate
    the parlay."""
    parlays = ax.parlay_payload([
        {"matchup": "A vs B", "pick": "A", "prob": 0.5, "tier": "LOCK"},
        {"matchup": "C vs D", "pick": "C", "prob": None, "tier": "LOCK"},
    ])
    assert parlays[0]["combined_prob"] is None
    assert parlays[0]["fair_odds"] is None


def test_too_few_legs_produces_no_parlay_at_all():
    assert ax.parlay_payload([{"matchup": "A vs B", "pick": "A",
                               "prob": 0.7, "tier": "LOCK"}]) == []


def test_fighters_are_keyed_by_id_because_names_collide():
    """Two fighters in this dataset are both called Bruno Silva."""
    frame = pd.DataFrame({"cd_bouts": [3.0, 5.0], "cd_slpm": [4.0, float("nan")]},
                         index=["id-1", "id-2"])
    payload = ax.fighters_payload(frame)
    assert payload["count"] == 2
    assert payload["ids"] == ["id-1", "id-2"]
    bouts = payload["columns"].index("cd_bouts")
    slpm = payload["columns"].index("cd_slpm")
    assert payload["values"][0][bouts] == 3.0
    assert payload["values"][1][slpm] is None


def test_the_columnar_rows_line_up_with_the_columns():
    """A row that does not match the header silently shifts every stat by one,
    which reads as a plausible fighter rather than as an error."""
    frame = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]}, index=["x", "y"])
    payload = ax.fighters_payload(frame)
    assert len(payload["ids"]) == len(payload["values"])
    for row in payload["values"]:
        assert len(row) == len(payload["columns"])


def test_the_performance_payload_says_which_number_counts():
    """The tune-period +6.1% is exactly the figure that would get
    screenshotted, so the payload has to say what it is."""
    payload = ax.performance_payload(
        {"summary": {"total": 300, "graded": 200, "correct": 120,
                     "pending": 100, "accuracy": 0.6}})
    assert payload["track_record"]["accuracy"] == 0.6
    assert "confirm" in payload["notes"]["which_number_counts"].lower()
    assert "fiction" in payload["notes"]["leak"].lower()


def test_writing_twice_with_the_same_data_produces_the_same_bytes(tmp_path):
    """Apart from the timestamp. Unsorted keys would make every daily commit a
    full-file diff and hide the change that mattered."""
    frame = pd.DataFrame({"cd_bouts": [3.0]}, index=["id-1"])
    first = ax.fighters_payload(frame)
    second = ax.fighters_payload(frame)
    first["generated"] = second["generated"] = "fixed"
    a = ax.write_all(tmp_path / "a", {"f": first})[0].read_text()
    b = ax.write_all(tmp_path / "b", {"f": second})[0].read_text()
    assert a == b


def test_the_export_round_trips_through_real_career_stats(tmp_path):
    """The one end-to-end check: real columns, real NaNs, valid JSON out."""
    import career_stats as cs
    csv = ENGINE / "data" / "UFC_with_mmr_rebuilt_dedup.csv"
    if not csv.exists():
        pytest.skip("dataset not present")
    df = pd.read_csv(csv, low_memory=False).sort_values("date")
    final = cs.final_stats(df.reset_index(drop=True)).head(50)
    payload = ax.fighters_payload(final)
    path = ax.write_all(tmp_path, {"fighters": payload})[0]
    reloaded = json.loads(path.read_text())
    assert reloaded["count"] == 50
    for row in reloaded["values"]:
        assert len(row) == len(reloaded["columns"])
        for value in row:
            assert value is None or not math.isnan(value)


def test_a_five_round_fight_is_exported_as_five_rounds():
    """The prediction dict does not carry is_5rnd, so an earlier version read
    every main event as a three-round bout while its own simulation ran five.
    """
    payload = ax.card_payload("Card", "2026-01-01", [{
        "red": "A", "blue": "B", "rounds_scheduled": 5, "title_fight": True,
        "simulation": {"red_win": 0.5, "blue_win": 0.5,
                       "finish_by_round": [0.1, 0.1, 0.1, 0.1, 0.1]},
    }])
    fight = payload["fights"][0]
    assert fight["rounds_scheduled"] == 5
    assert fight["title_fight"] is True
    assert len(fight["simulation"]["finish_by_round"]) == fight["rounds_scheduled"]


def test_the_strategy_table_is_read_from_disk_not_carried_as_constants(tmp_path,
                                                                       monkeypatch):
    """The app used to carry three hand-typed ROI figures. Re-running the
    backtest left the phone showing the old ones with nothing to say so."""
    import build_app_data as bad
    monkeypatch.setattr(bad, "EXPERIMENTS", tmp_path)
    rows, meta = bad.strategies()
    assert rows == [] and meta == {}, "missing file must yield nothing, not defaults"

    (tmp_path / "strategies.json").write_text(json.dumps({
        "confirm_from": 2020, "flag_quality": 0.7, "flagged": 565,
        "generated": "2026-09-19T00:00:00Z",
        "strategies": [{"label": "MODEL", "bets": 10, "hit_rate": 0.6,
                        "roi": -0.02, "roi_low": -0.1, "roi_high": 0.06}],
        "parlays": [],
    }))
    rows, meta = bad.strategies()
    assert rows[0]["name"] == "MODEL"
    assert rows[0]["roi"] == -0.02
    assert rows[0]["description"], "a strategy with no description is unreadable"
    assert meta["flag_quality"] == 0.7


def test_no_roi_figure_is_hardcoded_in_the_builder():
    """A regression guard with teeth: the numbers must come from a file."""
    import re
    source = (ENGINE / "build_app_data.py").read_text()
    # Any float that looks like a ROI or hit rate sitting in a dict literal.
    suspects = re.findall(r'"(?:roi|hit_rate|bets)":\s*[-0-9]', source)
    assert not suspects, f"hand-typed strategy numbers are back: {suspects}"


def test_a_strategy_that_placed_no_bets_serialises_as_null_not_a_crash():
    """summarise() returns NaN for an empty strategy and json.dumps writes a
    bare NaN, which is not valid JSON. It took down the whole backtest run in
    CI after the strategy writer was added."""
    from strategies import summarise
    empty = summarise([], "EMPTY")
    assert empty["roi"] != empty["roi"], "fixture assumes NaN"
    payload = {"strategies": [{k: ax._clean(v) for k, v in empty.items()}]}
    text = json.dumps(payload, allow_nan=False)   # must not raise
    assert json.loads(text)["strategies"][0]["roi"] is None


def test_the_app_shows_the_intel_the_card_carries():
    """The export carried fight-week news for every card and the app never
    read it: the scouting was invisible on the phone."""
    from pathlib import Path
    app = (Path(__file__).resolve().parents[2] / "app" / "app.js").read_text()
    import app_export as ax
    payload = ax.card_payload("E", "2026-01-01",
                              [{"number": 1, "red": "A", "blue": "B", "pick": "A",
                                "intel": []}])
    assert "intel" in payload["fights"][0] and "intel" in payload["caveats"]
    assert "f.intel" in app and "d.caveats.intel" in app
    assert "shown, not applied" in app


def test_the_fight_clock_never_prints_sixty_seconds():
    import re
    from pathlib import Path
    app = (Path(__file__).resolve().parents[2] / "app" / "app.js").read_text()
    body = re.search(r"const clock = \(s\) => \{(.*?)\n\};", app, re.S).group(1)
    assert "Math.round(s)" in body and "t % 60" in body


def test_a_fighters_record_passes_through_and_a_broken_one_is_dropped():
    good = {"record": {"wins": 21, "losses": 8, "draws": 0, "nc": 0},
            "last5": [{"result": "L", "code": "DC", "date": "2026-05-09",
                       "opponent": "Sean Brady", "event": "UFC", "method": "Decision"}],
            "source": "sherdog", "verified": True, "as_of": "2026-10-02"}
    payload = ax.card_payload("E", "2026-10-17",
                              [{"number": 1, "red": "A", "blue": "B", "pick": "A",
                                "red_form": good, "blue_form": None}],
                              skipped=[{"fight": "C vs D", "reason": "no data",
                                        "red": "C", "blue": "D", "red_form": good}])
    fight = payload["fights"][0]
    assert fight["red_form"]["record"]["wins"] == 21
    assert fight["red_form"]["last5"][0]["code"] == "DC"
    assert fight["blue_form"] is None
    assert payload["skipped"][0]["red_form"]["record"]["losses"] == 8
    broken = dict(good, last5=[{"result": "WIN", "code": "K1"}])
    assert ax._form_payload(broken) is None


def test_the_app_draws_the_record_beside_both_names():
    from pathlib import Path
    app = (Path(__file__).resolve().parents[2] / "app" / "app.js").read_text()
    assert "formLine(f.red_form)" in app and "formLine(f.blue_form)" in app
    assert "formLine(s.red_form)" in app


def test_the_cards_on_the_record_add_up_the_way_grading_counts():
    """Recent cards on the Record tab: one pick per bout, the last logged
    before the card; a pick logged after it never counts; the same bout
    logged a day apart across a month end is one bout."""
    def pick(red, blue, date, status, stamp, event="E"):
        return {"red_corner": red, "blue_corner": blue, "event_date": date,
                "event_name": event, "status": status, "timestamp": stamp,
                "predicted_winner": red}
    history = {"predictions": [
        pick("A", "B", "2026-10-17", "incorrect", "2026-10-15T10:00:00"),
        pick("A", "B", "2026-10-17", "correct", "2026-10-17T09:00:00"),     # later, same card: this one
        pick("A", "B", "2026-10-17", "incorrect", "2026-10-18T09:00:00"),   # after the card: never counts
        pick("C", "D", "2026-10-17", "correct", "2026-10-16T10:00:00"),
        pick("E", "F", "2026-01-31", "correct", "2026-01-29T10:00:00", "UFC 325 - Sydney"),
        pick("E", "F", "2026-02-01", "correct", "2026-01-30T10:00:00", "UFC 325 - Australia"),
        pick("G", "H", "2026-10-24", "pending", "2026-10-22T10:00:00"),
        pick("I", "J", "2026-10-17", "void", "2026-10-16T10:00:00"),       # a no contest: tagged, never graded
        pick("K", "L", "2026-11-07", "void", "2026-11-05T10:00:00"),       # a card with nothing graded: no row
    ]}
    rows = ax.by_event(history)
    assert [r["date"] for r in rows] == ["2026-10-17", "2026-02-01"]
    assert {k: rows[0][k] for k in ("date", "event", "graded", "correct", "void")} == \
        {"date": "2026-10-17", "event": "E", "graded": 2, "correct": 2, "void": 1}
    # Each bout once, with its result, for the Card tab's tags.
    assert sorted((b["red"], b["result"]) for b in rows[0]["bouts"]) == [("A", "won"), ("C", "won"), ("I", "void")]
    assert rows[1]["graded"] == 1 and len(rows[1]["bouts"]) == 1
    payload = ax.performance_payload(history)
    assert payload["track_record"]["by_event"] == rows


# ------------------------------------------------- the parlay profiles caveat

def _profiles_file(window, multipliers=None, ship=None):
    import parlay_profiles as pp
    out = {"periods": {"dev": ["2016-11-01", "2023-10-31"], "window": ["2023-11-01", "2026-08-31"]},
           "results": {"dev": {}, "window": window},
           "ship": ship or {b: b for b in pp.ORDER}, "caveats": []}
    if multipliers is not None:
        out["multipliers"] = multipliers
    return out


def _record(tickets, wins=1, roi=-0.2):
    return {"tickets": tickets, "wins": wins, "roi": roi, "roi_low": -0.6, "roi_high": 0.3}


def test_a_rule_absent_from_the_backtest_is_not_measured_not_no_ticket():
    """Missing from the file and measured at zero are different facts: only a
    rule the backtest ran that built nothing "built no ticket"."""
    import parlay_profiles as pp
    steady, risker, lover = (pp.PROFILES[b]["target"] for b in pp.ORDER)
    text = ax.parlay_profiles_caveat(_profiles_file(
        {"steady": _record(0, wins=0, roi=None), "risk_lover": _record(40)},
        ship={"steady": "steady", "risker": "mixed", "risk_lover": "risk_lover"}))
    named = f"{risker} (mixed, else {pp.PROFILES['risker']['label'].lower()})"
    assert f"{named}: not measured" in text
    assert f"{steady}: no ticket was built" in text
    assert f"{lover}: 40 tickets, 1 won" in text
    assert text.count("no ticket was built") == 1


def test_the_caveat_quotes_what_the_tickets_paid_where_the_file_has_it():
    import parlay_profiles as pp
    window = {b: _record(41) for b in pp.ORDER}
    bare = ax.parlay_profiles_caveat(_profiles_file(window))
    assert "paying" not in bare, "no multiplier stats in the file, none quoted"
    spread = {"window": {"steady": {"tickets": 41, "median": 4.71, "min": 4.5, "max": 6.42},
                         "risker": {"tickets": 41, "median": 10.24, "min": 9.51, "max": 13.9},
                         # A rule with no settled ticket carries Nones: skipped.
                         "risk_lover": {"tickets": 0, "median": None, "min": None, "max": None}}}
    text = ax.parlay_profiles_caveat(_profiles_file(window, multipliers=spread))
    assert "paying x4.71 at the median (x4.50 to x6.42)" in text
    assert "paying x10.2 at the median (x9.51 to x13.9)" in text
    assert text.count("paying") == 2
    # Only the window's: the dev period's spread is not quoted as the window's.
    dev_only = ax.parlay_profiles_caveat(_profiles_file(
        window, multipliers={"dev": spread["window"]}))
    assert "paying" not in dev_only


# ------------------------------------------- refused bouts: the market only

def _matcher(name, opponent, price, book="BookA", seen="2026-12-10T15:31:43Z"):
    """A record as predict_card.match_fighter_to_odds returns it."""
    return {"name": name, "opponent": opponent, "best_odds": price,
            "odds": [{"book": book, "odds": price}, {"book": "BookB", "odds": price - 20}],
            "time": "2026-12-12", "cached_at": seen}


def test_a_refused_bout_exports_the_markets_chance_for_each_side_and_says_whose():
    """UFC 335 refused three bouts with a debutant the model has no data on.
    The price on file still says something, so the card shows it - through
    market_blend.devig, the rule the blend uses - labelled as the market's
    and flagged as never graded and never in a parlay."""
    import market_blend
    payload = ax.card_payload("E", "2026-12-12", [], skipped=[{
        "fight": "Damian Pinas vs Christopher Ewert", "reason": "NO DATA: ...",
        "red": "Damian Pinas", "blue": "Christopher Ewert",
        "unmeasured": ["Christopher Ewert"],
        "red_odds": _matcher("Damian Pinas", "Christopher Ewert", -1000, "FanDuel"),
        "blue_odds": _matcher("Christopher Ewert", "Damian Pinas", 891, "BetOnline.ag")}])
    m = payload["skipped"][0]["market"]
    assert m["red_prob"] == pytest.approx(market_blend.devig(-1000, 891), abs=1e-6)
    assert m["red_prob"] + m["blue_prob"] == pytest.approx(1.0, abs=1e-6)
    assert (m["red_odds"], m["blue_odds"]) == (-1000, 891)
    assert (m["red_book"], m["blue_book"]) == ("FanDuel", "BetOnline.ag")
    assert m["seen"] == "2026-12-10T15:31:43Z"
    assert m["label"] == "Market only: the model has no data on Christopher Ewert."
    assert m["source"] == "market only"
    assert m["graded"] is False and m["in_parlays"] is False
    assert m["missing_reason"] is None
    # Still a refusal: the reason stays, and nothing became a pick.
    assert payload["skipped"][0]["reason"] == "NO DATA: ..."
    assert payload["fights"] == []
    assert "market_only" in payload["caveats"]


def test_a_refused_bout_without_a_usable_price_says_why_and_shows_no_number():
    both = ax.skipped_market("A B", "C D", None, None, ["C D"])
    assert both["red_prob"] is None and both["blue_prob"] is None
    assert both["missing_reason"] == "no price on file for this bout"

    one = ax.skipped_market("A B", "C D", _matcher("A B", "C D", -200), None, ["C D"])
    assert one["red_prob"] is None and "no price on file for C D" in one["missing_reason"]

    # Two prices that are not one bout's (a namesake's line): neither is used.
    other = ax.skipped_market("A B", "C D", _matcher("A B", "E F", -200),
                              _matcher("C D", "A B", 180), ["C D"])
    assert other["red_prob"] is None and other["red_odds"] is None
    assert "not from one bout" in other["missing_reason"]

    # A pair implying a 33% margin is not a market view (market_blend.MAX_MARGIN).
    wide = ax.skipped_market("A B", "C D", _matcher("A B", "C D", -500),
                             _matcher("C D", "A B", 100), ["C D"])
    assert wide["red_prob"] is None and wide["margin"] == pytest.approx(1 / 3, abs=1e-5)
    assert "margin over 15%" in wide["missing_reason"]

    # Records that do not say whose price they are pair with nothing.
    nameless = ax.skipped_market("A B", "C D", {"best_odds": -150}, {"best_odds": 130})
    assert nameless["red_prob"] is None and "not from one bout" in nameless["missing_reason"]

    # Whatever goes wrong, the card is still written, the number missing with a reason.
    class Broken(dict):
        def get(self, *_):
            raise RuntimeError("boom")
    card = ax.card_payload("E", "2026-12-12", [], skipped=[{
        "fight": "A B vs C D", "reason": "no data", "red": "A B", "blue": "C D",
        "red_odds": Broken(), "blue_odds": Broken()}])
    assert card["skipped"][0]["market"]["red_prob"] is None
    assert "not computed on this run (RuntimeError)" in card["skipped"][0]["market"]["missing_reason"]


def test_a_refused_bout_names_the_unmeasured_fighter_from_the_reason_when_not_told():
    """A card written before refusals named their fighter still says whose
    record is missing: a corner the refusal's reason quotes."""
    m = ax.skipped_market("Quentin Pasley", "Junior Tafa",
                          reason="NO DATA: No data for 'Quentin Pasley'.  Did you mean: Kevin Casey (64%)?")
    assert m["unmeasured"] == ["Quentin Pasley"]
    assert m["label"] == "Market only: the model has no data on Quentin Pasley."
    told_none = ax.skipped_market("A B", "A B", unmeasured=[], reason="SAME FIGHTER: 'A B'")
    assert told_none["label"] == "Market only: the model made no prediction for this bout."


def test_predict_card_hands_the_refused_bouts_prices_to_the_app_export():
    """The prices reach card_payload through the matcher the card's own
    fights are priced from, read before the card and never logged."""
    import re
    source = (ENGINE / "predict_card.py").read_text()
    assert re.search(r"'red_odds': _skipped_odds\(red\),\s*'blue_odds': _skipped_odds\(blue\)", source)
    assert "return match_fighter_to_odds(name, CURRENT_ODDS)" in source
    assert re.search(r"'unmeasured': _s\.get\('unmeasured'\),\s*'red_odds': _s\.get\('red_odds'\), "
                     r"'blue_odds': _s\.get\('blue_odds'\)", source)
    # A refusal names the corners it is about.
    assert len(re.findall(r"_no_data_result\(red_name, blue_name, problems,\s*"
                          r"_unmeasured\(red_name, blue_name, resolved\)\)", source)) == 2
    # The refusal still never reaches bettability, parlays or the log.
    loop = source[source.index("for i, fight in enumerate(FIGHT_CARD):"):]
    refusal = loop[loop.index("if pred.get('status') == 'NO_DATA':"):]
    assert refusal.index("continue") < refusal.index("bet_info = calculate_bettability_score")


# ----------------------------------------------------- the edge, labelled

def _edge_file(**over):
    base = {"fights": 1234, "events": 99, "first": "2018-01-14", "last": "2026-08-01",
            "model_above_market": {"fights": 1234, "won": 0.4321, "model": 0.5555, "market": 0.4444,
                                   "vs_model": {"mean": -0.1234, "low": -0.1401, "high": -0.1067},
                                   "vs_market": {"mean": -0.0123, "low": -0.0277, "high": 0.0031}},
            "against_favourite": {"fights": 567, "won": 0.3889}}
    base.update(over)
    return base


def test_the_edge_caveat_reads_its_figures_from_the_measurement_file():
    """The edge is labelled the model's opinion, and what it has been worth
    is read from experiments/edge_side.json - change the file and the
    sentence changes; remove it and the figure is missing with its reason."""
    text = ax.edge_caveat(_edge_file())
    assert "the model's opinion, not betting value" in text
    assert "1,234 priced fights, 2018-2026" in text
    assert "won 43.2%" in text
    assert "12.3 points below (10.7 to 14.0 below) the model's chance" in text
    assert "1.2 points below (2.8 below to 0.3 above) the market's" in text
    assert "The market's number was the nearer." in text
    assert "won 38.9% of 567 fights" in text

    missing = ax.edge_caveat(None)
    assert "the model's opinion, not betting value" in missing
    assert "not measured" in missing and "edge_side.json" in missing
    assert ax.edge_evidence(None)["fights"] is None
    assert ax.edge_evidence(None)["reason"]

    payload = ax.card_payload("E", "2026-12-12", [], edge_measured=_edge_file())
    assert payload["edge_evidence"]["won"] == pytest.approx(0.4321)
    assert payload["edge_evidence"]["vs_model"]["low"] == pytest.approx(-0.1401)
    assert payload["caveats"]["edge"] == text
    assert ax.card_payload("E", "2026-12-12", [], edge_measured=None)["edge_evidence"]["fights"] is None


def test_the_card_exports_model_minus_market_beside_both_and_only_with_both():
    payload = ax.card_payload("E", "2026-12-12", [
        {"number": 1, "red": "A", "blue": "B", "pick": "A",
         "win_prob_model": 0.367757, "market_prob": 0.585062, "edge": -0.232243},
        {"number": 2, "red": "C", "blue": "D", "pick": "C",
         "win_prob_model": 0.61, "market_prob": None}])
    first, second = payload["fights"]
    assert first["model_minus_market"] == pytest.approx(0.367757 - 0.585062, abs=1e-6)
    assert first["edge"] == pytest.approx(-0.232243), "the card's edge field is unchanged"
    assert second["model_minus_market"] is None


def test_the_edge_measurement_export_is_the_side_the_model_rated_above_the_market():
    from experiments import edge_side
    frame = pd.DataFrame({
        "event": ["E1", "E1", "E2", "E2", "E3", "E3"],
        "date": ["2018-01-01"] * 2 + ["2019-01-01"] * 2 + ["2020-01-01"] * 2,
        "red_norm": list("abcdef"), "blue_norm": list("ghijkl"),
        "train_rows": [5000] * 6,
        # red's model and market chances; the model's side alternates corners
        "p_model": [0.70, 0.30, 0.60, 0.40, 0.55, 0.50],
        "p_market": [0.60, 0.45, 0.65, 0.35, 0.40, 0.50],
        "y": [1, 1, 0, 0, 1, 1]})
    out = edge_side.measure(frame)
    assert out["fights"] == 5 and out["tied"] == 1
    above = out["model_above_market"]
    # sides: red .70/.60 won; blue .70/.55 lost; blue .40/.35 won; red .40/.35 lost; red .55/.40 won
    assert above["won"] == pytest.approx(3 / 5)
    assert above["model"] == pytest.approx((0.70 + 0.70 + 0.40 + 0.40 + 0.55) / 5)
    assert above["market"] == pytest.approx((0.60 + 0.55 + 0.35 + 0.35 + 0.40) / 5)
    assert above["vs_model"]["mean"] == pytest.approx(above["won"] - above["model"])
    # the model's pick is the market's underdog in row 5 only, and won
    assert out["against_favourite"] == {"fights": 1, "won": pytest.approx(1.0)}


def test_no_measured_edge_figure_is_typed_into_the_app():
    """The figures live in the payload; the app's text carries none of them."""
    measured = ax.load_edge_measured()
    if not measured:
        pytest.skip("experiments/edge_side.json not written")
    app = (ENGINE.parent / "app" / "app.js").read_text() + (ENGINE.parent / "app" / "index.html").read_text()
    above = measured["model_above_market"]
    for x in (above["won"], above["model"], above["vs_model"]["mean"], above["vs_market"]["mean"],
              measured["against_favourite"]["won"]):
        pts = f"{abs(x) * 100:.1f}"
        for shown in (f"{pts}%", f"{pts} points", f"{pts} pts", f"{pts}&nbsp;pts", f"{abs(x):.3f}"):
            assert shown not in app, f"{shown} is typed into the app"
    assert f"{measured['fights']:,}" not in app and str(measured["fights"]) not in app


def test_the_app_labels_the_edge_and_the_refused_bouts_market_from_the_payload():
    app = (ENGINE.parent / "app" / "app.js").read_text()
    assert "f.model_minus_market" in app and "CARD.caveats.edge" in app
    assert "the model's opinion, not betting value" in app
    assert "marketOnly(s)" in app and "d.caveats.market_only" in app
    assert "m.missing_reason" in app and "m.label" in app
    assert "never graded, never in a parlay" in app


def test_the_app_draws_a_refused_bouts_market_or_its_reason():
    """marketOnly from app.js, run: the market's two chances under its label,
    the reason when there is no number, and a card that predates the field
    says so rather than drawing nothing."""
    import re
    import shutil
    import subprocess
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not available")
    app = (ENGINE.parent / "app" / "app.js").read_text()
    fn = re.search(r"^function marketOnly\(s\) \{.*?^\}\n", app, re.S | re.M).group(0)
    priced = ax.skipped_market("Damian Pinas", "Christopher Ewert",
                               _matcher("Damian Pinas", "Christopher Ewert", -1000, "FanDuel"),
                               _matcher("Christopher Ewert", "Damian Pinas", 891, "BetOnline.ag"),
                               ["Christopher Ewert"])
    unpriced = ax.skipped_market("A B", "C D", None, None, ["C D"])
    script = f"""
      const esc = (s) => String(s ?? "");
      const pct = (x, d = 0) => (x == null ? "—" : `${{(x * 100).toFixed(d)}}%`);
      const odds = (o) => (o == null ? "—" : o > 0 ? `+${{o}}` : `−${{Math.abs(o)}}`);
      const DESK = {{ ago: () => "2d ago" }};
      {fn}
      const out = [marketOnly({json.dumps({"red": "Damian Pinas", "blue": "Christopher Ewert", "market": priced})}),
                   marketOnly({json.dumps({"red": "A B", "blue": "C D", "market": unpriced})}),
                   marketOnly({{red: "A", blue: "B"}})];
      process.stdout.write(JSON.stringify(out));
    """
    res = subprocess.run([node, "-e", script], capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, res.stderr[-400:]
    shown, missing, old = json.loads(res.stdout)
    assert "Market only: the model has no data on Christopher Ewert." in shown
    assert "90.0%" in shown and "10.0%" in shown and "−1000" in shown and "+891" in shown
    assert "not a model pick" in shown and "2d ago" in shown
    assert "%" not in missing and "no price on file for this bout" in missing
    assert "written before" in old


def test_a_bout_with_no_live_row_names_nobody_as_unmeasured():
    """A refusal from the live-row pipeline (NoLiveRow) is about the bout, not
    one fighter's record: the label says the model made no prediction rather
    than guessing names from the reason text (review, 2026-12-11)."""
    import app_export as ax
    out = ax.skipped_market("Jon Jones", "Tom Aspinall", unmeasured=[],
                            reason="NO DATA: no live row for 'Jon Jones' vs 'Tom Aspinall' on 2026-12-12")
    assert "no prediction" in out["label"] and "Jon Jones" not in out["label"]


def test_a_fighters_display_name_is_from_their_latest_bout_in_either_corner():
    """The newest spelling wins wherever the fighter stood. Reading every red
    corner and then every blue one let an old blue bout outrank a newer red
    one."""
    import build_app_data as bad
    df = pd.DataFrame({
        "date": ["2025-07-19", "2026-04-11", "2026-09-19"],
        "r_id": ["x1", "p1", "p1"], "r_name": ["Dan Ige", "Patricio Pitbull", "Patricio Pitbull"],
        "b_id": ["p1", "x2", "x3"], "b_name": ["Patricio Freire", "Aaron Pico", "Dooho Choi"],
    })
    assert bad.latest_names(df)["p1"] == "Patricio Pitbull"
    swapped = df.assign(r_id=["p1", "x2", "x3"], r_name=["Patricio Freire", "Aaron Pico", "Dooho Choi"],
                        b_id=["x1", "p1", "p1"], b_name=["Dan Ige", "Patricio Pitbull", "Patricio Pitbull"])
    assert bad.latest_names(swapped)["p1"] == "Patricio Pitbull"


def test_high_confidence_counts_the_engine_shown_nows_picks_at_the_level_one_per_bout():
    # The quick view's "high confidence" carries its own record: the engine
    # shown now's graded picks at 65% or more, one per bout.
    import app_export as ax

    def pick(red, blue, prob, status, stamp="2026-11-02T10:00:00", date="2026-11-08"):
        return {"red_corner": red, "blue_corner": blue, "predicted_winner": red, "win_probability": prob,
                "status": status, "correct": status == "correct", "timestamp": stamp, "event_date": date,
                "event_name": "UFC Test"}
    history = {"predictions": [
        pick("A One", "B One", 0.70, "correct"),
        pick("A One", "B One", 0.72, "correct", stamp="2026-11-01T10:00:00"),   # the same bout, logged earlier
        pick("C Two", "D Two", 0.66, "incorrect"),
        pick("E Three", "F Three", 0.60, "correct"),                             # under the level
        pick("G Four", "H Four", 0.80, "correct", stamp="2026-09-20T10:00:00", date="2026-09-27"),  # an older engine
        pick("I Five", "J Five", 0.90, "pending"),                               # not graded
    ]}
    hc = ax.high_confidence(history)
    assert (hc["at_least"], hc["bouts"], hc["right"], hc["small_sample"]) == (0.65, 2, 1, True)
    assert "the engine shown now" in hc["scope"]
