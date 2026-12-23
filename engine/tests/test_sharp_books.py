"""D1-04: Pinnacle and the Betfair exchange are recorded beside the US books
and never read by the headline (best price, median, picks, blend, parlays)."""
import gzip
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

ENGINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENGINE))

import odds_cache  # noqa: E402
import odds_provider as op  # noqa: E402

ON = {"UFC_SHARP_BOOKS": "on"}


def book(key, title, home_price, away_price, home="Alpha One", away="Beta Two"):
    return {"key": key, "title": title, "markets": [{"key": "h2h", "outcomes": [
        {"name": home, "price": home_price}, {"name": away, "price": away_price}]}]}


def event(books, home="Alpha One", away="Beta Two", when="2027-01-09T23:00:00Z", eid="e1"):
    return {"id": eid, "home_team": home, "away_team": away, "commence_time": when, "bookmakers": books}


US = [book("draftkings", "DraftKings", -150, 130), book("fanduel", "FanDuel", -145, 125),
      book("betmgm", "BetMGM", -155, 135)]
SHARP = [book("pinnacle", "Pinnacle", -120, 140), book("betfair_ex_eu", "Betfair", -118, 145)]


def test_switched_off_asks_exactly_what_it_always_asked():
    plan = op.ufc_plan(env={})
    assert plan["kind"] == "us"
    assert plan["params"] == {"regions": "us", "markets": "h2h", "oddsFormat": "american"}


def test_switched_on_names_the_us_books_and_the_two_sharp_ones_once_the_list_is_fresh(tmp_path):
    path = tmp_path / "check.json"
    first = op.ufc_plan(env=ON, path=path, now="2027-01-04T06:00:00")
    assert first["kind"] == "us" and first.get("recheck"), "the US list is read before it is named"
    op.record_answer(first, [event(US)], "1", now="2027-01-04T06:00:00", path=path)
    plan = op.ufc_plan(env=ON, path=path, now="2027-01-05T06:00:00")
    assert plan["kind"] == "sharp" and "regions" not in plan["params"]
    named = plan["params"]["bookmakers"].split(",")
    assert set(op.US_BOOKS) <= set(named) and set(op.SHARP_BOOKS) <= set(named)
    assert len(named) <= op.MAX_NAMED_BOOKS
    # A quarter later the list is read again.
    again = op.ufc_plan(env=ON, path=path, now="2027-05-01T06:00:00")
    assert again["kind"] == "us" and again.get("recheck")


def test_a_new_us_book_is_named_and_too_many_books_go_back_to_the_region(tmp_path):
    path = tmp_path / "check.json"
    extra = [book(f"newbook{i}", f"New {i}", -150, 130) for i in range(2)]
    op.record_answer({"kind": "us", "recheck": True}, [event(US + extra[:1])], "1",
                     now="2027-01-04T06:00:00", path=path, log=lambda *_: None)
    plan = op.ufc_plan(env=ON, path=path, now="2027-01-05T06:00:00")
    assert "newbook0" in plan["params"]["bookmakers"].split(",")
    op.record_answer({"kind": "us", "recheck": True}, [event(US + extra)], "1",
                     now="2027-01-04T06:00:00", path=path, log=lambda *_: None)
    plan = op.ufc_plan(env=ON, path=path, now="2027-01-05T06:00:00")
    assert plan["kind"] == "us", "9 US books and 2 sharp ones are more than one named list"


def _fresh(path):
    op.record_answer({"kind": "us", "recheck": True}, [event(US)], "1", now="2027-01-04T06:00:00", path=path)


def test_the_first_sharp_call_keeps_it_only_at_one_credit_and_half_the_card(tmp_path):
    path = tmp_path / "check.json"
    _fresh(path)
    plan = op.ufc_plan(env=ON, path=path, now="2027-01-05T06:00:00")
    bouts = [("Alpha One", "Beta Two"), ("Gamma Three", "Delta Four")]
    op.record_answer(plan, [event(US + SHARP)], "1", bouts=bouts, path=path, log=lambda *_: None)
    first = op.load_sharp_check(path)["first_call"]
    assert first["verdict"] == "keep" and first["coverage"]["pinnacle"]["share"] == 0.5
    assert op.ufc_plan(env=ON, path=path, now="2027-01-06T06:00:00")["kind"] == "sharp"


@pytest.mark.parametrize("cost,payload,why", [
    ("2", [event(US + SHARP)], "cost 2"),
    ("1", [event(US)], "Pinnacle priced 0%"),
    (None, [event(US + SHARP)], "not reported"),
])
def test_a_first_sharp_call_that_bills_more_or_misses_the_card_reverts(tmp_path, cost, payload, why):
    path = tmp_path / "check.json"
    _fresh(path)
    plan = op.ufc_plan(env=ON, path=path, now="2027-01-05T06:00:00")
    op.record_answer(plan, payload, cost, bouts=[("Alpha One", "Beta Two")], path=path, log=lambda *_: None)
    first = op.load_sharp_check(path)["first_call"]
    assert first["verdict"] == "revert" and why in first["reason"]
    after = op.ufc_plan(env=ON, path=path, now="2027-01-06T06:00:00")
    assert after["kind"] == "us" and "reverted" in after["why"]


def test_a_plain_us_call_writes_no_check_file(tmp_path):
    path = tmp_path / "check.json"
    op.record_answer(op.ufc_plan(env={}), [event(US)], "1", path=path)
    assert not path.exists()


def test_the_best_price_and_the_median_read_the_us_books_only():
    """Pinnacle quotes the dog at +140 and Betfair the favourite at -118,
    both better than any US book: without the filter parse_events would take
    them as "best", an unmeasured change to the headline."""
    with_sharp = odds_cache.parse_events([event(US + SHARP)])
    us_only = odds_cache.parse_events([event(US)])
    assert with_sharp == us_only
    (entry,) = with_sharp.values()
    assert set(entry["prices_a"]) | set(entry["prices_b"]) == {"DraftKings", "FanDuel", "BetMGM"}
    served = odds_cache._entry_odds(entry)
    for side in served.values():
        books = {o["book"] for o in side["odds"]}
        assert not books & {"Pinnacle", "Betfair"}
        median, n = odds_cache._median_american(side["odds"])
        assert n == 3


def test_the_ledger_keeps_every_book_and_the_spread(tmp_path):
    payload = [event(US + SHARP)]
    seen = datetime(2027, 1, 5, 6, tzinfo=timezone.utc)
    assert odds_cache.keep_history(payload, seen, root=tmp_path) == 10
    text = gzip.open(next(tmp_path.rglob("*-lines.csv.gz")), "rt").read()
    assert "Pinnacle" in text and "Betfair" in text
    rows = odds_cache.spread_rows(payload, "2027-01-05T06:00:00Z")
    (row,) = rows
    assert row["us_books"] == 3 and row["all_books"] == 5
    assert row["pinnacle_home"] == pytest.approx(odds_cache_devig(-120, 140))
    assert row["us_sd_home"] > 0 and row["all_sd_home"] > 0
    assert odds_cache.keep_spread(payload, seen, root=tmp_path) == 1


def odds_cache_devig(a, b):
    import market_blend
    return market_blend.devig(a, b)


def test_the_engine_fetch_leaves_the_sharp_books_out_of_its_own_prices():
    source = (ENGINE / "predict_card.py").read_text()
    block = source[source.index("def fetch_mma_odds"):source.index("def american_to_implied_prob")]
    loop = block[block.index("for book in sorted_books:"):]
    assert loop.index("_odds_provider.is_sharp(book)") < loop.index("for market in book.get('markets', [])")
