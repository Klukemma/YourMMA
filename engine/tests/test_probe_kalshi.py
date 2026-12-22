"""F1-08's probe on a made-up API: what it saves, matches and reports, and
that a failure is written down, never raised."""
import json
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import probe_kalshi as pk  # noqa: E402


def _api(calls):
    def fetch(url):
        calls.append(url)
        if "/series?" in url:
            return {"series": [{"ticker": "KXUFCFIGHT", "title": "UFC Fight"},
                               {"ticker": "KXNBA", "title": "NBA game"}]}
        if "/v2/markets?" in url:
            return {"markets": [
                {"ticker": "KXUFCFIGHT-25MAR01AB-A", "event_ticker": "KXUFCFIGHT-25MAR01AB",
                 "title": "Will Alex Pereira win?", "yes_sub_title": "Alex Pereira",
                 "expected_expiration_time": "2025-03-02T05:00:00Z"},
                {"ticker": "KXUFCFIGHT-25MAR01AB-B", "event_ticker": "KXUFCFIGHT-25MAR01AB",
                 "title": "Will Magomed Ankalaev win?", "yes_sub_title": "Magomed Ankalaev",
                 "expected_expiration_time": "2025-03-02T05:00:00Z"},
                {"ticker": "KXUFCFIGHT-26OCT01-KO", "event_ticker": "KXUFCFIGHT-26OCT01M",
                 "title": "Will the fight end by KO/TKO?", "expected_expiration_time": "2026-10-02T05:00:00Z"}]}
        if "/historical/cutoff" in url:
            return {"market_settled_ts": "2026-01-01T00:00:00Z"}
        if "/historical/markets?" in url and "KXUFCFIGHT" in url:
            return {"markets": [
                {"ticker": "KXUFCFIGHT-25MAR01PH-P", "event_ticker": "KXUFCFIGHT-25MAR01PH",
                 "title": "Will Jiri Prochazka win?", "yes_sub_title": "Jiri Prochazka",
                 "expected_expiration_time": "2025-03-02T05:00:00Z"}]}
        if "/historical/markets?" in url:
            return {"markets": []}
        if "/series/KXUFCFIGHT/markets/KXUFCFIGHT-25MAR01AB-A/candlesticks" in url:
            import urllib.error
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)    # settled: only /historical has it
        if "/candlesticks" in url:
            return {"candlesticks": [{"end_period_ts": 1740700800, "yes_bid": {"close": 44}, "yes_ask": {"close": 47},
                                      "volume": 10},
                                     {"end_period_ts": 1740787200, "yes_bid": {"close_dollars": "0.45"},
                                      "yes_ask": {"close_dollars": "0.48"}, "volume": 3}]}
        raise AssertionError(url)
    return fetch


BOUTS = [{"date": date(2025, 3, 1), "r_name": "Alex Pereira", "b_name": "Magomed Ankalaev"},
         {"date": date(2025, 3, 1), "r_name": "Jiri Prochazka", "b_name": "Jamahal Hill"}]


def test_the_probe_saves_matches_and_reports_against_the_fixed_thresholds(tmp_path):
    calls = []
    r = pk.probe(fetch=_api(calls), out_dir=tmp_path, bouts=BOUTS, sleep=lambda s: None, log=lambda *_: None)
    assert [s["ticker"] for s in r["series"]] == ["KXUFCFIGHT"]
    assert (tmp_path / "markets_KXUFCFIGHT.json.gz").exists()
    # A market only the historical listing has is added; this one names
    # Prochazka alone, and a bout needs both surnames, so it stays unmatched.
    assert r["historical"]["markets"] == 1 and r["coverage_2025"] == {"bouts": 2, "matched": 1, "share": 0.5}
    assert r["coverage_2026"] == {"bouts": 0, "matched": 0, "share": None}
    s = r["spread_2025"]["samples"][0]
    assert s["spread"] == 3.0 and s["at"] == 1740787200                  # the last candle before 00:00 UTC
    assert r["method_markets_since"]["markets"] == 1
    assert r["harvest"]["ok"] is False and "coverage 50%" in r["harvest"]["why"]
    assert r["winner_series"] == ["KXUFCFIGHT"]
    assert any("/historical/markets/KXUFCFIGHT-25MAR01AB-A/candlesticks" in u for u in calls)
    assert all(u.startswith(pk.BASE) for u in calls)
    assert json.loads((tmp_path / "report.json").read_text())["coverage_2025"]["matched"] == 1


def test_a_dead_api_is_written_down_not_raised(tmp_path):
    def down(url):
        raise OSError("refused")
    r = pk.probe(fetch=down, out_dir=tmp_path, bouts=BOUTS, sleep=lambda s: None, log=lambda *_: None)
    assert r["errors"] and r["harvest"] == {"ok": False, "why": "no UFC series answered"}


def test_a_429_is_waited_out_and_asked_again(monkeypatch):
    import io
    import urllib.error
    import urllib.request
    answers = [urllib.error.HTTPError("u", 429, "Too Many", {}, None), io.BytesIO(b'{"ok": 1}')]
    waits = []

    class Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def urlopen(req, timeout=30):
        a = answers.pop(0)
        if isinstance(a, Exception):
            raise a
        return Resp(a.getvalue())
    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    assert pk.get("https://x", sleep=waits.append) == {"ok": 1} and waits == [5]


def test_a_candle_price_is_read_in_cents_whatever_its_unit():
    assert pk._cents({"close": 44}) == 44.0
    assert pk._cents({"close": 0.45}) == 45.0 and pk._cents({"close": "0.3400"}) == 34.0
    assert pk._cents({"close_dollars": "0.48"}) == 48.0 and pk._cents({}) is None and pk._cents(None) is None
