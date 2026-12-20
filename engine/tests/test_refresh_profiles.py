"""refresh_profiles.py: re-reads the home base and nothing else, follows
redirects, and never writes a file a failing API would blank."""

import gzip
import json
import sys
from pathlib import Path

ENGINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENGINE))

import refresh_profiles as rp  # noqa: E402

BOX = "{{Infobox martial artist\n| name = X\n| fighting_out_of = [[Denver]], Colorado, U.S.\n}}"


def fake_get(responses):
    calls = []

    def get(params):
        calls.append(params)
        return responses.pop(0)
    return get, calls


def page(title, text):
    return {"title": title, "revisions": [{"slots": {"main": {"*": text}}}]}


def test_fetch_follows_normalisation_redirects_and_continuation():
    get, calls = fake_get([
        {"query": {"normalized": [{"from": "a_b", "to": "A b"}],
                   "redirects": [{"from": "A b", "to": "A B (fighter)"}],
                   "pages": {"1": page("A B (fighter)", BOX)}},
         "continue": {"rvcontinue": "x"}},
        {"query": {"pages": {"2": page("C", "plain")}}},
    ])
    got = rp.fetch(["a_b", "C", "Missing"], get=get)
    assert got == {"a_b": BOX, "C": "plain"}
    assert calls[0]["redirects"] == 1 and calls[1]["rvcontinue"] == "x"


def test_refresh_rewrites_only_the_home_base():
    rows = [{"fighter": "X", "page": "P", "affiliations": [{"team": "T"}],
             "fighting_out_of": "", "style": "s"},
            {"fighter": "Y", "page": "Q", "fighting_out_of": "Old"}]
    new, counts = rp.refresh(rows, {"P": BOX}, "2026-12-20")
    assert new[0] == {**rows[0], "fighting_out_of": "Denver, Colorado, U.S.",
                      "fighting_out_of_read": "2026-12-20"}
    assert new[1] == rows[1]                      # not fetched: kept, no date
    assert counts == {"rows": 2, "fetched": 1, "with_home": 2, "was_with_home": 1,
                      "changed": 1, "not_fetched": 1}


def test_main_writes_nothing_when_too_few_pages_came_back(tmp_path, monkeypatch):
    path = tmp_path / "profiles.jsonl.gz"
    rows = [{"fighter": str(i), "page": f"P{i}", "fighting_out_of": ""} for i in range(20)]
    rp.write_profiles(rows, path)
    before = path.read_bytes()
    monkeypatch.setattr(rp, "PROFILES", path)
    monkeypatch.setattr(rp.read_profiles, "__defaults__", (path,))
    monkeypatch.setattr(rp.write_profiles, "__defaults__", (path,))
    monkeypatch.setattr(rp, "fetch", lambda pages: {p: BOX for p in pages[:18]})
    assert rp.main([]) == 1                       # 90% < 95%
    assert path.read_bytes() == before
    monkeypatch.setattr(rp, "fetch", lambda pages: {p: BOX for p in pages})
    assert rp.main([]) == 0
    with gzip.open(path, "rt") as handle:
        written = [json.loads(line) for line in handle]
    assert all(r["fighting_out_of"] == "Denver, Colorado, U.S." for r in written)
    assert [r["fighter"] for r in written] == [r["fighter"] for r in rows]
