"""Candidate A6: fighting at home, and time zones travelled.

Places are parsed from hand-written strings, columns from a small archive
and hand-written profiles; the last tests hold BLOCKED to the measurement on
the real data.
"""

import datetime
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ENGINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENGINE))

import candidate_home as ch


@pytest.mark.parametrize("text, country, zone", [
    ("Las Vegas, Nevada, USA", "United States", "America/Los_Angeles"),
    ("Abu Dhabi, United Arab Emirates", "United Arab Emirates", "Asia/Dubai"),
    ("London, England, United Kingdom", "United Kingdom", "Europe/London"),
    ("Rio de Janeiro, Brazil", "Brazil", "America/Sao_Paulo"),
    ("Perth, Western Australia, Australia", "Australia", "Australia/Perth"),
    ("Abu Dhabi, Abu Dhabi, United Arab Emirates", "United Arab Emirates", "Asia/Dubai"),
    ("Belfast, Northern Ireland, United Kingdom", "United Kingdom", "Europe/London"),
    ("Mexico City, Distrito Federal, Mexico", "Mexico", "America/Mexico_City"),
    ("Washington, DC, USA", "United States", "America/New_York"),
    ("Fortaleza, Ceará, Brazil", "Brazil", "America/Fortaleza"),
    ("Albuquerque, New Mexico, U.S.", "United States", "America/Denver"),
    ("Makhachkala, Republic of Dagestan, Russia", "Russia", "Europe/Moscow"),
    ("Macau, China", "China", "Asia/Shanghai"),
    ("Cupertino, California", "United States", "America/Los_Angeles"),
    ("Tbilisi, Georgia", "Georgia", "Asia/Tbilisi"),
    ("Atlanta, Georgia", "United States", "America/New_York"),
    ("Atlanta, Georgia, USA", "United States", "America/New_York"),
])
def test_tricky_locations(text, country, zone):
    place = ch.parse_place(text)
    assert place is not None, text
    assert (place.country, place.zone) == (country, zone)


@pytest.mark.parametrize("text", [
    None, float("nan"), "", "Somewhere",
    "Georgia",                                          # which one?
    "Perth, WA",                                        # Australia or Washington
    "Coconut Creek, Florida / Rio de Janeiro, Brazil",  # two homes
    "Boca Raton, Florida, U.S. Rio de Janeiro, Brazil", # a lost line break
])
def test_unsure_places_are_none(text):
    assert ch.parse_place(text) is None


def test_a_country_on_many_zones_without_a_state_knows_the_country_only():
    place = ch.parse_place("U.S.")
    assert place.country == "United States" and place.zone is None


def test_every_zone_in_the_tables_exists():
    zones = set(ch.COUNTRY_ZONE.values())
    for table in list(ch.REGION_ZONE.values()) + list(ch.CITY_ZONE.values()):
        zones |= set(table.values())
    day = datetime.date(2024, 1, 1)
    assert all(ch.utc_offset_hours(z, day) is not None for z in zones)


def test_the_offset_is_the_one_in_force_on_the_day():
    # Las Vegas moved to daylight time on 2020-03-08.
    tbilisi, vegas = "Asia/Tbilisi", "America/Los_Angeles"
    winter, summer = datetime.date(2020, 3, 7), datetime.date(2021, 8, 28)
    assert ch.clock_hours(ch.utc_offset_hours(tbilisi, winter),
                          ch.utc_offset_hours(vegas, winter)) == 12
    assert ch.clock_hours(ch.utc_offset_hours(tbilisi, summer),
                          ch.utc_offset_hours(vegas, summer)) == 11
    # The short way round the clock: Auckland (+13 in January) to Las Vegas
    # (-8) is three hours, not 21.
    jan = datetime.date(2026, 1, 10)
    assert ch.clock_hours(ch.utc_offset_hours("Pacific/Auckland", jan),
                          ch.utc_offset_hours(vegas, jan)) == 3


def archive(rows):
    """rows: (date, location, red id, red name, blue id, blue name)."""
    return pd.DataFrame([{"date": d, "location": loc, "event_name": "UFC",
                          "r_id": rid, "r_name": rn, "b_id": bid, "b_name": bn,
                          "winner": rn, "winner_id": rid, "method": "KO/TKO"}
                         for d, loc, rid, rn, bid, bn in rows])


PROFILES = [{"fighter": "Ann Lee", "fighting_out_of": "Albuquerque, New Mexico, U.S."},
            {"fighter": "Bea Cruz", "fighting_out_of": "Rio de Janeiro, Brazil"},
            {"fighter": "Cat Diaz", "fighting_out_of": ""},
            {"fighter": "Dot Park", "fighting_out_of": "U.S."}]
FIGHTS = archive([
    ("2024-01-13", "Las Vegas, Nevada, USA", "a1", "Ann Lee", "b1", "Bea Cruz"),
    ("2024-07-13", "Las Vegas, Nevada, USA", "c1", "Cat Diaz", "a1", "Ann Lee"),
    ("2024-10-05", "Rio de Janeiro, Brazil", "d1", "Dot Park", "b1", "Bea Cruz"),
    ("2024-11-09", None, "a1", "Ann Lee", "b1", "Bea Cruz"),
])


def test_home_and_hours():
    out = ch.columns(FIGHTS, PROFILES)
    first = out.iloc[0]
    assert (first["r_home"], first["b_home"]) == (1.0, 0.0)
    # January: Albuquerque -7, Las Vegas -8; Rio -3.
    assert (first["r_tz"], first["b_tz"]) == (1.0, 5.0)
    assert first["home_diff"] == 1.0 and first["tz_diff"] == -4.0
    # Dot is from the United States, zone unknown: home known, hours not.
    third = out.iloc[2]
    assert third["r_home"] == 0.0 and third["r_home_known"] == 1
    assert np.isnan(third["r_tz"]) and third["r_tz_known"] == 0
    assert third["b_home"] == 1.0 and third["b_tz"] == 0.0


def test_unknown_is_nan_with_a_zero_flag():
    out = ch.columns(FIGHTS, PROFILES)
    cat = out.iloc[1]                              # no home base on file
    assert cat["r_home_known"] == 0 and cat["r_tz_known"] == 0
    assert np.isnan(cat["r_home"]) and np.isnan(cat["r_tz"])
    nowhere = out.iloc[3]                          # the event has no location
    for c in "rb":
        assert nowhere[f"{c}_home_known"] == 0 and np.isnan(nowhere[f"{c}_home"])


def test_diffs_are_nan_when_either_side_is_unknown():
    out = ch.columns(FIGHTS, PROFILES)
    assert np.isnan(out.iloc[1]["home_diff"]) and np.isnan(out.iloc[1]["tz_diff"])
    assert out.iloc[1]["home_known_both"] == 0
    # Both homes known, one zone not: home_diff is there, tz_diff is not.
    assert out.iloc[2]["home_diff"] == -1.0 and np.isnan(out.iloc[2]["tz_diff"])
    assert np.isnan(out.iloc[3]["home_diff"])


def test_hiding_later_bouts_changes_nothing():
    # A second "Ann Lee" arrives in 2025; from then the name is refused, and
    # that must not reach back to 2024.
    fights = pd.concat([FIGHTS, archive([
        ("2025-03-01", "Las Vegas, Nevada, USA", "a2", "Ann Lee", "c1", "Cat Diaz"),
        ("2025-06-01", "Las Vegas, Nevada, USA", "a1", "Ann Lee", "d1", "Dot Park")])],
        ignore_index=True)
    full = ch.columns(fights, PROFILES)
    early = fights[fights["date"] < "2025-01-01"]
    pd.testing.assert_frame_equal(full.loc[early.index], ch.columns(early, PROFILES))
    assert full["r_home_known"].tolist()[-2:] == [0, 0]


def test_the_caveat_is_stated():
    assert "not point-in-time" in ch.CAVEAT
    assert "NOT STRICTLY POINT IN TIME" in ch.__doc__


REAL = ch.PROFILES.exists() and ch.candidate_debut.ARCHIVE.exists()


@pytest.mark.skipif(not REAL, reason="needs the archive and the profiles")
def test_blocked_agrees_with_the_measurement():
    measured = ch.blocked_reason()
    assert (ch.BLOCKED is None) == (measured is None), measured


@pytest.mark.skipif(not REAL, reason="needs the archive")
def test_every_archive_location_parses():
    real = ch.candidate_debut.read_archive()
    places = real["location"].dropna().unique()
    unparsed = [p for p in places if ch.parse_place(p) is None
                or ch.parse_place(p).zone is None]
    assert not unparsed
