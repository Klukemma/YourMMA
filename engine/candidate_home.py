"""Candidate A6: fighting at home, and the time zones a fighter travelled.

CAVEAT - NOT STRICTLY POINT IN TIME. A fighter's home base is the
`fighting_out_of` of their Wikipedia infobox (fighter_profiles.jsonl.gz),
read as the article stands at the harvest: where they train TODAY. A fighter
who moved camps is credited with their current base for every past fight.
The event's place is the archive's own `location`, known before the fight.
(CAVEAT below carries the same text for a report to print.)

COLUMNS, for each corner c in {r, b}:

  c_home         1 when the event is in the fighter's home country, else 0;
                 NaN when either country is unknown;
  c_home_known   1 when c_home is known, else 0;
  c_tz           hours between the UTC offset of the fighter's home base and
                 the event's, each taken at the event's date (zoneinfo, so
                 daylight saving is as it was that day); NaN when either zone
                 is unknown. The difference is read on the clock face, so it
                 is at most 12: Auckland (UTC+13 in January) to Las Vegas
                 (UTC-8) is 3 hours, not 21 - the body clock shifts the short
                 way round;
  c_tz_known     1 when c_tz is known, else 0;

  and home_diff, tz_diff (red minus blue, NaN unless both corners are
  known) and home_known_both.

PLACES. "City, State, Country" or "City, Country", the archive's form and
Wikipedia's. The country is the last part (aliases: USA / U.S. / United
States; England, Scotland, Wales and Northern Ireland are the United
Kingdom; Hong Kong and Macau count as China, as the archive files Macau
events under China). A place with no country ("Cupertino, California") is
read from a US state, Canadian province, Brazilian or Australian state that
names only one country. The zone comes from the country when it has one; for
the United States, Canada, Brazil, Australia, Russia, Mexico and Kazakhstan
from the state or region, or failing that the city, through the tables
below. A state on two zones takes its main one (Texas: Central; Florida and
Kentucky: Eastern; Idaho: Mountain), and a country listed with one zone
ignores its outlying islands (Spain: Madrid, not the Canaries) - at most an
hour wrong for the few who live there. Anything else - a multi-zone country
with no state ("U.S."), an unknown state - leaves the zone unknown and the
country known. Refused as ambiguous (unknown): "Atlanta, Georgia" vs
"Tbilisi, Georgia" when the city does not settle it, and a field naming two
countries.

MATCHING a fighter to a profile: by normalised name, through the archive's
canonical id (candidate_debut.fighters), with the names the id carried up to
the fight; refused while another archive fighter has carried the name by
then (Bruno Silva), or when two of the fighter's names give different homes.

BLOCKED is the module's verdict on the data: None if usable, else why not.
The rule: at least 50% of archive fights since 2015 must have both corners'
home known. blocked_reason() measures it again; a test holds the constant to
the measurement.

    python engine/candidate_home.py      coverage, parse failures, BLOCKED

No outcome is computed here; a separate, pre-registered test measures the
columns. No network service is called.
"""

import argparse
import datetime
import gzip
import json
import re
import sys
from collections import Counter, namedtuple
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import numpy as np
import pandas as pd

ENGINE = Path(__file__).resolve().parent
sys.path.insert(0, str(ENGINE))

import candidate_debut
from name_resolution import norm_name

PROFILES = ENGINE / "data" / "fighter_profiles.jsonl.gz"
SINCE = candidate_debut.SINCE
MIN_BOTH_KNOWN = 0.50

CAVEAT = ("Home base is today's Wikipedia `fighting_out_of`, harvested once: "
          "it is not point-in-time, and a fighter who moved is credited with "
          "the current base for every past fight. The event's location is "
          "point-in-time.")

# Measured 2026-12-20 on the archive through 2026-12-12 (blocked_reason()).
BLOCKED = (
    "Home base is known for 6 archive fighters (9 of 2,664 profiles hold a "
    "fighting_out_of), so 2 of the 6,012 fights since 2015 (0.03%) have both "
    "corners' home known, against the 50% required. The cause is upstream: "
    "the infobox field is `fighting_out_of`, which fighter_profile.infobox "
    "keys as 'fighting_out_of', but fighter_profile.profile reads "
    "'fightingoutof' and falls back to 'residence' (where the 9 come from). "
    "Fixing that key and re-harvesting (harvest_world.py, network) is the "
    "way in; profiles exist for both corners of 69.8% of those fights, the "
    "ceiling before any profile lacks the field.")

Place = namedtuple("Place", "country region zone")

# --- countries -------------------------------------------------------------
# Countries on one zone (as the fighter's home or an event's place). Keys are
# the canonical names; the value is the IANA zone.
COUNTRY_ZONE = {
    "Afghanistan": "Asia/Kabul", "Albania": "Europe/Tirane",
    "Algeria": "Africa/Algiers", "Angola": "Africa/Luanda",
    "Argentina": "America/Argentina/Buenos_Aires", "Armenia": "Asia/Yerevan",
    "Austria": "Europe/Vienna", "Azerbaijan": "Asia/Baku",
    "Bahamas": "America/Nassau", "Bahrain": "Asia/Bahrain",
    "Barbados": "America/Barbados", "Belarus": "Europe/Minsk",
    "Belgium": "Europe/Brussels", "Belize": "America/Belize",
    "Bolivia": "America/La_Paz", "Bosnia and Herzegovina": "Europe/Sarajevo",
    "Bulgaria": "Europe/Sofia", "Cameroon": "Africa/Douala",
    "Cape Verde": "Atlantic/Cape_Verde", "Chile": "America/Santiago",
    "China": "Asia/Shanghai", "Colombia": "America/Bogota",
    "Republic of the Congo": "Africa/Brazzaville",
    "Costa Rica": "America/Costa_Rica", "Croatia": "Europe/Zagreb",
    "Cuba": "America/Havana", "Cyprus": "Asia/Nicosia",
    "Czech Republic": "Europe/Prague", "Denmark": "Europe/Copenhagen",
    "Dominican Republic": "America/Santo_Domingo",
    "Ecuador": "America/Guayaquil", "Egypt": "Africa/Cairo",
    "El Salvador": "America/El_Salvador", "Estonia": "Europe/Tallinn",
    "Ethiopia": "Africa/Addis_Ababa", "Fiji": "Pacific/Fiji",
    "Finland": "Europe/Helsinki", "France": "Europe/Paris",
    "Gabon": "Africa/Libreville", "Georgia": "Asia/Tbilisi",
    "Germany": "Europe/Berlin", "Ghana": "Africa/Accra",
    "Greece": "Europe/Athens", "Guam": "Pacific/Guam",
    "Guatemala": "America/Guatemala", "Guyana": "America/Guyana",
    "Haiti": "America/Port-au-Prince", "Honduras": "America/Tegucigalpa",
    "Hungary": "Europe/Budapest", "Iceland": "Atlantic/Reykjavik",
    "India": "Asia/Kolkata", "Iran": "Asia/Tehran", "Iraq": "Asia/Baghdad",
    "Ireland": "Europe/Dublin", "Israel": "Asia/Jerusalem",
    "Italy": "Europe/Rome", "Ivory Coast": "Africa/Abidjan",
    "Jamaica": "America/Jamaica", "Japan": "Asia/Tokyo",
    "Jordan": "Asia/Amman", "Kenya": "Africa/Nairobi",
    "Kosovo": "Europe/Belgrade", "Kuwait": "Asia/Kuwait",
    "Kyrgyzstan": "Asia/Bishkek", "Latvia": "Europe/Riga",
    "Lebanon": "Asia/Beirut", "Lithuania": "Europe/Vilnius",
    "Luxembourg": "Europe/Luxembourg", "Malaysia": "Asia/Kuala_Lumpur",
    "Malta": "Europe/Malta", "Moldova": "Europe/Chisinau",
    "Mongolia": "Asia/Ulaanbaatar", "Montenegro": "Europe/Podgorica",
    "Morocco": "Africa/Casablanca", "Netherlands": "Europe/Amsterdam",
    "New Zealand": "Pacific/Auckland", "Nicaragua": "America/Managua",
    "Nigeria": "Africa/Lagos", "North Macedonia": "Europe/Skopje",
    "Norway": "Europe/Oslo", "Pakistan": "Asia/Karachi",
    "Palestine": "Asia/Hebron", "Panama": "America/Panama",
    "Paraguay": "America/Asuncion", "Peru": "America/Lima",
    "Philippines": "Asia/Manila", "Poland": "Europe/Warsaw",
    "Portugal": "Europe/Lisbon", "Puerto Rico": "America/Puerto_Rico",
    "Qatar": "Asia/Qatar", "Romania": "Europe/Bucharest",
    "Saudi Arabia": "Asia/Riyadh", "Senegal": "Africa/Dakar",
    "Serbia": "Europe/Belgrade", "Singapore": "Asia/Singapore",
    "Slovakia": "Europe/Bratislava", "Slovenia": "Europe/Ljubljana",
    "South Africa": "Africa/Johannesburg", "South Korea": "Asia/Seoul",
    "Spain": "Europe/Madrid", "Sri Lanka": "Asia/Colombo",
    "Suriname": "America/Paramaribo", "Sweden": "Europe/Stockholm",
    "Switzerland": "Europe/Zurich", "Syria": "Asia/Damascus",
    "Taiwan": "Asia/Taipei", "Tajikistan": "Asia/Dushanbe",
    "Thailand": "Asia/Bangkok", "Trinidad and Tobago": "America/Port_of_Spain",
    "Tunisia": "Africa/Tunis", "Turkey": "Europe/Istanbul",
    "Turkmenistan": "Asia/Ashgabat", "Uganda": "Africa/Kampala",
    "Ukraine": "Europe/Kyiv", "United Arab Emirates": "Asia/Dubai",
    "United Kingdom": "Europe/London", "Uruguay": "America/Montevideo",
    "Uzbekistan": "Asia/Tashkent", "Venezuela": "America/Caracas",
    "Vietnam": "Asia/Ho_Chi_Minh", "Zimbabwe": "Africa/Harare",
}
# Countries on several zones: the zone comes from REGION_ZONE / CITY_ZONE.
MULTI_ZONE = {"United States", "Canada", "Brazil", "Australia", "Russia",
              "Mexico", "Kazakhstan", "Indonesia",
              "Democratic Republic of the Congo"}
COUNTRIES = set(COUNTRY_ZONE) | MULTI_ZONE

# Other spellings, keyed by name_resolution.norm_name of the spelling.
COUNTRY_ALIAS = {
    "usa": "United States", "us": "United States", "u s": "United States",
    "u s a": "United States", "united states of america": "United States",
    "uk": "United Kingdom", "u k": "United Kingdom",
    "great britain": "United Kingdom", "britain": "United Kingdom",
    "england": "United Kingdom", "scotland": "United Kingdom",
    "wales": "United Kingdom", "northern ireland": "United Kingdom",
    "republic of ireland": "Ireland", "czechia": "Czech Republic",
    "korea": "South Korea", "republic of korea": "South Korea",
    "uae": "United Arab Emirates", "u a e": "United Arab Emirates",
    "the netherlands": "Netherlands", "holland": "Netherlands",
    "russian federation": "Russia", "people s republic of china": "China",
    "prc": "China", "hong kong": "China", "macau": "China", "macao": "China",
    "bosnia": "Bosnia and Herzegovina",
    "bosnia herzegovina": "Bosnia and Herzegovina",
    "kyrgyz republic": "Kyrgyzstan", "turkiye": "Turkey",
    "cote d ivoire": "Ivory Coast", "macedonia": "North Macedonia",
    "trinidad": "Trinidad and Tobago", "dr congo": "Democratic Republic of the Congo",
    "drc": "Democratic Republic of the Congo",
    "congo": "Republic of the Congo", "brasil": "Brazil", "mexique": "Mexico",
}
COUNTRY_ALIAS.update({norm_name(c): c for c in COUNTRIES})

# --- states, provinces and regions -----------------------------------------
# {country: {norm_name(region): zone}}. Two-letter postal codes included
# where people write them ("Las Vegas, NV").
_US = {
    "alabama": "America/Chicago", "alaska": "America/Anchorage",
    "arizona": "America/Phoenix", "arkansas": "America/Chicago",
    "california": "America/Los_Angeles", "colorado": "America/Denver",
    "connecticut": "America/New_York", "delaware": "America/New_York",
    "district of columbia": "America/New_York", "dc": "America/New_York",
    "d c": "America/New_York", "washington d c": "America/New_York",
    "florida": "America/New_York", "georgia": "America/New_York",
    "hawaii": "Pacific/Honolulu", "idaho": "America/Boise",
    "illinois": "America/Chicago", "indiana": "America/Indiana/Indianapolis",
    "iowa": "America/Chicago", "kansas": "America/Chicago",
    "kentucky": "America/New_York", "louisiana": "America/Chicago",
    "maine": "America/New_York", "maryland": "America/New_York",
    "massachusetts": "America/New_York", "michigan": "America/Detroit",
    "minnesota": "America/Chicago", "mississippi": "America/Chicago",
    "missouri": "America/Chicago", "montana": "America/Denver",
    "nebraska": "America/Chicago", "nevada": "America/Los_Angeles",
    "new hampshire": "America/New_York", "new jersey": "America/New_York",
    "new mexico": "America/Denver", "new york": "America/New_York",
    "north carolina": "America/New_York", "north dakota": "America/Chicago",
    "ohio": "America/New_York", "oklahoma": "America/Chicago",
    "oregon": "America/Los_Angeles", "pennsylvania": "America/New_York",
    "rhode island": "America/New_York", "south carolina": "America/New_York",
    "south dakota": "America/Chicago", "tennessee": "America/Chicago",
    "texas": "America/Chicago", "utah": "America/Denver",
    "vermont": "America/New_York", "virginia": "America/New_York",
    "washington": "America/Los_Angeles", "west virginia": "America/New_York",
    "wisconsin": "America/Chicago", "wyoming": "America/Denver",
}
_US_CODES = {
    "al": "alabama", "ak": "alaska", "az": "arizona", "ar": "arkansas",
    "ca": "california", "co": "colorado", "ct": "connecticut",
    "de": "delaware", "fl": "florida", "ga": "georgia", "hi": "hawaii",
    "id": "idaho", "il": "illinois", "in": "indiana", "ia": "iowa",
    "ks": "kansas", "ky": "kentucky", "la": "louisiana", "me": "maine",
    "md": "maryland", "ma": "massachusetts", "mi": "michigan",
    "mn": "minnesota", "ms": "mississippi", "mo": "missouri",
    "mt": "montana", "ne": "nebraska", "nv": "nevada",
    "nh": "new hampshire", "nj": "new jersey", "nm": "new mexico",
    "ny": "new york", "nc": "north carolina", "nd": "north dakota",
    "oh": "ohio", "ok": "oklahoma", "or": "oregon", "pa": "pennsylvania",
    "ri": "rhode island", "sc": "south carolina", "sd": "south dakota",
    "tn": "tennessee", "tx": "texas", "ut": "utah", "vt": "vermont",
    "va": "virginia", "wa": "washington", "wv": "west virginia",
    "wi": "wisconsin", "wy": "wyoming",
}
_US.update({code: _US[name] for code, name in _US_CODES.items()})
_CA = {
    "alberta": "America/Edmonton", "ab": "America/Edmonton",
    "british columbia": "America/Vancouver", "bc": "America/Vancouver",
    "manitoba": "America/Winnipeg", "mb": "America/Winnipeg",
    "new brunswick": "America/Moncton", "nb": "America/Moncton",
    "newfoundland and labrador": "America/St_Johns",
    "newfoundland": "America/St_Johns", "nl": "America/St_Johns",
    "nova scotia": "America/Halifax", "ns": "America/Halifax",
    "ontario": "America/Toronto", "on": "America/Toronto",
    "prince edward island": "America/Halifax", "pe": "America/Halifax",
    "quebec": "America/Toronto", "qc": "America/Toronto",
    "saskatchewan": "America/Regina", "sk": "America/Regina",
    "yukon": "America/Whitehorse", "northwest territories": "America/Edmonton",
    "nunavut": "America/Iqaluit",
}
_BR = {
    "acre": "America/Rio_Branco", "alagoas": "America/Maceio",
    "amapa": "America/Belem", "amazonas": "America/Manaus",
    "bahia": "America/Bahia", "ceara": "America/Fortaleza",
    "distrito federal": "America/Sao_Paulo", "federal district": "America/Sao_Paulo",
    "espirito santo": "America/Sao_Paulo", "goias": "America/Sao_Paulo",
    "maranhao": "America/Fortaleza", "mato grosso": "America/Cuiaba",
    "mato grosso do sul": "America/Campo_Grande",
    "minas gerais": "America/Sao_Paulo", "para": "America/Belem",
    "paraiba": "America/Fortaleza", "parana": "America/Sao_Paulo",
    "pernambuco": "America/Recife", "piaui": "America/Fortaleza",
    "rio de janeiro": "America/Sao_Paulo",
    "rio grande do norte": "America/Fortaleza",
    "rio grande do sul": "America/Sao_Paulo", "rondonia": "America/Porto_Velho",
    "roraima": "America/Boa_Vista", "santa catarina": "America/Sao_Paulo",
    "sao paulo": "America/Sao_Paulo", "sergipe": "America/Maceio",
    "tocantins": "America/Araguaina",
}
_AU = {
    "new south wales": "Australia/Sydney", "nsw": "Australia/Sydney",
    "victoria": "Australia/Melbourne", "vic": "Australia/Melbourne",
    "queensland": "Australia/Brisbane", "qld": "Australia/Brisbane",
    "western australia": "Australia/Perth", "wa": "Australia/Perth",
    "south australia": "Australia/Adelaide", "sa": "Australia/Adelaide",
    "tasmania": "Australia/Hobart", "tas": "Australia/Hobart",
    "australian capital territory": "Australia/Sydney", "act": "Australia/Sydney",
    "northern territory": "Australia/Darwin", "nt": "Australia/Darwin",
}
# Russian regions, by the word that names them ("Republic of Dagestan",
# "Sverdlovsk Oblast" and "Primorsky Krai" are read without the generic
# words, see _region_key).
_RU = {
    "moscow": "Europe/Moscow", "saint petersburg": "Europe/Moscow",
    "st petersburg": "Europe/Moscow", "leningrad": "Europe/Moscow",
    "dagestan": "Europe/Moscow", "chechnya": "Europe/Moscow",
    "chechen": "Europe/Moscow", "ingushetia": "Europe/Moscow",
    "kabardino balkaria": "Europe/Moscow", "kabardino balkar": "Europe/Moscow",
    "north ossetia alania": "Europe/Moscow", "north ossetia": "Europe/Moscow",
    "karachay cherkessia": "Europe/Moscow", "adygea": "Europe/Moscow",
    "krasnodar": "Europe/Moscow", "stavropol": "Europe/Moscow",
    "rostov": "Europe/Moscow", "tatarstan": "Europe/Moscow",
    "nizhny novgorod": "Europe/Moscow", "voronezh": "Europe/Moscow",
    "kaliningrad": "Europe/Kaliningrad", "samara": "Europe/Samara",
    "udmurtia": "Europe/Samara", "volgograd": "Europe/Volgograd",
    "saratov": "Europe/Saratov", "astrakhan": "Europe/Astrakhan",
    "ulyanovsk": "Europe/Ulyanovsk", "bashkortostan": "Asia/Yekaterinburg",
    "sverdlovsk": "Asia/Yekaterinburg", "chelyabinsk": "Asia/Yekaterinburg",
    "perm": "Asia/Yekaterinburg", "tyumen": "Asia/Yekaterinburg",
    "orenburg": "Asia/Yekaterinburg", "omsk": "Asia/Omsk",
    "novosibirsk": "Asia/Novosibirsk", "kemerovo": "Asia/Novokuznetsk",
    "altai": "Asia/Barnaul", "tomsk": "Asia/Tomsk",
    "krasnoyarsk": "Asia/Krasnoyarsk", "tuva": "Asia/Krasnoyarsk",
    "khakassia": "Asia/Krasnoyarsk", "irkutsk": "Asia/Irkutsk",
    "buryatia": "Asia/Irkutsk", "zabaykalsky": "Asia/Chita",
    "sakha": "Asia/Yakutsk", "yakutia": "Asia/Yakutsk", "amur": "Asia/Yakutsk",
    "primorsky": "Asia/Vladivostok", "khabarovsk": "Asia/Vladivostok",
    "sakhalin": "Asia/Sakhalin", "magadan": "Asia/Magadan",
    "kamchatka": "Asia/Kamchatka",
}
_MX = {
    "baja california": "America/Tijuana", "baja california sur": "America/Mazatlan",
    "sonora": "America/Hermosillo", "sinaloa": "America/Mazatlan",
    "nayarit": "America/Mazatlan", "chihuahua": "America/Chihuahua",
    "quintana roo": "America/Cancun", "nuevo leon": "America/Monterrey",
    "coahuila": "America/Monterrey", "tamaulipas": "America/Monterrey",
    "distrito federal": "America/Mexico_City", "mexico city": "America/Mexico_City",
    "cdmx": "America/Mexico_City", "jalisco": "America/Mexico_City",
    "estado de mexico": "America/Mexico_City", "puebla": "America/Mexico_City",
    "guanajuato": "America/Mexico_City", "michoacan": "America/Mexico_City",
    "veracruz": "America/Mexico_City", "oaxaca": "America/Mexico_City",
    "guerrero": "America/Mexico_City", "chiapas": "America/Mexico_City",
    "yucatan": "America/Merida", "queretaro": "America/Mexico_City",
    "san luis potosi": "America/Mexico_City", "aguascalientes": "America/Mexico_City",
    "zacatecas": "America/Mexico_City", "durango": "America/Monterrey",
    "hidalgo": "America/Mexico_City", "morelos": "America/Mexico_City",
    "tlaxcala": "America/Mexico_City", "tabasco": "America/Mexico_City",
    "campeche": "America/Merida", "colima": "America/Mexico_City",
}
_KZ = {"almaty": "Asia/Almaty", "astana": "Asia/Almaty", "nur sultan": "Asia/Almaty",
       "shymkent": "Asia/Almaty", "turkistan": "Asia/Almaty",
       "karaganda": "Asia/Almaty", "taraz": "Asia/Almaty", "zhambyl": "Asia/Almaty",
       "aktobe": "Asia/Aqtobe", "atyrau": "Asia/Atyrau", "aktau": "Asia/Aqtau",
       "mangystau": "Asia/Aqtau", "oral": "Asia/Oral", "uralsk": "Asia/Oral",
       "kyzylorda": "Asia/Qyzylorda", "kostanay": "Asia/Qostanay"}
REGION_ZONE = {"United States": _US, "Canada": _CA, "Brazil": _BR,
               "Australia": _AU, "Russia": _RU, "Mexico": _MX,
               "Kazakhstan": _KZ}
# Cities, for a multi-zone country named without its state ("Rio de
# Janeiro, Brazil", "Makhachkala, Russia"). A city that is also its state's
# name is found through REGION_ZONE already.
CITY_ZONE = {
    "United States": {"new york city": "America/New_York",
                      "las vegas": "America/Los_Angeles",
                      "los angeles": "America/Los_Angeles",
                      "chicago": "America/Chicago", "houston": "America/Chicago",
                      "miami": "America/New_York", "denver": "America/Denver",
                      "phoenix": "America/Phoenix", "albuquerque": "America/Denver",
                      "san diego": "America/Los_Angeles"},
    "Canada": {"montreal": "America/Toronto", "toronto": "America/Toronto",
               "vancouver": "America/Vancouver", "calgary": "America/Edmonton",
               "edmonton": "America/Edmonton", "winnipeg": "America/Winnipeg",
               "ottawa": "America/Toronto", "halifax": "America/Halifax"},
    "Brazil": {"belo horizonte": "America/Sao_Paulo", "curitiba": "America/Sao_Paulo",
               "porto alegre": "America/Sao_Paulo", "brasilia": "America/Sao_Paulo",
               "fortaleza": "America/Fortaleza", "recife": "America/Recife",
               "salvador": "America/Bahia", "manaus": "America/Manaus",
               "belem": "America/Belem", "natal": "America/Fortaleza",
               "goiania": "America/Sao_Paulo", "florianopolis": "America/Sao_Paulo",
               "joao pessoa": "America/Fortaleza", "teresina": "America/Fortaleza",
               "cuiaba": "America/Cuiaba", "campo grande": "America/Campo_Grande",
               "nova friburgo": "America/Sao_Paulo", "niteroi": "America/Sao_Paulo"},
    "Australia": {"sydney": "Australia/Sydney", "melbourne": "Australia/Melbourne",
                  "brisbane": "Australia/Brisbane", "perth": "Australia/Perth",
                  "adelaide": "Australia/Adelaide", "hobart": "Australia/Hobart",
                  "canberra": "Australia/Sydney", "darwin": "Australia/Darwin",
                  "gold coast": "Australia/Brisbane"},
    "Russia": {"makhachkala": "Europe/Moscow", "grozny": "Europe/Moscow",
               "kazan": "Europe/Moscow", "nalchik": "Europe/Moscow",
               "vladikavkaz": "Europe/Moscow", "sochi": "Europe/Moscow",
               "rostov on don": "Europe/Moscow", "yekaterinburg": "Asia/Yekaterinburg",
               "ufa": "Asia/Yekaterinburg", "ulan ude": "Asia/Irkutsk",
               "yakutsk": "Asia/Yakutsk", "vladivostok": "Asia/Vladivostok",
               "novokuznetsk": "Asia/Novokuznetsk", "barnaul": "Asia/Barnaul",
               "chita": "Asia/Chita"},
    "Mexico": {"tijuana": "America/Tijuana", "mexicali": "America/Tijuana",
               "ensenada": "America/Tijuana", "hermosillo": "America/Hermosillo",
               "monterrey": "America/Monterrey", "guadalajara": "America/Mexico_City",
               "cancun": "America/Cancun", "ciudad juarez": "America/Ciudad_Juarez",
               "culiacan": "America/Mazatlan", "mazatlan": "America/Mazatlan",
               "merida": "America/Merida"},
    "Kazakhstan": {},
}
# "Georgia" is a US state and a country. Two parts ("X, Georgia") are
# settled only by a city on these lists; three ("X, Georgia, USA") by the
# country after it.
GEORGIA_COUNTRY_CITIES = {"tbilisi", "batumi", "kutaisi", "rustavi", "zugdidi",
                          "gori", "poti", "telavi", "kobuleti"}
GEORGIA_STATE_CITIES = {"atlanta", "savannah", "augusta", "columbus", "macon",
                        "athens", "duluth", "marietta", "alpharetta",
                        "lawrenceville", "albany", "roswell", "sandy springs"}
# Parts that begin with a country's name and are not a second country.
_COUNTRY_PREFIX_OK = {"mexico city", "panama city", "kuwait city",
                      "guatemala city", "luxembourg city", "singapore",
                      "georgia tech"}
_GENERIC = {"oblast", "krai", "kray", "republic", "of", "the", "region",
            "province", "state", "autonomous", "okrug", "federal", "city"}


def _region_key(text):
    """A region with its generic words removed ("republic of dagestan" ->
    "dagestan"); a name that is nothing but generic words is kept."""
    kept = [w for w in text.split() if w not in _GENERIC]
    return " ".join(kept) if kept else text


def _lookup(table, part):
    if part in table:
        return table[part]
    return table.get(_region_key(part))


def _countries_in(part):
    """Countries a part's leading words name (two countries joined into one
    part by a lost line break: "u s rio de janeiro")."""
    if part in _COUNTRY_PREFIX_OK:
        return set()
    return {country for alias, country in COUNTRY_ALIAS.items()
            if part.startswith(alias + " ")}


def _parse_one(segment):
    parts = [norm_name(p) for p in segment.split(",")]
    parts = [p for p in parts if p]
    if not parts:
        return None
    last = parts[-1]
    country = COUNTRY_ALIAS.get(last)
    rest = parts[:-1]
    if last == "georgia":
        city = parts[0] if len(parts) > 1 else ""
        if city in GEORGIA_COUNTRY_CITIES:
            country = "Georgia"
        elif city in GEORGIA_STATE_CITIES:
            country, rest = "United States", parts
        else:
            return None                         # which Georgia?
    elif country is None:
        # No country: a state that names exactly one country, or nothing.
        homes = {c for c, table in REGION_ZONE.items() if _lookup(table, last)}
        if len(homes) != 1:
            return None
        country, rest = homes.pop(), parts
    if any(_countries_in(p) - {country} for p in rest):
        return None                             # two countries in one field
    if country not in MULTI_ZONE:
        return Place(country, None, COUNTRY_ZONE[country])
    table = REGION_ZONE.get(country, {})
    for part in reversed(rest[1:] if len(rest) > 1 else []):
        zone = _lookup(table, part)
        if zone:
            return Place(country, part, zone)
    cities = CITY_ZONE.get(country, {})
    for part in rest[:1]:
        zone = cities.get(part) or _lookup(table, part)
        if zone:
            return Place(country, None, zone)
    return Place(country, None, None)


def parse_place(text):
    """Place(country, region, zone) from a location, or None when it names
    no country it can be sure of. zone is None when the country is known and
    the zone is not (a multi-zone country with no state)."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return None
    text = re.sub(r"\((?:country|state)\)", " ", str(text), flags=re.I)
    segments = [s for s in re.split(r"[;/|\n]", text) if s.strip()]
    places = [_parse_one(s) for s in segments]
    if not places or any(p is None for p in places):
        return None
    if len({p.country for p in places}) > 1:
        return None                             # two homes, two countries
    zones = {p.zone for p in places}
    return places[0] if len(zones) == 1 else Place(places[0].country, None, None)


def utc_offset_hours(zone, day):
    """The zone's UTC offset in hours at local noon of `day` (a date)."""
    try:
        tz = ZoneInfo(zone)
    except (ZoneInfoNotFoundError, ValueError):
        return None
    noon = datetime.datetime(day.year, day.month, day.day, 12, tzinfo=tz)
    return noon.utcoffset().total_seconds() / 3600.0


def clock_hours(a, b):
    """Hours between two UTC offsets, the short way round the clock (0-12)."""
    gap = abs(a - b) % 24
    return min(gap, 24 - gap)


def load_profiles(path=PROFILES):
    if not Path(path).exists():
        return []
    with gzip.open(path, "rt") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def home_bases(profiles):
    """{normalised name: fighting_out_of} for profiles that hold one; a name
    two profiles share is left out."""
    seen = Counter(norm_name(p.get("fighter")) for p in profiles)
    return {norm_name(p.get("fighter")): p["fighting_out_of"] for p in profiles
            if p.get("fighting_out_of") and seen[norm_name(p.get("fighter"))] == 1}


class Homes:
    """A fighter's home Place on a day, from the names carried up to it."""

    def __init__(self, archive_fighters, profiles):
        self.fighters = archive_fighters
        self.bases = home_bases(profiles)
        self.owners = {}
        for cid, f in archive_fighters.items():
            for name, since in f["names"].items():
                key = norm_name(name)
                mine = self.owners.setdefault(key, {})
                mine[cid] = min(since, mine.get(cid, candidate_debut.NEVER))
        self._parsed = {}

    def _place(self, text):
        if text not in self._parsed:
            self._parsed[text] = parse_place(text)
        return self._parsed[text]

    def at(self, cid, day):
        """(Place or None, reason)."""
        f = self.fighters.get(cid)
        if f is None:
            return None, "not in archive"
        texts = set()
        for name, since in f["names"].items():
            if since > day:
                continue
            key = norm_name(name)
            if key not in self.bases:
                continue
            if any(o != cid and first <= day for o, first in self.owners[key].items()):
                return None, "refused: name shared"
            texts.add(self.bases[key])
        if not texts:
            return None, "no home base"
        places = {self._place(t) for t in texts}
        if None in places:
            return None, "home base not parsed"
        if len({p.country for p in places}) > 1:
            return None, "refused: two homes"
        place = places.pop() if len(places) == 1 else Place(
            next(iter(places)).country, None, None)
        return place, "known"


def build(archive, profiles=None):
    """(columns, report) on `archive`'s index."""
    profiles = load_profiles() if profiles is None else profiles
    found, ids = candidate_debut.fighters(archive)
    homes = Homes(found, profiles)
    days = [candidate_debut._day(d) for d in archive["date"]]
    cache = {}
    cols = {f"{c}_{k}": [] for c in "rb"
            for k in ("home", "home_known", "tz", "tz_known")}
    reasons = Counter()
    event_failures = Counter()
    for i, (day, location) in enumerate(zip(days, archive["location"].tolist())):
        if location not in cache:
            cache[location] = parse_place(location)
        event = cache[location]
        if event is None:
            event_failures["missing" if pd.isna(location) else "unparsed"] += 1
        elif event.zone is None:
            event_failures["no zone"] += 1
        when = datetime.date.fromordinal(day) if day is not None else None
        event_offset = (utc_offset_hours(event.zone, when)
                        if event is not None and event.zone and when else None)
        for c in "rb":
            home, why = (homes.at(ids[c][i], day) if ids[c][i] is not None
                         and day is not None else (None, "no id or date"))
            reasons[why] += 1
            known = home is not None and event is not None
            cols[f"{c}_home"].append(float(home.country == event.country)
                                     if known else np.nan)
            cols[f"{c}_home_known"].append(int(known))
            offset = (utc_offset_hours(home.zone, when)
                      if known and home.zone and when else None)
            tz_known = offset is not None and event_offset is not None
            cols[f"{c}_tz"].append(clock_hours(offset, event_offset)
                                   if tz_known else np.nan)
            cols[f"{c}_tz_known"].append(int(tz_known))
    frame = pd.DataFrame(cols, index=archive.index)
    both = (frame["r_home_known"] == 1) & (frame["b_home_known"] == 1)
    both_tz = (frame["r_tz_known"] == 1) & (frame["b_tz_known"] == 1)
    frame["home_diff"] = (frame["r_home"] - frame["b_home"]).where(both)
    frame["tz_diff"] = (frame["r_tz"] - frame["b_tz"]).where(both_tz)
    frame["home_known_both"] = both.astype(int)
    report = {"corner_fights": dict(reasons),
              "event_rows": len(archive),
              "event_parse_failures": dict(event_failures),
              "distinct_locations": int(archive["location"].nunique()),
              "distinct_locations_unparsed": sorted(
                  str(k) for k, v in cache.items() if v is None and pd.notna(k)),
              "profiles_with_home_base": len(home_bases(profiles))}
    return frame, report


def columns(archive, profiles=None):
    """The A6 columns on `archive`'s index (see the module docstring)."""
    return build(archive, profiles)[0]


def coverage(archive, frame, since=SINCE):
    """How many fights have a value. No outcome is read."""
    keep = (pd.to_datetime(archive["date"], errors="coerce") >= since).to_numpy()

    def share(column):
        return round(float((frame[column].to_numpy()[keep] == 1).mean()), 4)

    return {"since": since, "fights": int(keep.sum()),
            "red_home_known": share("r_home_known"),
            "blue_home_known": share("b_home_known"),
            "both_home_known": share("home_known_both"),
            "both_tz_known": round(float(((frame["r_tz_known"] == 1)
                                          & (frame["b_tz_known"] == 1))
                                         .to_numpy()[keep].mean()), 4)}


def profile_ceiling(archive, profiles=None, since=SINCE):
    """Share of fights since `since` whose two fighters both HAVE a profile,
    holding a home base or not - what a fixed harvest could reach at most."""
    profiles = load_profiles() if profiles is None else profiles
    names = {norm_name(p.get("fighter")) for p in profiles}
    keep = pd.to_datetime(archive["date"], errors="coerce") >= since
    both = (archive["r_name"].map(norm_name).isin(names)
            & archive["b_name"].map(norm_name).isin(names))
    return round(float(both[keep].mean()), 4)


def blocked_reason(archive=None, profiles=None, frame=None):
    """BLOCKED, measured again: None when at least MIN_BOTH_KNOWN of the
    fights since SINCE have both corners' home known, else a short reason."""
    archive = candidate_debut.read_archive() if archive is None else archive
    frame = columns(archive, profiles) if frame is None else frame
    share = coverage(archive, frame)["both_home_known"]
    if share >= MIN_BOTH_KNOWN:
        return None
    return (f"both corners' home known on {share:.2%} of fights since {SINCE}, "
            f"under the {MIN_BOTH_KNOWN:.0%} required")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--since", default=SINCE)
    args = parser.parse_args(argv)
    archive = candidate_debut.read_archive()
    profiles = load_profiles()
    frame, report = build(archive, profiles)
    print("  corner-fights")
    for key, value in sorted(report["corner_fights"].items()):
        print(f"    {key:<36}{value:>8}")
    print(f"  profiles holding a home base: {report['profiles_with_home_base']} "
          f"of {len(profiles)}")
    fails = report["event_parse_failures"]
    print(f"  event locations: {report['event_rows']} rows, "
          f"{report['distinct_locations']} distinct; failures {fails} "
          f"({sum(fails.values()) / report['event_rows']:.2%} of rows); "
          f"unparsed places: {report['distinct_locations_unparsed']}")
    cov = coverage(archive, frame, args.since)
    print(f"\n  coverage, fights since {cov.pop('since')}")
    for key, value in cov.items():
        print(f"    {key:<36}{value!s:>8}")
    print(f"    {'both have a profile (ceiling)':<36}"
          f"{profile_ceiling(archive, profiles, args.since)!s:>8}")
    print(f"\n  measured: {blocked_reason(archive, profiles, frame)}")
    print(f"  BLOCKED:  {BLOCKED}")
    print(f"  CAVEAT:   {CAVEAT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
