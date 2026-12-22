"""A1-02's probe: is there a free source of past NFL OPENING lines?

The sandbox cannot reach either source, so this runs on GitHub's machines
(nfl.yml, mode probe-lines) and commits only a derived report - never the
raw files, whose terms of use it reads first:

    nfl/data/lines_probe/report.json

For each source: the answer's status, the terms text found on its page,
which seasons it covers, the share of each season's regular-season games
with an opening AND a closing moneyline, and how far its close sits from
nflverse's (both with the cut removed: the median gap, in points of
chance). A1-02's stop rule reads this: go on only if at least 90% of the
chosen seasons' games have both, and the median close gap is 1 point or
less.

    aussportsbetting.com  its NFL results-and-odds spreadsheet (decimal odds:
                          open, min, max, close), read in memory
    ESPN core odds API    per game (nflverse's `espn` id): the providers'
                          open / close moneylines, on a sample of games per
                          season (SAMPLE), so the probe stays small
"""
import io
import json
import re
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ENGINE = Path(__file__).resolve().parent
sys.path.insert(0, str(ENGINE))
import nfl_odds as no  # noqa: E402

OUT = ENGINE.parent / "data" / "lines_probe" / "report.json"
GAMES = ENGINE.parent / "data" / "games.csv.gz"
UA = {"User-Agent": "lines-probe/1.0"}
ASB_PAGE = "https://www.aussportsbetting.com/data/historical-nfl-results-and-odds-data/"
ESPN_ODDS = ("https://sports.core.api.espn.com/v2/sports/football/leagues/nfl/events/{e}"
             "/competitions/{e}/odds")
SAMPLE = 6                      # ESPN games per season
SEASONS = range(2006, 2026)
TERMS_WORDS = ("terms", "disclaimer", "personal use", "commercial", "permission", "copyright", "free to")
# Names the spreadsheet may use that nfl_odds' table (today's names) lacks.
OLD_NAMES = {"St. Louis Rams": "LA", "San Diego Chargers": "LAC", "Oakland Raiders": "LV",
             "Washington Redskins": "WAS", "Washington Football Team": "WAS", "Washington": "WAS"}


def get(url):
    req = urllib.request.Request(url, headers=UA)
    try:
        with urllib.request.urlopen(req, timeout=90) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()[:400]
    except Exception as e:                               # noqa: BLE001 - a probe reports, never stops
        return repr(e)[:200], b""


def novig_decimal(home, away):
    """The home side's chance from two decimal prices, cut removed."""
    if not home or not away or home <= 1 or away <= 1:
        return None
    h, a = 1 / home, 1 / away
    return h / (h + a)


def novig_american(home, away):
    try:
        return no._no_vig(float(home), float(away))
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def code(name):
    name = str(name or "").strip()
    return no.NAME_TO_CODE.get(name) or OLD_NAMES.get(name)


def terms_text(html):
    """The sentences on a page that speak about its terms of use."""
    text = re.sub(r"<[^>]+>", " ", html)
    text = re.sub(r"\s+", " ", text)
    out = []
    for m in re.finditer(r"[^.!?]*(?:%s)[^.!?]*[.!?]" % "|".join(re.escape(w) for w in TERMS_WORDS), text, re.I):
        s = m.group(0).strip()
        if 20 < len(s) < 600 and s not in out:
            out.append(s)
    return out[:20]


def nflverse():
    g = pd.read_csv(GAMES, low_memory=False)
    g = g[(g["game_type"] == "REG") & g["season"].isin(list(SEASONS))].copy()
    g["close_nflverse"] = [novig_american(h, a) for h, a in zip(g["home_moneyline"], g["away_moneyline"])]
    return g


def clean(x):
    """The report as valid JSON: a missing number (NaN) is null, never NaN."""
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, float) and x != x:
        return None
    return x


def read_sheet(body):
    """The spreadsheet's table: the row holding "Date" is the header."""
    raw = pd.read_excel(io.BytesIO(body), header=None)
    head = next(i for i in range(min(10, len(raw))) if any(str(v).strip() == "Date" for v in raw.iloc[i]))
    t = raw.iloc[head + 1:].copy()
    t.columns = [str(c).strip() for c in raw.iloc[head]]
    return t


def col(t, *words):
    """The first column whose name holds every word (case-insensitive)."""
    for c in t.columns:
        if all(w.lower() in c.lower() for w in words):
            return c
    return None


def probe_asb(games, report):
    entry = report.setdefault("aussportsbetting", {})
    status, body = get(ASB_PAGE)
    entry["page_status"] = status
    if status != 200:
        entry["page_body"] = body[:300].decode("utf-8", "replace")
        return
    html = body.decode("utf-8", "replace")
    entry["terms"] = terms_text(html)
    links = sorted(set(re.findall(r'href="([^"]+\.xlsx?)"', html, re.I)))
    entry["sheet_links"] = links
    link = next((l for l in links if "nfl" in l.lower()), None)
    if not link:
        return
    if link.startswith("/"):
        link = "https://www.aussportsbetting.com" + link
    status, body = get(link)
    entry["sheet_status"], entry["sheet_bytes"] = status, len(body)
    if status != 200:
        return
    t = read_sheet(body)
    entry["columns"] = list(t.columns)
    c = {k: col(t, *w) for k, w in {"date": ("date",), "home": ("home", "team"), "away": ("away", "team"),
                                     "ho": ("home", "odds", "open"), "hc": ("home", "odds", "close"),
                                     "ao": ("away", "odds", "open"), "ac": ("away", "odds", "close"),
                                     "playoff": ("playoff",)}.items()}
    entry["columns_used"] = c
    if not all(c[k] for k in ("date", "home", "away", "ho", "hc", "ao", "ac")):
        entry["stop"] = "the sheet has no opening and closing moneyline columns"
        return
    t["date"] = pd.to_datetime(t[c["date"]], errors="coerce")
    t["home_code"], t["away_code"] = t[c["home"]].map(code), t[c["away"]].map(code)
    entry["unknown_names"] = sorted({str(n) for n, k in zip(pd.concat([t[c["home"]], t[c["away"]]]),
                                                            pd.concat([t["home_code"], t["away_code"]])) if not k})[:20]
    num = lambda s: pd.to_numeric(s, errors="coerce")  # noqa: E731
    t["open"] = [novig_decimal(h, a) for h, a in zip(num(t[c["ho"]]), num(t[c["ao"]]))]
    t["close"] = [novig_decimal(h, a) for h, a in zip(num(t[c["hc"]]), num(t[c["ac"]]))]
    g = games.copy()
    g["gameday"] = pd.to_datetime(g["gameday"])
    m = g.merge(t[["date", "home_code", "away_code", "open", "close"]], how="left",
                left_on=["gameday", "home_team", "away_team"], right_on=["date", "home_code", "away_code"])
    # A game dated a day apart (time zones) is matched on the day before or after too.
    for shift in (-1, 1):
        miss = m["close"].isna()
        alt = g[miss.values].copy()
        alt["gameday"] = alt["gameday"] + pd.Timedelta(days=shift)
        alt = alt.merge(t[["date", "home_code", "away_code", "open", "close"]], how="left",
                        left_on=["gameday", "home_team", "away_team"], right_on=["date", "home_code", "away_code"])
        m.loc[miss.values, ["open", "close"]] = alt[["open", "close"]].to_numpy()
    entry["by_season"] = season_table(m)


def season_table(m):
    out = {}
    for s, x in m.groupby("season"):
        both = x["open"].notna() & x["close"].notna()
        gap = (x["close"] - x["close_nflverse"]).abs().dropna()
        out[str(int(s))] = {"games": int(len(x)), "open_and_close": int(both.sum()),
                            "share": round(float(both.mean()), 4),
                            "close_gap_median": None if gap.empty else round(float(gap.median()), 4),
                            "close_gap_n": int(len(gap))}
    return out


def probe_espn(games, report):
    entry = report.setdefault("espn", {"sample_per_season": SAMPLE, "games": []})
    rows = []
    for s in SEASONS:
        pick = games[(games["season"] == s) & games["espn"].notna()].sort_values("game_id").head(SAMPLE)
        for g in pick.itertuples(index=False):
            e = str(int(g.espn))
            status, body = get(ESPN_ODDS.format(e=e))
            row = {"season": int(s), "game_id": g.game_id, "status": status, "providers": [],
                   "open": None, "close": None, "close_nflverse": g.close_nflverse}
            if status == 200:
                try:
                    items = json.loads(body).get("items") or []
                except ValueError:
                    items = []
                for it in items:
                    prov = (it.get("provider") or {}).get("name")
                    h, a = it.get("homeTeamOdds") or {}, it.get("awayTeamOdds") or {}
                    o = novig_american(((h.get("open") or {}).get("moneyLine") or {}).get("american"),
                                       ((a.get("open") or {}).get("moneyLine") or {}).get("american"))
                    c = novig_american(((h.get("close") or {}).get("moneyLine") or {}).get("american"),
                                       ((a.get("close") or {}).get("moneyLine") or {}).get("american"))
                    row["providers"].append({"name": prov, "open": o, "close": c,
                                             "keys": sorted(h.keys())[:12]})
                    if row["open"] is None and o is not None and c is not None:
                        row["open"], row["close"] = o, c
            rows.append(row)
            print(f"  espn {g.game_id:<18} {status} providers {len(row['providers'])}", flush=True)
    entry["games"] = rows
    m = pd.DataFrame(rows)
    entry["by_season"] = season_table(m) if len(m) else {}


def main():
    games = nflverse()
    report = {"generated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
              "stop_rule": "at least 90% of the chosen seasons' games with an open and a close moneyline, and a "
                           "median close gap to nflverse of 0.01 or less",
              "raw_files_kept": False}
    for name, fn in (("aussportsbetting", probe_asb), ("espn", probe_espn)):
        try:
            fn(games, report)
        except Exception as e:                           # noqa: BLE001 - a probe reports, never stops
            report.setdefault(name, {})["error"] = repr(e)[:300]
        print(f"{name}: {json.dumps(report.get(name, {}))[:400]}", flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(clean(report), indent=1, default=str, allow_nan=False) + "\n")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
