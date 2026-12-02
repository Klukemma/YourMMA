"""Run Study C and write data/reports/polymarket_calibration.{json,md}."""
from __future__ import annotations

import json
from datetime import datetime, timezone

from .. import config
from ..sources import polymarket as pm
from . import calibration as cal
from .spec import SPEC


def _c(x, digits=2):
    """price units -> cents string"""
    return "n/a" if x is None or x != x else f"{x * 100:+.{digits}f}c"


def _latest_open_rows():
    d = config.POLY_DIR / "open"
    files = sorted(d.glob("*.jsonl.gz")) if d.exists() else []
    return list(pm.read_gz(files[-1])) if files else []


def run_calibration() -> int:
    markets = pm.load_markets()
    histories = pm.load_histories()
    if not markets or not histories:
        print("no Polymarket data yet: run `python -m butterfly fetch polymarket` first")
        return 1
    try:
        from ..sources.macro import load_fred
        dtb3 = load_fred("DTB3")
    except FileNotFoundError:
        dtb3 = None
        print("note: DTB3 not cached - carry treated as 0, which flatters favorites")
    df, excl = cal.observations(markets, histories, dtb3)
    res = {
        "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "spec": SPEC,
        "data": {"markets": len(markets), "events": len({m["event_id"] for m in markets}),
                 "histories": len(histories), "observations": int(len(df)),
                 "exclusions": excl, "coverage": pm.coverage(markets, histories)},
        "primary": cal.primary(df) if not df.empty else {"verdict": "INCONCLUSIVE", "reason": "no observations"},
        "exploratory": cal.exploratory(df),
        "dollars_on_200": cal.dollars_per_year(df),
        "dollars_on_200_at_2c": cal.dollars_per_year(df, half_spread=0.02),
        "spread_census": cal.spread_census(_latest_open_rows()),
        "carry_rate_missing": dtb3 is None,
    }
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.REPORTS_DIR / "polymarket_calibration.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    if not df.empty:
        df.to_csv(config.REPORTS_DIR / "polymarket_observations.csv", index=False)
    md = render(res)
    (config.REPORTS_DIR / "polymarket_calibration.md").write_text(md)
    print(md)
    return 0


def render(r: dict) -> str:
    p, ex, dol, sc = r["primary"], r["exploratory"], r["dollars_on_200"], r["spread_census"]
    L = ["# Polymarket calibration study (Study C)", "",
         f"Generated {r['generated']}. Spec v{r['spec']['version']} (pre-registered in `studies/spec.py`).", "",
         "**Question:** do favorites priced 0.80-0.97 pay more than they cost, once the spread and "
         "the interest the locked stake could have earned (carry) are paid?", "",
         f"## Verdict: **{p['verdict']}**", ""]
    if "discovery" in p:
        L += ["| period | events | week-clusters | mean net per share @1c | 90% CI (clustered) | min. detectable |",
              "|---|---:|---:|---:|---|---:|"]
        for k in ("discovery", "confirmation"):
            s = p[k]
            if s.get("n"):
                L.append(f"| {k} | {s['n']} | {s['clusters']} | {_c(s['mean'])} | "
                         f"{_c(s['ci90'][0])} to {_c(s['ci90'][1])} | {_c(s['mde'])} |")
            else:
                L.append(f"| {k} | 0 | 0 | n/a | n/a | n/a |")
        L += ["", f"Rule: {r['spec']['pass_rule']}; INCONCLUSIVE below "
              f"{r['spec']['min_confirmation_events']} confirmation events or "
              f"{r['spec']['min_confirmation_clusters']} clusters.", ""]
    if ex:
        L += ["## Where an apparent edge comes from", "",
              f"- Favorites' raw edge (payoff - price, no costs): **{_c(ex['apparent_edge_no_costs'])}** per share",
              f"- Interest the stake could have earned meanwhile (carry): {_c(ex['mean_carry'])}",
              f"- Break-even half-spread (raw edge minus carry): **{_c(ex['break_even_half_spread'])}**"]
        if ex.get("carry_share_of_apparent_edge") is not None:
            L.append(f"- Share of the raw edge that is just carry: {ex['carry_share_of_apparent_edge']:.0%}")
        if sc.get("n"):
            L += [f"- Real spreads today on in-band open markets: median half-spread "
                  f"**{_c(sc['median_half_spread'])}**, 75th pct {_c(sc['p75_half_spread'])}, "
                  f"{sc['share_at_or_below_1c']:.0%} at or below 1c (n={sc['n']})"]
        L += ["", "### Net per share by lead bucket and half-spread (exploratory)", "",
              "| bucket | n | h=0 | h=0.5c | h=1c | h=2c |", "|---|---:|---:|---:|---:|---:|"]
        for b, v in ex["by_bucket"].items():
            vals = " | ".join(_c(v[h]) for h in r["spec"]["half_spreads"])
            L.append(f"| {b} | {v['n']} | {vals} |")
        L += ["", "### Reliability (primary window): price paid vs how often the favorite won", "",
              "| price | n | mean price | won |", "|---|---:|---:|---:|"]
        for row in ex["reliability"]:
            L.append(f"| {row['price']} | {row['n']} | {row['mean_price']:.3f} | {row['won']:.3f} |")
        L += ["", "### Splits (exploratory, @1c)", ""]
        for group in ("by_side", "by_kind", "robustness"):
            for k, s in ex[group].items():
                if s.get("n"):
                    L.append(f"- {k}: n={s['n']}, mean {_c(s['mean'])}, 90% CI {_c(s['ci90'][0])} to {_c(s['ci90'][1])}")
    if dol:
        L += ["", "## What it would mean for $200", "",
              f"Cycling $200 through such bets in {dol['positions']} slices, average hold "
              f"{dol['mean_hold_days']:.0f} days ({dol['turns_per_year']:.1f} turns a year): expected "
              f"**${dol['expected_per_year']:+.0f}/yr**, standard deviation ${dol['sd_per_year']:.0f}/yr"
              + (f", chance of a losing year ~{dol['prob_losing_year_normal_approx']:.0%}" if dol.get("prob_losing_year_normal_approx") is not None else "")
              + ". Bets are assumed independent, which understates the risk. Not counted: USDC "
              "deposit/withdrawal costs and whether Polymarket is available to you in Panama.", ""]
        d2 = r.get("dollars_on_200_at_2c") or {}
        if d2:
            L += [f"That is at a 1c half-spread. At 2c, the median half-spread on open markets today: "
                  f"expected **${d2['expected_per_year']:+.0f}/yr**, standard deviation ${d2['sd_per_year']:.0f}/yr.", ""]
    d = r["data"]
    L += ["## Data", "",
          f"{d['events']} closed events / {d['markets']} markets under tags {', '.join(r['spec']['tags'])}; "
          f"{d['histories']} price histories; {d['observations']} observations.", "",
          "Exclusions: " + (", ".join(f"{k} {v}" for k, v in sorted(d["exclusions"].items())) or "none"), "",
          "History coverage by year the market ended: " + ", ".join(
              f"{y}: {v['markets']} markets, {v['share_with_points']:.0%} with prices" for y, v in d["coverage"].items()
              if v.get("share_with_points") is not None), ""]
    if r.get("carry_rate_missing"):
        L += ["**Carry rate missing (DTB3 not cached): favorites are flattered.**", ""]
    L += ["## Caveats", "",
          "- Historical prices are daily last/mid, not prices you could actually trade at; the half-spread "
          "columns and the open-market census stand in for that.",
          "- Lifetime volume is never used to pick markets (big volume follows surprises).",
          "- Topics were fixed in advance; sports and crypto price markets are out.",
          "- Markets with trading fees enabled were excluded (spec). Fees switched on for most markets ending "
          "from April 2026, so this measures the fee-free era; trading today also pays a taker fee on top of "
          "the spread.", ""]
    return "\n".join(L)
