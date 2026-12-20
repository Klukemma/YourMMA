"""Run Study A and write data/reports/study_a_lag.{json,md} plus the
per-day observations CSV."""
from __future__ import annotations

import json

from .. import config
from . import lag
from .spec_a import SPEC_A


def _p(x, digits=2):
    """fraction -> percent string"""
    return "n/a" if x is None or x != x else f"{x * 100:+.{digits}f}%"


def _line(name: str, s: dict) -> str:
    if not s or not s.get("n"):
        return f"| {name} | 0 | | | |"
    return (f"| {name} | {s['n']} | {s['clusters']} | {_p(s['mean'])} | "
            f"{_p(s['ci90'][0])} to {_p(s['ci90'][1])} |")


def render(r: dict) -> str:
    p = r["primary"]
    d = r["data"]
    c = SPEC_A["cost_per_side"]
    L = ["# Study A: do xStocks keep moving after a Polymarket odds jump?", "",
         f"Generated {r['generated']}. Spec v{r['spec_version']} (pre-registered in `studies/spec_a.py`).", "",
         "**Question:** when Polymarket odds on a Fed cut or on US-Iran escalation jump, does the related "
         "xStock (SPYx, QQQx, GLDx) keep moving the expected way over the next day, after a "
         f"{2 * c:.2%} round trip (Kraken Pro)?", "",
         f"## Verdict: **{p['verdict']}**", "",
         "| period | signal days | two-week clusters | mean net per trade | 90% CI (clustered) |",
         "|---|---:|---:|---:|---|",
         _line("discovery (to 2026-03-31)", p["discovery"]),
         _line("confirmation (after)", p["confirmation"]), ""]
    for k, ok in p["checks"].items():
        L.append(f"- {'yes' if ok else 'no'}: {k}")
    if not p["enough_data"]:
        L.append(f"- not enough confirmation data (need {SPEC_A['min_confirmation_days']} days and "
                 f"{SPEC_A['min_confirmation_clusters']} clusters)")
    f = r.get("forward")
    if f:
        L += ["", f"## Forward holdout (signal days from {f['from']}): **{f['verdict']}**", "",
              "Same rules, on days that did not exist when the result above was seen.", "",
              "| period | signal days | clusters | mean net | 90% CI |", "|---|---:|---:|---:|---|",
              _line("forward", f["stats"]), ""]
        if not f["enough_data"]:
            L.append(f"Needs {SPEC_A['min_confirmation_days']} signal days in {SPEC_A['min_confirmation_clusters']}+ "
                     "two-week blocks. With ~8% of days triggering that is roughly a year: re-run "
                     "`fetch studya` and `study lag` then.")
    L += ["", "## Baselines on the same days (confirmation unless noted)", "",
          "| strategy | days | clusters | mean net | 90% CI |", "|---|---:|---:|---:|---|",
          _line("signal (above)", p["confirmation"])]
    for name, b in r["baselines"].items():
        if "confirmation" in b:
            _ = L.append(_line(name.replace("_", " "), b["confirmation"]))
    ex = p["confirmation_excess_vs_long"]
    L += ["", f"Signal minus always-long, confirmation: mean {_p(ex.get('mean'))}, "
              f"90% lower bound {_p(ex.get('lower90'))}. "
              f"Without the best cluster: mean net {_p(p['confirmation_drop_best_cluster_mean'])}.",
          f"Signs learned from discovery: {json.dumps(r['baselines']['learned_signs']['signs'])}.", "",
          f"Does the map point the right way? On triggered days the signal and the asset's own move over "
          f"the same window agreed {_p(r['same_window_agreement']['share'], 0) if r['same_window_agreement']['share'] is not None else 'n/a'} "
          f"of the time (n={r['same_window_agreement']['n']}; 50% = no relation)."
          .replace("+", ""), "",
          "## Exploratory (not part of the verdict)", "",
          "| variant | disc. days | disc. mean | conf. days | conf. mean | conf. 90% CI |",
          "|---|---:|---:|---:|---:|---|"]
    for k, v in r["exploratory"].items():
        dd, cc = v["discovery"], v["confirmation"]
        L.append(f"| {k} | {dd.get('n', 0)} | {_p(dd.get('mean'))} | {cc.get('n', 0)} | {_p(cc.get('mean'))} | "
                 + (f"{_p(cc['ci90'][0])} to {_p(cc['ci90'][1])}" if cc.get("n") else "") + " |")
    L += ["", "## Data", "",
          f"{d['markets']} classified Polymarket markets ({', '.join(f'{k}: {v}' for k, v in d['by_family'].items())}), "
          f"{d['with_history']} with price history. Signal days {d['first_day']} to {d['last_day']} "
          f"({d['signal_days']}). Days with at least one eligible event: "
          + ", ".join(f"{k} {v}" for k, v in d["days_with_events"].items())
          + ". Kraken trades: " + ", ".join(f"{a}x {n:,}" for a, n in d["trades"].items()) + ".", "",
          "## How to read it", "",
          "- Each row is one signal day: the average, over the triggered assets, of direction x next-day "
          "return minus the round trip. Entry and exit are volume-weighted prices of actual Kraken trades "
          "an hour after the signal is known, never a stale candle close.",
          "- A down signal means sell what you hold and buy back the next day (spot xStocks can't be shorted).",
          "- Power: with ~30-40 confirmation days, only a gross next-day drift of ~0.6% a trade could pass. "
          "A FAIL rules out effects that size, not small ones.", ""]
    return "\n".join(L)


def run_lag() -> int:
    if not lag.load_markets():
        print("no Study A data yet: run `python -m butterfly fetch studya` first")
        return 1
    r = lag.run()
    obs = r.pop("_obs")
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.REPORTS_DIR / "study_a_lag.json").write_text(json.dumps(r, indent=1, default=str) + "\n")
    (config.REPORTS_DIR / "study_a_lag.md").write_text(render(r))
    obs.to_csv(config.REPORTS_DIR / "study_a_observations.csv", index=False)
    print(render(r))
    return 0
