"""What the gap between the model and the market has been worth.

The card shows the model's own chance beside the market's, and their
difference - the edge - reads like betting value. This measures what it has
been, so the app can say so beside it with figures read from this file
rather than typed into a sentence.

    python engine/experiments/edge_side.py

THE FIGHTS. The walk-forward model of experiments/model_compare.py (the
shipped, symmetric recipe: each year's models fitted on earlier fights only,
cached in model_compare_baseline_symmetric.csv), on its decision set (models
fitted on DECISION_MIN_TRAIN_ROWS fights or more: 2018 onward), on every
fight odds.csv prices - the closing line, de-vigged by market_blend.devig,
matched exactly as model_compare matches it. A fight where the two agree to
the last digit has no side and is left out.

WHAT IS MEASURED.
  model_above_market  the side of each fight the model rated above the
                      market: how often it won, the model's mean chance for
                      it and the market's, and won-minus-model and
                      won-minus-market with 95% intervals.
  against_favourite   fights where the model's pick (its chance 50%+) is
                      the market's underdog: how often that pick won.
Intervals resample whole events and, separately, fighters (model_compare's
two bootstraps, 4,000 draws each); the wider is the one written, as every
interval in model_compare is.

Nothing here moves a prediction. It is a description of the past for the
label beside the edge, and it is re-run by hand when the walk-forward cache
or odds.csv changes.
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ENGINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENGINE))

from experiments import model_compare as mc  # noqa: E402

BASELINE = Path(__file__).with_name("model_compare_baseline_symmetric.csv")
OUT = Path(__file__).with_suffix(".json")
ALPHA = 0.05


def _interval(values, frame):
    """The wider of the event- and fighter-resampled 95% intervals of the
    mean of `values`, as model_compare reports every interval."""
    by_event = mc.bootstrap_interval(values, frame["event"].to_numpy(), ALPHA)
    by_fighter = mc.bootstrap_interval_fighters(
        values, frame["red_norm"].to_numpy(), frame["blue_norm"].to_numpy(), ALPHA)
    widths = [(hi - lo, (lo, hi)) for lo, hi in (by_event, by_fighter)
              if np.isfinite(lo) and np.isfinite(hi)]
    if not widths:
        return None, None
    lo, hi = max(widths, key=lambda w: w[0])[1]
    return float(lo), float(hi)


def measure(frame):
    """The measurement over `frame`: walk-forward rows with p_model (the red
    corner's model chance), p_market (the red corner's de-vigged closing
    chance, NaN when unpriced), y (1 when red won), event, date, red_norm,
    blue_norm and train_rows. Returns the dict written to edge_side.json,
    without its `generated` stamp."""
    priced = frame[mc.decision_set(frame) & frame["p_market"].notna()]
    rows = priced[priced["p_model"] != priced["p_market"]]
    red = (rows["p_model"] > rows["p_market"]).to_numpy()
    y = rows["y"].to_numpy(float)
    won = np.where(red, y, 1 - y)
    model = np.where(red, rows["p_model"], 1 - rows["p_model"])
    market = np.where(red, rows["p_market"], 1 - rows["p_market"])
    out = {
        "fights": int(len(rows)),
        "events": int(rows["event"].nunique()),
        "first": str(pd.to_datetime(rows["date"]).min().date()) if len(rows) else None,
        "last": str(pd.to_datetime(rows["date"]).max().date()) if len(rows) else None,
        "tied": int(len(priced) - len(rows)),
        "model_above_market": None,
        "against_favourite": None,
    }
    if not len(rows):
        return out
    block = {"fights": int(len(rows)), "won": float(won.mean()),
             "model": float(model.mean()), "market": float(market.mean())}
    for name, mine in (("vs_model", model), ("vs_market", market)):
        lo, hi = _interval(won - mine, rows)
        block[name] = {"mean": float((won - mine).mean()), "low": lo, "high": hi}
    out["model_above_market"] = block

    picks_red = (rows["p_model"] >= 0.5).to_numpy()
    favourite_red = (rows["p_market"] >= 0.5).to_numpy()
    against = picks_red != favourite_red
    pick_won = np.where(picks_red, y, 1 - y)[against]
    out["against_favourite"] = {"fights": int(against.sum()),
                                "won": float(pick_won.mean()) if against.any() else None}
    return out


def main():
    frame = pd.read_csv(BASELINE)
    frame["p_market"] = mc.market_probabilities(frame, mc.load_prices())
    result = measure(frame)
    result.update({
        "generated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": ("walk-forward model (experiments/model_compare_baseline_symmetric.csv) "
                   "against the closing line (data/odds.csv), margin removed"),
        "set": (f"decision set: each year's models fitted on "
                f"{mc.DECISION_MIN_TRAIN_ROWS:,}+ fights"),
        "interval": (f"{1 - ALPHA:.0%}, the wider of resampling whole events and "
                     f"resampling fighters, {mc.DRAWS:,} draws each"),
    })
    OUT.write_text(json.dumps(result, indent=1, sort_keys=True, allow_nan=False) + "\n")
    above = result["model_above_market"] or {}
    print(f"{result['fights']:,} priced fights, {result['first']} to {result['last']}")
    if above:
        print(f"  side the model rated above the market: won {above['won']:.3f}, "
              f"model {above['model']:.3f}, market {above['market']:.3f}")
        for name in ("vs_model", "vs_market"):
            r = above[name]
            print(f"    won minus {name[3:]}: {r['mean']:+.4f} [{r['low']:+.4f}, {r['high']:+.4f}]")
    against = result["against_favourite"] or {}
    if against.get("fights"):
        print(f"  model pick against the market favourite: {against['fights']} fights, "
              f"won {against['won']:.3f}")
    print(f"written to {OUT}")


if __name__ == "__main__":
    main()
