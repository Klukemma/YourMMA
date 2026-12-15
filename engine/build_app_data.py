"""Build the app's fighter and performance data, without running the model.

Split from the card export on purpose. The card needs the trained model and
takes twenty minutes; this needs only the dataset and the files CI already
commits, so it runs in seconds and can be regenerated whenever the data moves.

    python3 build_app_data.py [--out ../app/data]
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ENGINE = Path(__file__).resolve().parent
sys.path.insert(0, str(ENGINE))

import app_export as ax
import career_stats as cs
import matchup as mu

UFC_CSV = ENGINE / "data" / "UFC_with_mmr_rebuilt_dedup.csv"
HISTORY = ENGINE / "data" / "prediction_history.json"
EXPERIMENTS = ENGINE / "experiments"
DEFAULT_OUT = ENGINE.parent / "app" / "data"

# What the app needs per fighter: enough to search, compare and simulate.
# Deliberately not every column - this ships to a phone over mobile data.
EXPORTED_COLUMNS = (
    "cd_bouts", "cd_wins", "cd_losses", "cd_win_rate", "cd_minutes",
    "cd_slpm", "cd_str_acc", "cd_sapm", "cd_str_def",
    "cd_td_per15", "cd_td_acc", "cd_td_def", "cd_sub_per15", "cd_kd_per15",
    "cd_ctrl_share", "cd_opp_ctrl_share", "cd_opp_sub_per15",
    "cd_opp_kd_per15", "cd_opp_head_per15",
    "cd_ko_for_per15", "cd_ko_against_per15",
    "cd_sub_for_per15", "cd_sub_against_per15",
    "cd_sig_atmpted", "cd_opp_sig_atmpted", "cd_td_atmpted",
    "cd_opp_td_atmpted",
    "cd_head_share", "cd_body_share", "cd_leg_share",
    "cd_dist_share", "cd_clinch_share", "cd_ground_share",
)


def _read_csv(name):
    path = EXPERIMENTS / name
    if not path.exists():
        return []
    return pd.read_csv(path).to_dict("records")


def latest_names(df):
    """One display name per fighter id, taken from their most recent bout.

    Names change - a fighter drops a nickname, a scrape fixes a spelling - and
    the newest spelling is the one someone types into a phone.

    Read bout by bout in date order, both corners together. It used to read
    every red corner and then every blue one, so a fighter's last BLUE bout
    won even when a later red one existed: once sync_greco turned a
    provisional row to UFCStats' corners, Patricio Pitbull's latest bout
    moved to red and the app went back to his 2025 spelling, Patricio Freire.
    """
    names = {}
    pairs = df[[f"{c}_{k}" for c in cs.CORNERS for k in ("id", "name")]]
    for row in pairs.itertuples(index=False):
        for fighter_id, name in zip(row[0::2], row[1::2]):
            if isinstance(fighter_id, str) and isinstance(name, str):
                names[fighter_id] = name
    return names


def physical(df):
    """Height, reach and weight per fighter, from their latest bout.

    These are static attributes rather than accumulated ones, so they do not
    belong in career_stats - it emits what a career adds up to, and a body
    does not add up.
    """
    out = {}
    for corner in cs.CORNERS:
        columns = [f"{corner}_id", f"{corner}_height", f"{corner}_reach",
                   f"{corner}_weight"]
        if not all(c in df.columns for c in columns):
            continue
        for row in df[columns].itertuples(index=False):
            fighter_id = row[0]
            if fighter_id != fighter_id:
                continue
            out[fighter_id] = {"height_cm": row[1], "reach_cm": row[2],
                               "weight_kg": row[3]}
    return out


def placeholder_twins(df, ids):
    """Placeholder ids ('new_<hex>', 'unk_<name>') a sync wrote for a fighter
    the archive later holds under a real id that is exported too.

    Exported as they were, 27 fighters - two on this week's card among them -
    appeared twice in the search, and picking the placeholder showed a
    one-bout career. A placeholder with no real twin stays: it is the only
    record of that fighter. The placeholder's bout is not folded into the real
    career, because the engine's own career columns leave it out too.
    """
    import pending_rows
    canon = pending_rows._canon_ids(df)
    return {i for i in ids if canon.get(i, i) != i and canon.get(i) in ids}


def build(out_dir=DEFAULT_OUT):
    df = pd.read_csv(UFC_CSV, low_memory=False).sort_values("date")
    df = df.reset_index(drop=True)

    final = cs.final_stats(df)
    columns = [c for c in EXPORTED_COLUMNS if c in final.columns]
    fighters = ax.fighters_payload(final, columns)

    # Height, reach and weight ride along as three more columns, so the app
    # has one shape to read rather than two.
    body = physical(df)
    extra = ("height_cm", "reach_cm", "weight_kg")
    fighters["columns"] = list(fighters["columns"]) + list(extra)
    for row, fighter_id in zip(fighters["values"], fighters["ids"]):
        measurements = body.get(fighter_id, {})
        row.extend(ax._clean(measurements.get(key)) for key in extra)

    twins = placeholder_twins(df, set(fighters["ids"]))
    keep = [k for k, fighter_id in enumerate(fighters["ids"]) if fighter_id not in twins]
    fighters["ids"] = [fighters["ids"][k] for k in keep]
    fighters["values"] = [fighters["values"][k] for k in keep]
    names = {i: n for i, n in latest_names(df).items() if i not in twins}

    history = json.loads(HISTORY.read_text()) if HISTORY.exists() else {}
    rows, meta = strategies()
    performance = ax.performance_payload(
        history,
        auc_by_year=_read_csv("auc_by_year.csv"),
        backtest=_read_csv("historical_backtest.csv"),
        strategies=rows)
    performance["strategy_meta"] = meta
    performance["dataset_end"] = str(df["date"].max())[:10]
    performance["bouts"] = int(len(df))
    performance["parlay_profiles"] = parlay_profiles(history)

    written = ax.write_all(out_dir, {
        "fighters": fighters,
        "names": ax.names_payload(names),
        "performance": performance,
        "constants": ax.constants_payload(mu),
    })
    for path in written:
        print(f"  wrote {path} ({path.stat().st_size/1024:.0f} KB)")
    return written


# WHAT THESE USED TO BE. Three dicts of hand-typed numbers, transcribed from a
# backtest log. Re-running the backtest left the phone showing the old figures
# with nothing anywhere to say they had gone stale - a hand-copied result is
# the same defect as a hand-copied constant, one layer further out, and this
# file's whole job is not to overstate what is known.
#
# They are read from experiments/strategies.json now, which the backtest writes
# from the same objects it prints. If that file is missing the app shows no
# strategy table at all, rather than one that might be from any era.

DESCRIPTIONS = {
    "MODEL": "Bet every confident pick",
    "FADE (flagged only)": "Bet against the picks the second model flags as "
                           "likely wrong",
    "COMBINED": "Model picks, but bet against the ones the second model "
                "flags as likely wrong",
}


def strategies():
    """The confirm-period strategy results, or [] when none were computed."""
    path = EXPERIMENTS / "strategies.json"
    if not path.exists():
        return [], {}
    data = json.loads(path.read_text())
    out = []
    for row in data.get("strategies", []):
        label = row.get("label", "")
        out.append({
            "name": label,
            "description": DESCRIPTIONS.get(label, ""),
            "bets": row.get("bets"),
            "hit_rate": row.get("hit_rate"),
            "roi": row.get("roi"),
            "interval": [row.get("roi_low"), row.get("roi_high")],
        })
    meta = {
        "confirm_from": data.get("confirm_from"),
        "flag_quality": data.get("flag_quality"),
        "flagged": data.get("flagged"),
        "parlays": data.get("parlays", []),
        "measured": data.get("generated"),
    }
    return out, meta


def parlay_profiles(history):
    """The three parlay profiles on the Record tab: what the 3-year backtest
    measured (read from experiments/parlay_profiles.json - null when it has
    not been run, never a remembered figure) and what the logged tickets have
    returned since, as grade.py settled them.

    The old fixed-size parlays' caveat rides along: those parlays are no
    longer on the card, but what was measured about them still holds, and a
    caveat is never dropped."""
    measured = ax.load_parlay_profiles(EXPERIMENTS / "parlay_profiles.json")
    return {
        "backtest": ax.parlay_profiles_backtest(measured),
        "live": ax.parlay_profiles_live(history),
        "caveats": {"profiles": ax.parlay_profiles_caveat(measured),
                    "parlay": ax.parlay_caveat()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args()
    build(Path(args.out))


if __name__ == "__main__":
    main()
