"""Candidate feature groups A1-A4 for experiments/candidate_features.py.

Nothing here is a production feature. feature_frame.build does not read this
module, predict_card does not import it, and the 126 shipped winner features
are untouched. It exists so the pre-registered test can add each group to the
shipped feature set and measure it; a group that passes still needs its own
change (live row, tests, README) before it reaches a card.

Every column is POINT IN TIME: a row reads only bouts dated STRICTLY BEFORE
its own date, in either corner, keyed by fighter id (career_stats' key), so
bouts on the same card are mutually blind. tests/test_candidate_features_build
proves it by hiding every bout on or after a fight's date and checking that
the fight's columns do not move.

A MISSING VALUE IS NOT ZERO. A rate with no evidence is NaN, never 0: a
debutant has no opponent-adjusted output, and a fighter who was never knocked
out has no "days since the last KO loss". Counts that are true zeros (UFC
bouts in the last 24 months) are 0. The model matrix turns NaN into 0 only
next to a known flag (feature_spec's rule), and that happens in matrix(), not
in columns().

    cols = columns(archive)            # r_/b_ columns aligned to archive rows
    X    = matrix(cols, is_5rnd)       # the candidate features, NaN kept
    X_sw = matrix(exchange(cols), is_5rnd)   # the same fights, corners swapped

The groups (definitions registered in experiments/candidate_features.py):

  A1 opponent-adjusted output. For each prior bout j of fighter F against
     opponent O_j, the expected count is O_j's league rate times the bout's
     minutes, where O_j's league rate comes from O_j's bouts dated before the
     fight being predicted, EXCLUDING every bout O_j had against F ("the rest
     of the league"), and needs at least MIN_OPP_BOUTS such bouts. F's value
     is (sum of observed - sum of expected) / sum of minutes over the prior
     bouts that qualify:
       a1_adj_slpm   significant strikes landed per minute above what F's
                     opponents allowed (O's absorbed per minute)
       a1_adj_sapm   significant strikes absorbed per minute above what F's
                     opponents landed (O's landed per minute); lower is better
       a1_adj_td15   takedowns landed per 15 minutes above what F's
                     opponents allowed (O's takedowns conceded per 15)
  A2 recent damage, UFC bouts only, NaN for a fighter with no prior UFC bout:
       a2_ko_losses_18m     KO/TKO losses dated in [d - 18 months, d)
       a2_kd_suffered_18m   knockdowns suffered in those bouts (NaN if any of
                            them lacks the opponent's knockdown count)
       a2_days_since_ko_loss  days from the last KO/TKO loss to d; NaN when
                            there is none (a2_ko_loss_known says which)
  A3 activity: a3_ufc_bouts_24m, archive bouts dated in [d - 24 months, d),
     any result. A true count, 0 for a debutant.
  A4 late-round output held, from data/ufc_rounds.csv.gz: over prior bouts
     that reached round 3 and carry every round fought,
       a4_late_ratio = (late landed / late minutes) / (early landed / 10)
     where early is rounds 1-2 (ten minutes) and late is rounds 3 to the
     last, the last round counted to the finish. Clipped to
     [0, LATE_RATIO_CLIP]. NaN without a qualifying bout or with no early
     strike landed.
"""

from bisect import bisect_left
from pathlib import Path

import numpy as np
import pandas as pd

ENGINE = Path(__file__).resolve().parent
ROUNDS_CSV = ENGINE / "data" / "ufc_rounds.csv.gz"

CORNERS = ("r", "b")
ROUND_SECONDS = 300.0
RECENT_MONTHS = 18
ACTIVITY_MONTHS = 24
MIN_OPP_BOUTS = 2
LATE_RATIO_CLIP = 3.0

# Per-corner columns columns() emits, without the r_/b_ prefix.
A1_COLUMNS = ("a1_adj_slpm", "a1_adj_sapm", "a1_adj_td15")
A2_COLUMNS = ("a2_ko_losses_18m", "a2_kd_suffered_18m", "a2_days_since_ko_loss",
              "a2_ko_loss_known")
A3_COLUMNS = ("a3_ufc_bouts_24m",)
A4_COLUMNS = ("a4_late_ratio", "a4_late_bouts")
CORNER_COLUMNS = A1_COLUMNS + A2_COLUMNS + A3_COLUMNS + A4_COLUMNS

# The model features of each group, as matrix() emits them.
GROUP_FEATURES = {
    "A1": ["a1_adj_slpm_diff", "a1_adj_slpm_known",
           "a1_adj_sapm_diff", "a1_adj_sapm_known",
           "a1_adj_td15_diff", "a1_adj_td15_known"],
    "A2": ["a2_ko_losses_18m_diff", "a2_ko_losses_18m_known",
           "a2_kd_suffered_18m_diff", "a2_kd_suffered_18m_known",
           "r_a2_days_since_ko_loss", "b_a2_days_since_ko_loss",
           "r_a2_ko_loss_known", "b_a2_ko_loss_known"],
    "A3": ["a3_ufc_bouts_24m_diff", "a3_ufc_bouts_24m_level"],
    "A4": ["a4_late_ratio_diff", "a4_late_ratio_known", "a4_late_ratio_diff_x5rnd"],
}


# --------------------------------------------------------------------------
# per-bout facts
# --------------------------------------------------------------------------

def elapsed_seconds(archive):
    """career_stats.fight_elapsed_seconds: match_time_sec is the clock in the
    final round on most rows and the cumulative time on the rest."""
    import career_stats
    return career_stats.fight_elapsed_seconds(archive)


def final_round_seconds(archive):
    """Seconds fought in the last round: match_time_sec when it is the
    round clock (<= 300), its excess over the completed rounds otherwise."""
    match_time = pd.to_numeric(archive["match_time_sec"], errors="coerce")
    finish_round = pd.to_numeric(archive["finish_round"], errors="coerce")
    cumulative = match_time > ROUND_SECONDS
    return match_time.where(~cumulative, match_time - (finish_round - 1.0) * ROUND_SECONDS)


def _num(archive, col):
    return pd.to_numeric(archive[col], errors="coerce").to_numpy(float)


def appearances(archive):
    """One row per (bout, corner): who, whom, when and what happened to them.

    `row` is the archive's positional row; `minutes` the repaired duration
    (NaN when unusable)."""
    dates = pd.to_datetime(archive["date"], errors="coerce")
    if dates.isna().any():
        raise ValueError(f"{int(dates.isna().sum())} archive rows have no date")
    minutes = elapsed_seconds(archive).to_numpy(float) / 60.0
    minutes = np.where(np.isfinite(minutes) & (minutes > 0), minutes, np.nan)
    method = archive["method"].fillna("").astype(str).str.upper()
    by_ko = method.str.startswith(("KO", "TKO")).to_numpy()
    winner = archive["winner_id"].to_numpy(dtype=object)
    parts = []
    n = len(archive)
    for corner, other in (("r", "b"), ("b", "r")):
        fid = archive[f"{corner}_id"].to_numpy(dtype=object)
        oid = archive[f"{other}_id"].to_numpy(dtype=object)
        lost = (winner == oid)
        parts.append(pd.DataFrame({
            "row": np.arange(n), "corner": corner, "fid": fid, "oid": oid,
            "date": dates.to_numpy(), "minutes": minutes,
            "landed": _num(archive, f"{corner}_sig_str_landed"),
            "absorbed": _num(archive, f"{other}_sig_str_landed"),
            "td": _num(archive, f"{corner}_td_landed"),
            "td_conceded": _num(archive, f"{other}_td_landed"),
            "kd_suffered": _num(archive, f"{other}_kd"),
            "ko_loss": (lost & by_ko).astype(float),
        }))
    return pd.concat(parts, ignore_index=True)


def round_splits(archive, rounds):
    """Per (archive row, corner): early landed (rounds 1-2), late landed
    (rounds 3+), late seconds, and whether the bout qualifies for A4.

    A bout qualifies when it reached round 3 (finish_round >= 3), the rounds
    file holds every round from 1 to finish_round for it, its per-round
    significant strikes sum to the archive's sig_str_landed for BOTH corners
    (the orientation check, which needs no fighter id), and its last round
    has a positive duration."""
    n = len(archive)
    out = {c: {"early": np.full(n, np.nan), "late": np.full(n, np.nan),
               "late_sec": np.full(n, np.nan)} for c in CORNERS}
    qualifies = np.zeros(n, dtype=bool)
    if rounds is None or not len(rounds):
        return out, qualifies
    finish = pd.to_numeric(archive["finish_round"], errors="coerce").to_numpy(float)
    last_sec = final_round_seconds(archive).to_numpy(float)
    pos = pd.Series(np.arange(n), index=archive["fight_id"].astype(str).to_numpy())
    if not pos.index.is_unique:
        raise ValueError("archive fight_id is not unique; rounds cannot be joined")
    r = rounds[["fight_id", "round_no", "r_sig_landed", "b_sig_landed"]].copy()
    r["fight_id"] = r["fight_id"].astype(str)
    r = r[r["fight_id"].isin(pos.index)]
    r["row"] = pos.loc[r["fight_id"]].to_numpy()
    r["round_no"] = pd.to_numeric(r["round_no"], errors="coerce")
    for c in CORNERS:
        r[f"{c}_sig_landed"] = pd.to_numeric(r[f"{c}_sig_landed"], errors="coerce")
    g = r.groupby("row")
    total = g[["r_sig_landed", "b_sig_landed"]].sum(min_count=1)
    count = g["round_no"].nunique()
    top = g["round_no"].max()
    bottom = g["round_no"].min()
    early = r[r["round_no"] <= 2].groupby("row")[["r_sig_landed", "b_sig_landed"]].sum()
    late = r[r["round_no"] >= 3].groupby("row")[["r_sig_landed", "b_sig_landed"]].sum()
    rows = total.index.to_numpy()
    fin = finish[rows]
    ok = ((fin >= 3) & (count.loc[rows].to_numpy() == fin) & (top.loc[rows].to_numpy() == fin)
          & (bottom.loc[rows].to_numpy() == 1)
          & np.isfinite(last_sec[rows]) & (last_sec[rows] > 0))
    for c in CORNERS:
        ok &= total[f"{c}_sig_landed"].to_numpy() == _num(archive, f"{c}_sig_str_landed")[rows]
    rows = rows[ok]
    qualifies[rows] = True
    late_sec = (finish[rows] - 3.0) * ROUND_SECONDS + last_sec[rows]
    for c in CORNERS:
        out[c]["early"][rows] = early.reindex(rows)[f"{c}_sig_landed"].fillna(0).to_numpy()
        out[c]["late"][rows] = late.reindex(rows)[f"{c}_sig_landed"].fillna(0).to_numpy()
        out[c]["late_sec"][rows] = late_sec
    return out, qualifies


def load_rounds(path=ROUNDS_CSV):
    return pd.read_csv(path, low_memory=False)


# --------------------------------------------------------------------------
# the columns
# --------------------------------------------------------------------------

# A1: (fighter-side value, opponent-side league rate, scale)
_A1 = (("a1_adj_slpm", "landed", "absorbed", 1.0),
       ("a1_adj_sapm", "absorbed", "landed", 1.0),
       ("a1_adj_td15", "td", "td_conceded", 15.0))


def _prefix(values, present):
    """Cumulative sums with a leading 0, of values where present."""
    return np.concatenate([[0.0], np.cumsum(np.where(present, values, 0.0))])


def columns(archive, rounds="default"):
    """The A1-A4 per-corner columns, a DataFrame on archive.index.

    `rounds` is the per-round table (data/ufc_rounds.csv.gz by default, None
    for none); it is joined to the archive's rows by fight_id, so a bout
    missing from `archive` contributes nothing whatever the rounds file
    holds."""
    index = archive.index
    archive = archive.copy().reset_index(drop=True)
    if isinstance(rounds, str) and rounds == "default":
        rounds = load_rounds()
    n = len(archive)
    app = appearances(archive)
    splits, qualifies = round_splits(archive, rounds)
    app["early"] = np.nan
    app["late"] = np.nan
    app["late_sec"] = np.nan
    for c in CORNERS:
        m = (app["corner"] == c).to_numpy()
        rows = app.loc[m, "row"].to_numpy()
        app.loc[m, "early"] = splits[c]["early"][rows]
        app.loc[m, "late"] = splits[c]["late"][rows]
        app.loc[m, "late_sec"] = splits[c]["late_sec"][rows]
    app["a4_ok"] = qualifies[app["row"].to_numpy()]

    app = app.sort_values(["fid", "date"], kind="stable").reset_index(drop=True)
    when = app["date"].to_numpy("datetime64[ns]")
    fid = app["fid"].to_numpy(dtype=object)
    oid = app["oid"].to_numpy(dtype=object)
    minutes = app["minutes"].to_numpy(float)

    # Per fighter: the slice of `app` holding their appearances, date-sorted.
    starts = {}
    bounds = np.flatnonzero(np.r_[True, fid[1:] != fid[:-1], True])
    for a, b in zip(bounds[:-1], bounds[1:]):
        starts[fid[a]] = (a, b)

    # Opponent league rates: per fighter, prefix sums of each side's
    # numerator, minutes and bout count over bouts where both are present.
    stat_cols = {"landed", "absorbed", "td", "td_conceded"}
    pre = {}
    for s in stat_cols:
        v = app[s].to_numpy(float)
        ok = np.isfinite(v) & np.isfinite(minutes)
        pre[s] = (v, ok, _prefix(v, ok), _prefix(minutes, ok), _prefix(np.ones(len(v)), ok))
    # Bouts between a pair, for "excluding every bout against F".
    pair = {}
    for k in range(len(app)):
        pair.setdefault((fid[k], oid[k]), []).append(k)

    def league_rate(o, f, d, stat):
        """O's rate of `stat` per minute over O's bouts before d, excluding
        every bout against f; (rate, bouts) or (nan, 0)."""
        span = starts.get(o)
        if span is None:
            return np.nan, 0
        a, b = span
        stop = a + bisect_left(when[a:b], d)
        v, ok, cv, cm, cn = pre[stat]
        num = cv[stop] - cv[a]
        mins = cm[stop] - cm[a]
        cnt = cn[stop] - cn[a]
        for k in pair.get((o, f), ()):
            if when[k] < d and ok[k]:
                num -= v[k]
                mins -= minutes[k]
                cnt -= 1
        if cnt < MIN_OPP_BOUTS or mins <= 0:
            return np.nan, int(cnt)
        return num / mins, int(cnt)

    ko = app["ko_loss"].to_numpy(float)
    kd = app["kd_suffered"].to_numpy(float)
    ko_prefix = _prefix(ko, np.ones(len(ko), bool))
    kd_prefix = _prefix(kd, np.isfinite(kd))
    kd_missing = _prefix(np.ones(len(kd)), ~np.isfinite(kd))
    early = app["early"].to_numpy(float)
    late = app["late"].to_numpy(float)
    late_sec = app["late_sec"].to_numpy(float)
    a4_ok = app["a4_ok"].to_numpy(bool)
    a4_early = _prefix(early, a4_ok)
    a4_late = _prefix(late, a4_ok)
    a4_late_min = _prefix(late_sec / 60.0, a4_ok)
    a4_n = _prefix(np.ones(len(early)), a4_ok)
    ko_dates = np.where(ko > 0, when, np.datetime64("NaT", "ns"))

    res = {name: np.full(len(app), np.nan) for name in CORNER_COLUMNS}
    recent = (pd.DatetimeIndex(when) - pd.DateOffset(months=RECENT_MONTHS)).to_numpy("datetime64[ns]")
    active = (pd.DatetimeIndex(when) - pd.DateOffset(months=ACTIVITY_MONTHS)).to_numpy("datetime64[ns]")

    for f, (a, b) in starts.items():
        dates_f = when[a:b]
        for k in range(a, b):
            d = when[k]
            first = a + bisect_left(dates_f, d)      # prior bouts: a .. first-1
            # ---- A3: a true count, 0 for a debutant
            lo24 = a + bisect_left(dates_f, active[k])
            res["a3_ufc_bouts_24m"][k] = first - min(lo24, first)
            if first == a:
                continue                              # no prior UFC bout
            # ---- A2
            lo18 = min(a + bisect_left(dates_f, recent[k]), first)
            res["a2_ko_losses_18m"][k] = ko_prefix[first] - ko_prefix[lo18]
            res["a2_kd_suffered_18m"][k] = (
                np.nan if kd_missing[first] - kd_missing[lo18] > 0
                else kd_prefix[first] - kd_prefix[lo18])
            last_ko = ko_dates[a:first]
            last_ko = last_ko[~np.isnat(last_ko)]
            res["a2_ko_loss_known"][k] = float(len(last_ko) > 0)
            if len(last_ko):
                res["a2_days_since_ko_loss"][k] = (d - last_ko.max()) / np.timedelta64(1, "D")
            # ---- A4
            n4 = a4_n[first] - a4_n[a]
            res["a4_late_bouts"][k] = n4
            e = a4_early[first] - a4_early[a]
            lm = a4_late_min[first] - a4_late_min[a]
            if n4 > 0 and e > 0 and lm > 0:
                early_rate = e / (10.0 * n4)
                late_rate = (a4_late[first] - a4_late[a]) / lm
                res["a4_late_ratio"][k] = min(max(late_rate / early_rate, 0.0), LATE_RATIO_CLIP)
            # ---- A1
            for name, mine, theirs, scale in _A1:
                v = pre[mine][0]
                obs = exp = mins = 0.0
                for j in range(a, first):
                    m = minutes[j]
                    if not (np.isfinite(v[j]) and np.isfinite(m)):
                        continue
                    rate, _ = league_rate(oid[j], f, d, theirs)
                    if not np.isfinite(rate):
                        continue
                    obs += v[j]
                    exp += rate * m
                    mins += m
                if mins > 0:
                    res[name][k] = scale * (obs - exp) / mins
    # A debutant's A1, A2 and A4 stay NaN: no prior UFC bout, no evidence.
    out = {}
    for c in CORNERS:
        m = (app["corner"] == c).to_numpy()
        rows = app.loc[m, "row"].to_numpy()
        for name in CORNER_COLUMNS:
            col = np.full(n, np.nan)
            col[rows] = res[name][m]
            out[f"{c}_{name}"] = col
    return pd.DataFrame(out, index=index)


# --------------------------------------------------------------------------
# the model features
# --------------------------------------------------------------------------

def exchange(cols):
    """The same per-corner columns with r_ and b_ exchanged - the columns of
    every fight listed the other way round. Exact for A1-A4: each value is a
    function of the fighter and the date, not of the corner."""
    out = cols.copy()
    for col in cols.columns:
        if col.startswith("r_"):
            twin = "b_" + col[2:]
            out[col], out[twin] = cols[twin].to_numpy(), cols[col].to_numpy()
    return out


def _diff(cols, name):
    return cols[f"r_{name}"] - cols[f"b_{name}"]


def _known(cols, name):
    return (cols[f"r_{name}"].notna() & cols[f"b_{name}"].notna()).astype(float)


def matrix(cols, is_5rnd):
    """GROUP_FEATURES' columns from columns()' output, NaN kept (the arm's
    matrix writes 0 for NaN beside the known flags). `is_5rnd` is aligned
    to cols."""
    is_5rnd = pd.Series(np.asarray(is_5rnd, float), index=cols.index)
    out = pd.DataFrame(index=cols.index)
    for name in A1_COLUMNS:
        out[f"{name}_diff"] = _diff(cols, name)
        out[f"{name}_known"] = _known(cols, name)
    for name in ("a2_ko_losses_18m", "a2_kd_suffered_18m"):
        out[f"{name}_diff"] = _diff(cols, name)
        out[f"{name}_known"] = _known(cols, name)
    for c in CORNERS:
        out[f"{c}_a2_days_since_ko_loss"] = cols[f"{c}_a2_days_since_ko_loss"]
        out[f"{c}_a2_ko_loss_known"] = cols[f"{c}_a2_ko_loss_known"].fillna(0.0)
    out["a3_ufc_bouts_24m_diff"] = _diff(cols, "a3_ufc_bouts_24m")
    out["a3_ufc_bouts_24m_level"] = (cols["r_a3_ufc_bouts_24m"] + cols["b_a3_ufc_bouts_24m"]) / 2.0
    out["a4_late_ratio_diff"] = _diff(cols, "a4_late_ratio")
    out["a4_late_ratio_known"] = _known(cols, "a4_late_ratio")
    out["a4_late_ratio_diff_x5rnd"] = out["a4_late_ratio_diff"] * is_5rnd
    expected = [f for g in GROUP_FEATURES.values() for f in g]
    return out[expected]


# --------------------------------------------------------------------------
# a module that supplies r_/b_ columns (A5, A6): the same transform
# --------------------------------------------------------------------------

def pairs(cols):
    """The (r_X, b_X) pairs of a contract frame, or ValueError naming what is
    wrong: every column r_- or b_-prefixed, numeric, with its twin."""
    names = list(cols.columns)
    bad = [c for c in names if not (c.startswith("r_") or c.startswith("b_"))]
    if bad:
        raise ValueError(f"columns without an r_/b_ prefix: {bad[:5]}")
    stems = sorted({c[2:] for c in names})
    lonely = [s for s in stems if f"r_{s}" not in names or f"b_{s}" not in names]
    if lonely:
        raise ValueError(f"columns without a twin in the other corner: {lonely[:5]}")
    for c in names:
        values = pd.to_numeric(cols[c], errors="coerce")
        if values.notna().sum() != cols[c].notna().sum():
            raise ValueError(f"column {c} is not numeric")
    return stems


def contract_matrix(cols, prefix):
    """An r_/b_ contract frame as model features: for every pair, both
    corners' values (`<prefix>_r_X`, `<prefix>_b_X`), and for every pair
    that is not a flag (X not ending in `_known`) the paired difference
    `<prefix>_X_diff`. NaN kept."""
    out = pd.DataFrame(index=cols.index)
    for stem in pairs(cols):
        r = pd.to_numeric(cols[f"r_{stem}"], errors="coerce")
        b = pd.to_numeric(cols[f"b_{stem}"], errors="coerce")
        out[f"{prefix}_r_{stem}"] = r
        out[f"{prefix}_b_{stem}"] = b
        if not stem.endswith("_known"):
            out[f"{prefix}_{stem}_diff"] = r - b
    return out
