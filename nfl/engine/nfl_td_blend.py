"""C1-05 with B1-01: one touchdown-chance blend with the books' price, for
the TD lists and the same-game tickets alike.

B1-01's pre-registered test (experiments/td_price_blend.py) fits, once on
2026's priced rows, MIX: logit p = a + b logit(ours) + c logit(price's
implied chance), and scores it once on 2027 against our chance and the
price alone. Only if it passes (td_price_blend.json "ships") does any chance
change. Until then everything here is a no-op: `fit()` is None and
`blend_candidates` returns the candidates as they came.

Once it passes, the same MIX replaces each priced candidate's chance before
the tickets rank their legs (nfl_predict.game_legs), so a ticket's legs -
all from one game - share one scale; the model's own chance is kept beside
it as `p_model`, and a candidate with no price in B1-01's window keeps the
model's chance (B1-01's plan: "A no-price row is OURS in every arm"). The
TD lists should call the same `blend` (one blend, not two: the approver's
note on C1-05 and B1-01).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd

EXP = Path(__file__).resolve().parent / "experiments"
FIT_FILE = EXP / "td_price_blend_fit.json"
RESULT = EXP / "td_price_blend.json"
WINDOW_H = 36          # B1-01's price window: seen within 36 hours before kickoff
EPS = 1e-6


def fit(result=RESULT, fit_file=FIT_FILE):
    """B1-01's frozen MIX coefficients when its test passed, else None."""
    try:
        if not json.loads(Path(result).read_text()).get("ships"):
            return None
        return json.loads(Path(fit_file).read_text())["mix"]
    except (OSError, ValueError, KeyError):
        return None


def _logit(p):
    p = min(max(float(p), EPS), 1 - EPS)
    return math.log(p / (1 - p))


def blend(ours, implied, mix):
    """MIX's chance from our chance and the price's implied chance."""
    a, b, c = mix
    return 1 / (1 + math.exp(-(a + b * _logit(ours) + c * _logit(implied))))


def in_window(as_of, kickoff, hours=WINDOW_H):
    """Whether a price seen at `as_of` is in B1-01's window before `kickoff`."""
    if not as_of or not kickoff:
        return False
    s, k = pd.Timestamp(as_of), pd.Timestamp(kickoff)
    s = s.tz_convert(None) if s.tzinfo else s
    k = k.tz_convert(None) if k.tzinfo else k
    return k - pd.Timedelta(hours=hours) <= s < k


def blend_candidates(cands, prices, kickoff, mix=None):
    """The TD candidates (dicts with gsis_id and prob) with `prob` the MIX
    chance where a price in the window is on file (nfl_odds.td_price
    dicts by gsis_id), `p_model` our own, `blended` whether it moved. With
    no shipped fit (mix None and fit() None) the candidates come back as
    they were - no key added."""
    mix = mix if mix is not None else fit()
    if mix is None:
        return cands
    out = []
    for c in cands:
        p = (prices or {}).get(c.get("gsis_id")) or {}
        ok = p.get("implied") is not None and c.get("prob") is not None and in_window(p.get("as_of"), kickoff)
        out.append(dict(c, p_model=c.get("prob"), blended=ok,
                        prob=blend(c["prob"], p["implied"], mix) if ok else c.get("prob")))
    return out
