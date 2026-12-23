"""C1-01: a same-game ticket's chance with the links between its legs.

The ticket's chance on the card is the product of its legs' chances, as if
they were unrelated. experiments/sgp_links_test.py fitted one small map per
ticket kind on v1's 2014-2019 replay -

    logit p = a + b logit(product) + c_OVER n_OVER + c_UNDER n_UNDER
              + c_OWN n_OWN + c_OTHER n_OTHER + c_TDTD n_TDTD

(the pair counts: TD legs beside the OVER or the UNDER, TD legs on the
result leg's team or the other team, and pairs of TD legs) - and tested it
once, pre-registered, against the product and the replay's bin rate. It
passed, so the stake box's fair odds use it. Every leg's own chance stays
as it is, and so does the ticket's product chance on the card.

The map's numbers are read from the test's result file, never typed here;
a missing or failed result means no linked chance, with the reason.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

RESULT = Path(__file__).resolve().parent / "experiments" / "sgp_links_test.json"
PAIRS = ("n_over", "n_under", "n_own", "n_other", "n_tdtd")
CLIP = (0.001, 0.999)
WORDS = ("The legs' product adjusted for which legs move together - a map per "
         "ticket kind fitted on the {fit} replay and tested once on later seasons and the live tickets "
         "(nfl/engine/experiments/sgp_links_test.json). An estimate from the replay, not Stake's price.")


def block(path=RESULT):
    """week.json's sgp.links: whether the linked chance ships, its map per
    kind and the words beside it - or why there is none."""
    path = Path(path)
    if not path.exists():
        return {"ships": False, "reason": "the same-game links test has not run (experiments/sgp_links_test.py)"}
    r = json.loads(path.read_text())
    if not (r.get("verdict") or {}).get("ships"):
        return {"ships": False, "reason": "the same-game links test did not pass (experiments/sgp_links_test.json)"}
    return {"ships": True, "coefficients": r["coefficients"], "pairs": list(PAIRS), "clip": list(CLIP),
            "words": WORDS.format(fit="2014-2019"), "reason": None}


def pair_counts(legs):
    """The test's pair counts from a ticket's legs (dicts with key, and team
    on TD legs)."""
    keys = [l["key"] for l in legs]
    tds = [l for l in legs if l["key"].startswith("TD:")]
    res = next((k.split(":", 1)[1] for k in keys if k.startswith(("WIN:", "SPREAD:"))), None)
    total = next((k.split(":", 1)[1] for k in keys if k.startswith("TOTAL:")), None)
    n = len(tds)
    return {"n_over": n if total == "OVER" else 0, "n_under": n if total == "UNDER" else 0,
            "n_own": sum(1 for l in tds if res is not None and l.get("team") == res),
            "n_other": sum(1 for l in tds if res is not None and l.get("team") not in (None, res)),
            "n_tdtd": n * (n - 1) // 2}


def linked_chance(ticket, links):
    """The ticket's chance with same-game links, or None (not shipped, not
    built, no product chance, or no map for its kind)."""
    if not links or not links.get("ships") or not ticket.get("built") or ticket.get("chance") is None:
        return None
    c = (links.get("coefficients") or {}).get(ticket.get("kind"))
    if not c:
        return None
    # A TD leg with no team: the team counts would read 0 where the fit
    # always saw 1, and the map's intercept is not identified apart from
    # them (the test's notes). No linked chance then.
    if any(l["key"].startswith("TD:") and not l.get("team") for l in ticket.get("legs") or []):
        return None
    lo, hi = links.get("clip") or CLIP
    p = min(max(float(ticket["chance"]), lo), hi)
    z = c["a"] + c["b"] * math.log(p / (1 - p))
    z += sum(c[k] * v for k, v in pair_counts(ticket.get("legs") or []).items())
    return min(max(1 / (1 + math.exp(-z)), lo), hi)
