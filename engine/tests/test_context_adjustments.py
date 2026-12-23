"""D1-16 part (c): the hand-typed cage-size and altitude adjustments are
gone - a card context that still names them changes nothing, and says so."""
import ast
from pathlib import Path

import numpy as np
import pytest

SOURCE = (Path(__file__).resolve().parents[1] / "predict_card.py").read_text()


@pytest.fixture(scope="module")
def ns():
    tree = ast.parse(SOURCE)
    keep = [n for n in tree.body
            if (isinstance(n, ast.Assign) and any(getattr(t, "id", "") in ("CONTEXT_ADJUSTMENTS", "REMOVED_CONTEXT_KEYS")
                                                  for t in n.targets))
            or (isinstance(n, ast.FunctionDef) and n.name == "apply_context_adjustments")]
    assert len(keep) == 3
    out = {"np": np}
    exec(compile(ast.Module(body=keep, type_ignores=[]), "predict_card_context", "exec"), out)
    return out


@pytest.mark.parametrize("context", [
    {"cage_size": "small", "red_pressure_fighter": True},
    {"cage_size": "large", "blue_pressure_fighter": True},
    {"altitude_high": True, "blue_altitude_acclimated": True},
])
def test_cage_and_altitude_change_nothing_and_say_so(ns, context, capsys):
    p, log = ns["apply_context_adjustments"](0.6, dict(context))
    assert p == pytest.approx(0.6) and log == []
    assert "no longer applied (D1-16" in capsys.readouterr().out


def test_the_measured_kinds_are_untouched(ns):
    p, log = ns["apply_context_adjustments"](0.6, {"red_home": True, "cage_size": "small", "red_pressure_fighter": True})
    assert p == pytest.approx(0.63) and len(log) == 1
    assert not {"altitude_high", "cage_size_small", "cage_size_large"} & set(ns["CONTEXT_ADJUSTMENTS"])


def test_no_pressure_fighter_is_guessed_from_an_archetype_any_more():
    assert "red_pressure_fighter\"] = " not in SOURCE and "context[\"red_pressure_fighter\"]" not in SOURCE
    assert "cage_size_small" not in SOURCE and "'altitude_high': -0.02" not in SOURCE


def test_no_card_context_sets_them():
    start = SOURCE.index("FIGHT_CONTEXTS = {")
    block = SOURCE[start:SOURCE.index("\n}\n", start)]
    assert "cage_size" not in block and "altitude_high" not in block
