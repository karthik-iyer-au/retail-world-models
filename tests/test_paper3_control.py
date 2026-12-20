import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from paper3_control import ORIGIN, PLANS, World, actuator


def test_actuator_shapes():
    a = np.array([0.0, 0.05, 0.1, 0.35, 0.6, 1.0])
    assert np.allclose(actuator(a, "linear"), 2 * a)
    assert np.allclose(actuator(a, "stiction"), [0, 0, 0, 0.6, 1.2, 1.2])


def test_plans_and_truth():
    w = World("stiction", 1.0, 101)
    base = w.true_change(w.push)
    assert np.allclose(w.velocity(w.push)[:, :ORIGIN], w.v[:, :ORIGIN])
    for k in PLANS:
        p = w.plan(k)
        assert np.array_equal(p[:, :ORIGIN], w.push[:, :ORIGIN])
    assert (w.true_change(w.plan("push_100")) - base).sum() > 0
    assert (w.true_change(w.plan("no_push")) - base).sum() < 0


def test_operator_pushes_into_headwind():
    w = World("linear", 1.5, 101)
    assert np.corrcoef(w.push.ravel(), w.wind.ravel())[0, 1] < -0.3
