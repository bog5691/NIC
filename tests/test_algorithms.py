"""
Checks that every registered algorithm follows the project contract.
Run from the project folder:   python -m pytest -q
"""
import numpy as np
import pytest

from algorithms import REGISTRY
from benchmarks import BENCHMARKS

NAMES = list(REGISTRY)


@pytest.mark.parametrize("name", NAMES)
def test_respects_budget_and_bounds(name):
    b = BENCHMARKS["Rastrigin"]
    res = REGISTRY[name]().run(b, b.lb, b.ub, dim=5, max_fes=2000,
                               seed=1, record_history=True)
    assert res.fes == 2000, "must use exactly max_fes evaluations"
    assert res.best_x.shape == (5,)
    assert np.all(res.best_x >= b.lb) and np.all(res.best_x <= b.ub)
    assert np.isclose(b(res.best_x[None])[0], res.best_f)
    assert len(res.curve_fes) == len(res.curve_best) > 1, \
        "call self.log_iteration() once per iteration"
    assert np.all(np.diff(res.curve_best) <= 0), "best-so-far must not increase"
    assert all(P.shape[1] == 5 for P in res.history)


@pytest.mark.parametrize("name", NAMES)
def test_same_seed_same_result(name):
    b = BENCHMARKS["Sphere"]
    r1 = REGISTRY[name]().run(b, b.lb, b.ub, 5, 1000, seed=7)
    r2 = REGISTRY[name]().run(b, b.lb, b.ub, 5, 1000, seed=7)
    assert r1.best_f == r2.best_f, "use self.rng for ALL randomness"


@pytest.mark.parametrize("name", [n for n in NAMES if n != "Random Search"])
def test_beats_random_search(name):
    b = BENCHMARKS["Shifted Sphere"]
    algo = REGISTRY[name]().run(b, b.lb, b.ub, 10, 10000, seed=0)
    rand = REGISTRY["Random Search"]().run(b, b.lb, b.ub, 10, 10000, seed=0)
    assert algo.best_f < rand.best_f / 100
