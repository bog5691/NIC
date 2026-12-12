"""
Benchmark test functions. All are minimised, global minimum f = 0.

Call a benchmark object directly, bench(X), so shifting is applied.
Every function takes a batch X of shape (n, dim) and returns shape (n,),
so algorithms can evaluate a whole population in one call.
"""
from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass
class Benchmark:
    name: str
    func: Callable[[np.ndarray], np.ndarray]
    lb: float
    ub: float
    kind: str          # shown in the UI
    note: str
    base_optimum: float = 0.0   # x* of the unshifted function (1 for Rosenbrock)
    shift: bool = False

    def offset(self, dim: int) -> np.ndarray:
        """Fixed random offset (same for every run and every algorithm)."""
        if not self.shift:
            return np.zeros(dim)
        rng = np.random.default_rng(1000 + dim)
        return rng.uniform(0.4 * self.lb, 0.4 * self.ub, dim)

    def __call__(self, X: np.ndarray) -> np.ndarray:
        return self.func(X - self.offset(X.shape[1]))

    def optimum(self, dim: int) -> np.ndarray:
        """Location of the global minimum, for plotting."""
        return self.base_optimum + self.offset(dim)


def sphere(X):
    return np.sum(X ** 2, axis=1)


def rosenbrock(X):
    return np.sum(100 * (X[:, 1:] - X[:, :-1] ** 2) ** 2 + (1 - X[:, :-1]) ** 2,
                  axis=1)


def rastrigin(X):
    return 10 * X.shape[1] + np.sum(X ** 2 - 10 * np.cos(2 * np.pi * X), axis=1)


def ackley(X):
    d = X.shape[1]
    return (-20 * np.exp(-0.2 * np.sqrt(np.sum(X ** 2, axis=1) / d))
            - np.exp(np.sum(np.cos(2 * np.pi * X), axis=1) / d) + 20 + np.e)


def griewank(X):
    i = np.arange(1, X.shape[1] + 1)
    return (np.sum(X ** 2, axis=1) / 4000
            - np.prod(np.cos(X / np.sqrt(i)), axis=1) + 1)


_BASE = [
        Benchmark("Sphere", sphere, -100, 100, "Unimodal",
                  "Smooth bowl. Tests pure convergence speed."),
        Benchmark("Rosenbrock", rosenbrock, -30, 30, "Unimodal (valley)",
                  "Narrow curved valley; minimum at (1, ..., 1)."),
        Benchmark("Rastrigin", rastrigin, -5.12, 5.12, "Multimodal",
                  "Grid of many local minima. Tests escaping traps."),
        Benchmark("Ackley", ackley, -32, 32, "Multimodal",
                  "Nearly flat outer region with a deep central hole."),
        Benchmark("Griewank", griewank, -600, 600, "Multimodal",
                  "Many regularly spaced, shallow local minima."),
]
_BASE[1].base_optimum = 1.0       # Rosenbrock minimum is at (1, ..., 1)

# Shifted versions move the minimum away from the origin. Algorithms that are
# biased toward the centre of the search space (SMA is known to be) look
# unrealistically good on the plain versions, so report both.
_SHIFTED = [Benchmark(f"Shifted {b.name}", b.func, b.lb, b.ub, b.kind,
                      b.note + " Minimum moved off-centre.",
                      b.base_optimum, shift=True) for b in _BASE]

BENCHMARKS = {b.name: b for b in _BASE + _SHIFTED}
