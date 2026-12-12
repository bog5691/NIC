"""
Shared contract that EVERY algorithm in this project follows.

If your algorithm subclasses `Optimizer` and returns a `Result`, the UI,
the experiment runner and the statistics all work with it automatically.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np


@dataclass
class Param:
    """One tunable parameter. The UI builds a slider/number box from this."""
    name: str            # attribute name, e.g. "archive_size"
    label: str           # what the UI shows, e.g. "Archive size (k)"
    default: float
    min: float
    max: float
    step: float
    help: str = ""
    is_int: bool = False


@dataclass
class Result:
    """What every `run()` must return."""
    algorithm: str
    best_x: np.ndarray
    best_f: float
    # Convergence: (function evaluations used so far, best fitness so far),
    # one entry per iteration. Plotting on FEs (not iterations) keeps the
    # comparison fair when algorithms spend evaluations at different rates.
    curve_fes: list[int] = field(default_factory=list)
    curve_best: list[float] = field(default_factory=list)
    # Optional: positions of the population per iteration, used by the 2-D
    # animation in the UI. Each entry is an (n_agents, dim) array.
    history: list[np.ndarray] = field(default_factory=list)
    fes: int = 0
    runtime_s: float = 0.0


class BudgetExceeded(Exception):
    """Raised internally when the evaluation budget runs out."""


class Optimizer:
    """
    Base class. Subclasses set NAME, describe PARAMS, and implement _optimize().

    Inside _optimize() ALWAYS evaluate solutions through self.evaluate(X).
    It counts function evaluations (FEs), tracks the best-so-far value and
    stops the run once max_fes is reached, so every algorithm gets exactly
    the same budget.
    """
    NAME: str = "Base"
    PARAMS: list[Param] = []

    def __init__(self, **params):
        for p in self.PARAMS:
            value = params.get(p.name, p.default)
            setattr(self, p.name, int(value) if p.is_int else float(value))

    # ---- called by the UI / experiment runner -------------------------------
    def run(self, func: Callable[[np.ndarray], np.ndarray], lb: float, ub: float,
            dim: int, max_fes: int, seed: int | None = None,
            record_history: bool = False) -> Result:
        self.func, self.lb, self.ub, self.dim = func, lb, ub, dim
        self.max_fes = max_fes
        self.rng = np.random.default_rng(seed)
        self.record_history = record_history
        self._fes = 0
        self._best_f = np.inf
        self._best_x = None
        self._curve_fes: list[int] = []
        self._curve_best: list[float] = []
        self._history: list[np.ndarray] = []

        start = time.perf_counter()
        try:
            self._optimize()
        except BudgetExceeded:
            pass
        runtime = time.perf_counter() - start

        return Result(self.NAME, self._best_x, float(self._best_f),
                      self._curve_fes, self._curve_best, self._history,
                      self._fes, runtime)

    # ---- helpers for subclasses ---------------------------------------------
    def evaluate(self, X: np.ndarray) -> np.ndarray:
        """Evaluate a batch of solutions, shape (n, dim). Returns shape (n,)."""
        X = np.atleast_2d(X)
        remaining = self.max_fes - self._fes
        if remaining <= 0:
            raise BudgetExceeded
        X = X[:remaining]                      # never exceed the budget
        f = self.func(X)
        self._fes += len(X)
        i = int(np.argmin(f))
        if f[i] < self._best_f:
            self._best_f, self._best_x = float(f[i]), X[i].copy()
        if self._fes >= self.max_fes:
            self.log_iteration(X)
            raise BudgetExceeded
        return f

    def log_iteration(self, population: np.ndarray) -> None:
        """Call once at the end of every iteration of your main loop."""
        self._curve_fes.append(self._fes)
        self._curve_best.append(self._best_f)
        if self.record_history:
            self._history.append(np.array(population, copy=True))

    def random_solutions(self, n: int) -> np.ndarray:
        return self.rng.uniform(self.lb, self.ub, size=(n, self.dim))

    def clip(self, X: np.ndarray) -> np.ndarray:
        return np.clip(X, self.lb, self.ub)

    def _optimize(self) -> None:
        raise NotImplementedError
