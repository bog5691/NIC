"""
Slime Mould Algorithm (SMA). TO BE IMPLEMENTED by the SMA teammate.

Reference: S. Li, H. Chen, M. Wang, A. A. Heidari, S. Mirjalili,
"Slime mould algorithm: A new method for stochastic optimization",
Future Generation Computer Systems 111, 2020, 300-323.

Follow the steps in README.md, section "Adding SMA". When this file works,
register it in algorithms/__init__.py and it appears in the UI automatically.
"""
import numpy as np

from .base import Optimizer, Param


class SMA(Optimizer):
    NAME = "SMA"
    PARAMS = [
        Param("pop_size", "Population size (N)", 30, 5, 200, 1,
              "Number of slime mould agents.", is_int=True),
        Param("z", "Random restart probability (z)", 0.03, 0.0, 0.5, 0.01,
              "Chance an agent is re-placed at a random position."),
    ]

    def _optimize(self) -> None:
        X = self.random_solutions(self.pop_size)
        fitness = self.evaluate(X)
        self.log_iteration(X)

        while True:
            # TODO: SMA update for one iteration
            #   1. sort agents by fitness, compute weights W
            #   2. a = atanh(1 - t / max_t), vb ~ U(-a, a), vc shrinks 1 -> 0
            #      (use self._fes / self.max_fes as the progress t / max_t)
            #   3. update each agent with the three-case rule (z, p, else)
            #   4. X = self.clip(X); fitness = self.evaluate(X)
            #   5. self.log_iteration(X)
            raise NotImplementedError("SMA not implemented yet, see README.md")
