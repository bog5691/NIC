"""
Random Search: the smallest possible algorithm that follows the project
contract. It is a sanity baseline (any real algorithm should beat it) and
a short example to copy when adding a new algorithm.
"""
from .base import Optimizer, Param


class RandomSearch(Optimizer):
    NAME = "Random Search"
    PARAMS = [
        Param("batch", "Samples per iteration", 30, 1, 200, 1,
              "Random points evaluated each iteration.", is_int=True),
    ]

    def _optimize(self) -> None:
        while True:
            X = self.random_solutions(self.batch)
            self.evaluate(X)
            self.log_iteration(X)
