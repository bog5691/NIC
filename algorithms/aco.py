"""
Ant Colony Optimization for continuous domains (ACO_R).

Reference: K. Socha and M. Dorigo, "Ant colony optimization for continuous
domains", European Journal of Operational Research 185(3), 2008, 1155-1173.

Classic ACO lays pheromone on the edges of a graph, which only works for
discrete problems like TSP. ACO_R replaces the pheromone table with a
SOLUTION ARCHIVE: the k best solutions found so far. Each ant builds a new
solution by sampling a Gaussian around one archive member, so good solutions
attract more ants, just as stronger pheromone trails do.

Main loop:
  1. Archive  = k random solutions, sorted best -> worst.
  2. Weights  w_l = exp(-(l-1)^2 / (2 q^2 k^2)) / (q k sqrt(2 pi)),  l = 1..k
              (rank 1 gets the most "pheromone"; q controls how greedy).
  3. Each of m ants:
       - picks a guide solution l with probability p_l = w_l / sum(w)
       - for every dimension i samples  x_i ~ N(mu = s_l,i , sigma_l,i)
         sigma_l,i = xi * sum_e |s_e,i - s_l,i| / (k - 1)
         (spread = average distance to the other archive members, so the
          search narrows automatically as the archive converges:
          this is ACO_R's version of pheromone evaporation)
  4. Add the m new solutions to the archive, keep the best k.
  5. Repeat until the evaluation budget is used.
"""
import numpy as np

from .base import Optimizer, Param


class ACO(Optimizer):
    NAME = "ACO"
    PARAMS = [
        Param("archive_size", "Archive size (k)", 30, 5, 200, 1,
              "How many best solutions are kept (the 'pheromone' memory).",
              is_int=True),
        Param("n_ants", "Ants per iteration (m)", 30, 1, 200, 1,
              "New solutions built each iteration.", is_int=True),
        Param("q", "Locality (q)", 0.2, 0.001, 2.0, 0.001,
              "Small q = ants follow the best solution (exploit). "
              "Large q = ants use the whole archive (explore)."),
        Param("xi", "Deviation-distance ratio (ξ)", 0.85, 0.05, 2.0, 0.05,
              "Scales the Gaussian spread. Plays the role of evaporation: "
              "higher = slower convergence, more exploration."),
    ]

    def _optimize(self) -> None:
        k, m = self.archive_size, self.n_ants

        # 1. random initial archive, sorted best -> worst
        archive = self.random_solutions(k)
        fitness = self.evaluate(archive)
        order = np.argsort(fitness)
        archive, fitness = archive[order], fitness[order]

        # 2. rank-based weights -> selection probabilities (fixed for the run)
        ranks = np.arange(1, k + 1)
        w = np.exp(-((ranks - 1) ** 2) / (2 * (self.q * k) ** 2)) \
            / (self.q * k * np.sqrt(2 * np.pi))
        p = w / w.sum()

        self.log_iteration(archive)

        while True:
            # sigma for every archive member and dimension, shape (k, dim):
            # mean absolute distance to the other members, scaled by xi
            dist = np.abs(archive[:, None, :] - archive[None, :, :]).sum(axis=1)
            sigma = self.xi * dist / (k - 1)

            # 3. each ant picks a guide and samples around it
            guides = self.rng.choice(k, size=m, p=p)
            ants = self.rng.normal(archive[guides], sigma[guides])
            ants = self.clip(ants)
            ant_fit = self.evaluate(ants)

            # 4. merge and keep the k best
            archive = np.vstack([archive, ants])
            fitness = np.concatenate([fitness, ant_fit])
            order = np.argsort(fitness)[:k]
            archive, fitness = archive[order], fitness[order]

            self.log_iteration(ants)
