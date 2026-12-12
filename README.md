# ACO vs SMA: Comparative Analysis (Nature Inspired Computing AAT)

Compares **Ant Colony Optimization (ACO)** and the **Slime Mould Algorithm (SMA)**
on standard benchmark functions, with a Streamlit UI for live animation,
statistics and plots.

| Part | Owner | Status |
|---|---|---|
| Project framework, UI, experiment runner, benchmarks | ACO teammate | Done |
| ACO (`algorithms/aco.py`) | ACO teammate | Done |
| SMA (`algorithms/sma.py`) | SMA teammate | **To do: see [Adding SMA](#adding-sma-step-by-step)** |

---

## 1. Quick start

```bash
pip install -r requirements.txt
streamlit run app.py          # opens the UI in your browser
python -m pytest -q           # checks every algorithm follows the contract
```

Command-line batch run (writes CSVs for the report into `results/`):

```bash
python experiment.py --algos ACO SMA --runs 30 --dim 10 --fes 30000
```

---

## 2. Project structure

```
aco-vs-sma/
├── app.py                  Streamlit UI (reads algorithms from the registry)
├── experiment.py           Multiple runs, statistics, Wilcoxon test, CSV export
├── benchmarks.py           Test functions (5 plain + 5 shifted)
├── algorithms/
│   ├── __init__.py         REGISTRY: the one place an algorithm is registered
│   ├── base.py             Optimizer / Param / Result: the shared contract
│   ├── aco.py              ACO_R implementation (done)
│   ├── sma.py              SMA skeleton (to be completed)
│   └── random_search.py    Tiny baseline + shortest example of the contract
├── tests/test_algorithms.py   Contract tests, run on every registered algorithm
└── requirements.txt
```

**Key idea:** the UI and experiment runner know nothing about ACO or SMA.
They only talk to the `Optimizer` interface. Implement the interface, add one
line to the registry, and your algorithm appears in every tab, table and plot.

---

## 3. The contract (`algorithms/base.py`)

Every algorithm is a subclass of `Optimizer`:

```python
class MyAlgo(Optimizer):
    NAME = "MyAlgo"                       # label shown in UI / tables
    PARAMS = [Param("pop_size", "Population size", 30, 5, 200, 1,
                    "help text", is_int=True), ...]

    def _optimize(self):
        X = self.random_solutions(self.pop_size)   # uniform in [lb, ub]
        fitness = self.evaluate(X)                  # counts FEs, tracks best
        self.log_iteration(X)
        while True:                                 # loop until budget ends
            ...  # update X using self.rng for randomness
            X = self.clip(X)
            fitness = self.evaluate(X)
            self.log_iteration(X)
```

What the base class gives you:

| Member | Purpose |
|---|---|
| `self.evaluate(X)` | Evaluates a batch `(n, dim)` and returns `(n,)`. Counts function evaluations, tracks best-so-far, **stops the run automatically** when the budget is used up (no need to check it yourself). |
| `self.log_iteration(X)` | Call **once per iteration**. Records the convergence curve and the population for the 2-D animation. |
| `self.rng` | Seeded NumPy random generator. Use it for **all** randomness, never `np.random.*` directly, or runs won't be reproducible. |
| `self.random_solutions(n)`, `self.clip(X)` | Uniform initialisation and boundary handling. |
| `self.lb, self.ub, self.dim` | Search bounds and dimension. |
| `self._fes / self.max_fes` | Progress from 0 to 1. Use this instead of `t / max_iter`. |
| Each `Param` | Becomes `self.<name>` and a number box in the UI sidebar. |

`run()` returns a `Result` (best x, best f, convergence curve, history,
FEs used, runtime). You never build it yourself.

### Why a function-evaluation budget instead of iterations?
ACO evaluates `m` ants per iteration while SMA evaluates `N` agents. Comparing
"100 iterations" of each would give them different amounts of work. Giving both
the **same number of function evaluations (FEs)** is the standard fair setup in
metaheuristic papers, and all convergence plots use FEs on the x-axis.

---

## 4. How ACO is implemented (`algorithms/aco.py`)

Classic ACO puts pheromone on graph edges, so it only works for discrete problems
like TSP. For continuous functions we use **ACO_R** (Socha & Dorigo, 2008):

| Classic ACO (TSP) | ACO_R (this project) |
|---|---|
| Pheromone on edges | **Solution archive**: the k best solutions so far |
| Ant picks next city by pheromone strength | Ant picks a **guide solution** by its rank weight |
| Ant builds a tour edge by edge | Ant samples each variable from a **Gaussian** around the guide |
| Evaporation | Gaussian spread shrinks as the archive converges |
| Pheromone deposit | Good new solutions **replace** the worst archive members |

Algorithm:
1. Archive = `k` random solutions, sorted best to worst.
2. Rank weights `w_l = exp(-(l-1)² / (2q²k²)) / (qk√(2π))`, selection prob `p_l = w_l / Σw`.
3. Each of `m` ants chooses guide `l` with prob `p_l`, then for every dimension samples
   `x_i ~ N(s_l,i , σ_l,i)` with `σ_l,i = ξ · Σ_e |s_e,i − s_l,i| / (k−1)`.
4. Merge the `m` new solutions into the archive and keep the best `k`.
5. Repeat until the budget is used.

| Parameter | Default | Effect |
|---|---|---|
| `archive_size` (k) | 30 | Size of the "pheromone memory" |
| `n_ants` (m) | 30 | Solutions built per iteration |
| `q` | 0.2 | Small = greedy (follow the best), large = explore the whole archive |
| `xi` (ξ) | 0.85 | Gaussian width; acts like evaporation rate |

---

## 5. The UI (`app.py`)

**Sidebar:** benchmark function, which algorithms to compare, dimension,
FE budget, number of runs, base seed, and every algorithm's own parameters
(generated from its `PARAMS`).

| Tab | Shows |
|---|---|
| **Live 2-D run** | Animated agents moving over the function's contour map (Play button + slider), and that run's convergence curve. Good for the PPT demo. |
| **Compare on one function** | Table (best / worst / mean / median / std / time), Wilcoxon rank-sum verdict, median convergence with 25–75% band, box plot of final values, CSV download. |
| **All functions** | Runs all 10 benchmarks: mean ± std for both algorithms, p-value, winner per function, overall win/tie/loss score, CSV download. **This is the main results table for the report.** |
| **Algorithms** | Each algorithm file's docstring (its description). |

Colours are fixed per algorithm (ACO orange, SMA green) in `COLORS` at the top
of `app.py`, so plots match across the report and slides.

---

## 6. Adding SMA (step by step)

> Reference: S. Li, H. Chen, M. Wang, A. A. Heidari, S. Mirjalili,
> *"Slime mould algorithm: A new method for stochastic optimization"*,
> Future Generation Computer Systems 111 (2020) 300–323.

### Step 1: Implement `_optimize()` in `algorithms/sma.py`
The skeleton (class, `NAME`, `PARAMS`, initialisation) is already there; fill
in the TODO loop. Summary of the SMA update, with `S(i)` = fitness of agent i,
`bF`/`wF` = best/worst fitness this iteration, `X_b` = best position:

```
p   = tanh(|S(i) − DF|)                     DF = best fitness found so far
a   = arctanh(1 − t/T)       vb ~ U(−a, a)
b   = 1 − t/T                vc ~ U(−b, b)
W   = 1 + r·log10((bF − S(i)) / (bF − wF) + 1)   for the better half
W   = 1 − r·log10((bF − S(i)) / (bF − wF) + 1)   for the worse half

X(t+1) = random position                 if rand < z
       = X_b + vb · (W · X_A − X_B)       if rand < p    (A, B random agents)
       = vc · X(t)                        otherwise
```

Notes for this codebase:
- Use `t/T = self._fes / self.max_fes`, clamped below 1 (e.g. `min(..., 0.999999)`) so `arctanh` stays finite.
- Add a tiny epsilon to `(bF − wF)` to avoid divide-by-zero when all agents are equal.
- `W`, `vb`, `vc` are per agent **and per dimension**: shape `(N, dim)`.
- Use `self.rng` for all random numbers. Vectorise over the population with NumPy, without Python loops over agents.
- End each iteration with `X = self.clip(X)`, `fitness = self.evaluate(X)`, `self.log_iteration(X)`.

### Step 2: Register it in `algorithms/__init__.py`
Uncomment the two marked lines:
```python
from .sma import SMA
REGISTRY = {ACO.NAME: ACO, SMA.NAME: SMA, RandomSearch.NAME: RandomSearch}
```

### Step 3: Run the tests
```bash
python -m pytest -q
```
The tests check that SMA uses exactly the budget, stays in bounds, logs
iterations, never makes best-so-far worse, is reproducible with the same seed,
and clearly beats random search. Fix anything that fails before moving on.

### Step 4: Check it in the UI
`streamlit run app.py`. SMA now appears in the sidebar and every tab, with
sliders for its `PARAMS`. Pick **ACO** and **SMA** as the two algorithms and use
**All functions** for the final table. No changes to `app.py` are needed.

---

## 7. Fair comparison rules (use these in the report's methodology)

- Same **FE budget** for both (default `1000 × D × 3`, i.e. 30,000 for D = 10).
- **30 independent runs**; run `r` uses seed `base_seed + r` for both algorithms.
- Report best / worst / mean / median / std and mean runtime.
- **Wilcoxon rank-sum test** at α = 0.05 decides the winner on each function;
  if p ≥ 0.05 the result is a **tie**, even if the means differ.
- Use both the **plain** and **shifted** functions (see below).

### Why shifted functions matter
All plain benchmarks have their minimum at the **origin**. SMA's
`vc · X(t)` step shrinks agents toward the origin, which is a known
**centre bias**, so SMA can reach exactly 0 on these functions without
really "finding" the minimum. The shifted versions move the minimum to a fixed
random off-centre point (the same point for every run and algorithm). A fair
conclusion must be drawn from the shifted results, or from both, with this
effect explained. A dry run with a quick SMA showed SMA winning most plain
functions and ACO winning most shifted ones, so expect this effect to show up.

---

## 8. Troubleshooting

| Problem | Fix |
|---|---|
| `NotImplementedError: SMA not implemented yet` | SMA was registered before `_optimize()` was finished. Complete Step 1 or comment the registry lines again. |
| Test says *"use self.rng for ALL randomness"* | Replace `np.random.rand(...)` with `self.rng.random(...)`, `np.random.uniform` with `self.rng.uniform`, etc. |
| Test says *"call self.log_iteration()"* | Add `self.log_iteration(X)` at the end of each loop iteration. |
| `RuntimeWarning` from `arctanh` / divide | Clamp `t/T` below 1 and add epsilon to `bF − wF` (see Step 1 notes). |
| UI is slow | Lower runs or D while testing; results are cached, so rerunning the same settings is instant. |
