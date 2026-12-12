"""
Experiment runner + statistics, shared by the UI and the command line.

Command line (writes CSVs for the report into results/):
    python experiment.py --algos ACO SMA --runs 30 --dim 10 --fes 30000
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ranksums

from algorithms import REGISTRY
from benchmarks import BENCHMARKS


def run_many(algo_name: str, bench_name: str, dim: int, max_fes: int,
             runs: int, params: dict | None = None, base_seed: int = 0):
    """Run one algorithm `runs` times. Run r uses seed base_seed + r, so two
    algorithms compared with the same base_seed see the same random seeds."""
    bench = BENCHMARKS[bench_name]
    algo_cls = REGISTRY[algo_name]
    results = []
    for r in range(runs):
        algo = algo_cls(**(params or {}))
        results.append(algo.run(bench, bench.lb, bench.ub, dim, max_fes,
                                seed=base_seed + r))
    return results


def curves_on_grid(results, max_fes: int, points: int = 200):
    """Put every run's convergence curve on a common FE grid -> (runs, points)."""
    grid = np.linspace(1, max_fes, points)
    rows = []
    for res in results:
        fes = np.asarray(res.curve_fes)
        best = np.asarray(res.curve_best)
        idx = np.searchsorted(fes, grid, side="right") - 1
        idx = np.clip(idx, 0, len(best) - 1)
        rows.append(best[idx])
    return grid, np.array(rows)


def summarize(results) -> dict:
    f = np.array([r.best_f for r in results])
    t = np.array([r.runtime_s for r in results])
    return {"Algorithm": results[0].algorithm, "Best": f.min(), "Worst": f.max(),
            "Mean": f.mean(), "Median": np.median(f), "Std": f.std(ddof=1)
            if len(f) > 1 else 0.0, "Mean time (s)": t.mean()}


def compare(results_a, results_b, alpha: float = 0.05) -> dict:
    """Wilcoxon rank-sum test on final best values (lower is better)."""
    a = np.array([r.best_f for r in results_a])
    b = np.array([r.best_f for r in results_b])
    name_a, name_b = results_a[0].algorithm, results_b[0].algorithm
    if np.array_equal(a, b):
        return {"p_value": 1.0, "winner": "Tie", "verdict":
                f"{name_a} and {name_b} give identical results."}
    p = float(ranksums(a, b).pvalue)
    if p >= alpha:
        winner = "Tie"
        verdict = (f"No significant difference (p = {p:.3g} ≥ {alpha}). "
                   f"Neither algorithm is better on this function.")
    else:
        winner = name_a if np.median(a) < np.median(b) else name_b
        verdict = (f"{winner} is significantly better (p = {p:.3g} < {alpha}).")
    return {"p_value": p, "winner": winner, "verdict": verdict}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--algos", nargs="+", default=list(REGISTRY)[:2])
    ap.add_argument("--funcs", nargs="+", default=list(BENCHMARKS))
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--dim", type=int, default=10)
    ap.add_argument("--fes", type=int, default=30000)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    summary_rows, test_rows, raw_rows = [], [], []

    for fname in args.funcs:
        per_algo = {}
        for aname in args.algos:
            print(f"{fname:<11} {aname:<14} {args.runs} runs ...", flush=True)
            res = run_many(aname, fname, args.dim, args.fes, args.runs)
            per_algo[aname] = res
            summary_rows.append({"Function": fname, **summarize(res)})
            raw_rows += [{"Function": fname, "Algorithm": aname, "Run": i,
                          "Best": r.best_f, "Time (s)": r.runtime_s}
                         for i, r in enumerate(res)]
            grid, C = curves_on_grid(res, args.fes)
            pd.DataFrame({"FEs": grid, "Mean best": C.mean(0),
                          "Median best": np.median(C, 0)}).to_csv(
                out / f"curve_{fname}_{aname.replace(' ', '_')}.csv",
                index=False)
        if len(args.algos) >= 2:
            a, b = args.algos[:2]
            test_rows.append({"Function": fname, "A": a, "B": b,
                              **compare(per_algo[a], per_algo[b])})

    pd.DataFrame(summary_rows).to_csv(out / "summary.csv", index=False)
    pd.DataFrame(raw_rows).to_csv(out / "raw_runs.csv", index=False)
    if test_rows:
        pd.DataFrame(test_rows).to_csv(out / "wilcoxon.csv", index=False)
    print(pd.DataFrame(summary_rows).to_string(index=False))
    print(f"\nCSV files written to {out}/")


if __name__ == "__main__":
    main()
