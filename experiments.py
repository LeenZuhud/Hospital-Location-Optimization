"""Runs every experiment in the report and writes results/*.csv and figures/*.png.

    python experiments.py          (takes a few minutes)
"""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix, eye, hstack, kron

from hospital import (ALGORITHMS, Problem, genetic_algorithm, hill_climbing,
                      random_instance, simulated_annealing)

LAMBDAS = [1, 10, 50, 100]
RUNS = 30
TUNE_RUNS = 20
INSTANCE_SEED = 42
NAMES = {"hc": "Hill climbing", "sa": "Simulated annealing", "ga": "Genetic algorithm"}
COLORS = {"hc": "#2a78d6", "sa": "#eb6834", "ga": "#1baa7a"}


def exact_optimum(p):
    """Reference only: solve the same problem exactly as an integer program."""
    n, m = p.dist.shape
    c = np.concatenate([(p.weights[:, None] * p.dist).ravel(),
                        np.full(m, p.lam)])
    # every person is assigned to exactly one site
    assign = hstack([kron(eye(n), np.ones((1, m))), csr_matrix((n, m))])
    # a person can only use a site that is built: x_ij - y_j <= 0
    link = hstack([eye(n * m), -kron(np.ones((n, 1)), eye(m))])
    integrality = np.concatenate([np.zeros(n * m), np.ones(m)])
    res = milp(c, integrality=integrality, bounds=Bounds(0, 1),
               constraints=[LinearConstraint(assign.tocsr(), 1, 1),
                            LinearConstraint(link.tocsr(), -np.inf, 0)])
    if not res.success:
        raise RuntimeError(res.message)
    return res.x[n * m:] > 0.5


def write_csv(name, rows):
    with open(f"results/{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def run_many(problem, fn, runs, **kw):
    out = []
    for seed in range(runs):
        problem.evaluations = 0
        r = fn(problem, np.random.default_rng(seed), **kw)
        r.evals = problem.evaluations
        out.append(r)
    return out


def summarise(problem, res):
    costs = np.array([r.cost for r in res])
    travel = [problem.travel_stats(r.solution) for r in res]
    return {
        "best": round(float(costs.min()), 1),
        "mean": round(float(costs.mean()), 1),
        "std": round(float(costs.std(ddof=1)), 1),
        "hospitals": round(float(np.mean([r.solution.sum() for r in res])), 1),
        "mean_distance": round(float(np.mean([t[1] for t in travel])), 2),
        "max_distance": round(float(np.mean([t[2] for t in travel])), 1),
        "runtime_s": round(float(np.mean([r.runtime for r in res])), 3),
        "evaluations": int(np.mean([r.evals for r in res])),
    }


def main():
    os.makedirs("results", exist_ok=True)
    os.makedirs("figures", exist_ok=True)
    pts, w, cands = random_instance(INSTANCE_SEED)

    # 1. main comparison -------------------------------------------------------
    main_rows, opt_rows, all_runs, optima, problems = [], [], {}, {}, {}
    for lam in LAMBDAS:
        p = problems[lam] = Problem(pts, w, cands, lam)
        opt = optima[lam] = exact_optimum(p)
        opt_cost = p.cost(opt)
        _, mean_d, max_d = p.travel_stats(opt)
        opt_rows.append({"lambda": lam, "cost": round(opt_cost, 1),
                         "hospitals": int(opt.sum()),
                         "mean_distance": round(mean_d, 2),
                         "max_distance": round(max_d, 1)})
        for key, fn in ALGORITHMS.items():
            res = all_runs[key, lam] = run_many(p, fn, RUNS)
            row = {"lambda": lam, "algorithm": key, **summarise(p, res)}
            row["gap_pct"] = round(100 * (row["mean"] / opt_cost - 1), 2)
            row["hit_optimum"] = sum(r.cost <= opt_cost + 1e-6 for r in res)
            main_rows.append(row)
            print(row, flush=True)
    write_csv("comparison", main_rows)
    write_csv("optimum", opt_rows)

    # 2. parameter tuning (lambda = 50) ----------------------------------------
    p = problems[50]
    opt_cost = p.cost(optima[50])
    sweeps = [
        ("hc", hill_climbing, "neighbors", [5, 10, 30, 100]),
        ("sa", simulated_annealing, "alpha", [0.80, 0.90, 0.95, 0.99]),
        ("sa", simulated_annealing, "t0", [10, 100, 1000, 5000]),
        ("ga", genetic_algorithm, "mutation_rate", [0.002, 0.01, 0.05, 0.10]),
        ("ga", genetic_algorithm, "pop_size", [50, 100, 200, 400]),
    ]
    tune_rows = []
    for key, fn, param, values in sweeps:
        for v in values:
            row = {"algorithm": key, "parameter": param, "value": v,
                   **summarise(p, run_many(p, fn, TUNE_RUNS, **{param: v}))}
            row["gap_pct"] = round(100 * (row["mean"] / opt_cost - 1), 2)
            tune_rows.append(row)
            print(row, flush=True)
    write_csv("tuning", tune_rows)

    # 3. GA with the tuned mutation rate, all lambdas --------------------------
    tuned_rows = []
    for lam in LAMBDAS:
        p = problems[lam]
        opt_cost = p.cost(optima[lam])
        res = run_many(p, genetic_algorithm, RUNS, mutation_rate=0.01)
        row = {"lambda": lam, **summarise(p, res)}
        row["gap_pct"] = round(100 * (row["mean"] / opt_cost - 1), 2)
        row["hit_optimum"] = sum(r.cost <= opt_cost + 1e-6 for r in res)
        tuned_rows.append(row)
        print(row, flush=True)
    write_csv("ga_tuned", tuned_rows)

    plots(pts, w, cands, problems, all_runs, optima, main_rows)


def plots(pts, w, cands, problems, all_runs, optima, rows):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False})

    # effect of lambda
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for key in ALGORITHMS:
        sub = [r for r in rows if r["algorithm"] == key]
        for ax, col in zip(axes, ["hospitals", "mean_distance"]):
            ax.plot([r["lambda"] for r in sub], [r[col] for r in sub], "o-",
                    color=COLORS[key], label=NAMES[key])
    for ax, title in zip(axes, ["Hospitals built", "Mean distance per person"]):
        ax.set_xscale("log")
        ax.set_xticks(LAMBDAS, [str(v) for v in LAMBDAS])
        ax.set_xlabel("lambda (log scale)")
        ax.set_title(title)
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig("figures/lambda_effect.png", dpi=150)
    plt.close(fig)

    # stability
    fig, axes = plt.subplots(1, 4, figsize=(9, 3))
    for ax, lam in zip(axes, LAMBDAS):
        data = [[r.cost for r in all_runs[k, lam]] for k in ALGORITHMS]
        ax.boxplot(data)
        ax.set_xticks([1, 2, 3], ["HC", "SA", "GA"])
        ax.axhline(problems[lam].cost(optima[lam]), ls="--", color="grey", lw=1)
        ax.set_title(f"lambda = {lam}")
    axes[0].set_ylabel("final cost (30 runs)")
    fig.tight_layout()
    fig.savefig("figures/stability.png", dpi=150)
    plt.close(fig)

    # convergence against cost evaluations (lambda = 50, seed 0)
    fig, ax = plt.subplots(figsize=(8, 3.2))
    for key in ALGORITHMS:
        r = all_runs[key, 50][0]
        first = {"hc": 1, "sa": 1, "ga": 200}[key]
        step = {"hc": 30, "sa": 100, "ga": 200}[key]  # evaluations per history entry
        x = first + step * np.arange(len(r.history))
        ax.plot(x, r.history, color=COLORS[key], label=NAMES[key])
    ax.axhline(problems[50].cost(optima[50]), ls="--", color="grey", lw=1,
               label="Exact optimum")
    ax.set_xlabel("cost evaluations")
    ax.set_ylabel("best cost so far")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig("figures/convergence.png", dpi=150)
    plt.close(fig)

    # solution maps: best run of the best algorithm (by cost) for each lambda
    fig, axes = plt.subplots(2, 2, figsize=(8.5, 8.8))
    for ax, lam in zip(axes.ravel(), LAMBDAS):
        key, r = min(((k, r) for k in ALGORITHMS for r in all_runs[k, lam]),
                     key=lambda kr: kr[1].cost)
        p = problems[lam]
        sites = np.flatnonzero(r.solution)
        nearest = sites[p.dist[:, sites].argmin(axis=1)]
        for i, j in enumerate(nearest):
            ax.plot([pts[i, 0], cands[j, 0]], [pts[i, 1], cands[j, 1]],
                    color="#bbbbbb", lw=0.7, zorder=1)
        ax.scatter(*pts.T, s=4 + 3 * w, color="#2a78d6", zorder=2, label="people")
        ax.scatter(*cands.T, s=10, marker="x", color="#999999", zorder=2,
                   label="unused site")
        ax.scatter(*cands[sites].T, s=55, marker="P", color="#d62a2a", zorder=3,
                   label="hospital")
        ax.set_title(f"lambda = {lam}: {len(sites)} hospitals, cost {r.cost:.0f}"
                     f" ({key.upper()})", fontsize=10)
        ax.set_aspect("equal")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig("figures/solutions.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
