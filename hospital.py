"""Hospital location optimisation (ENCS3340, Project 1).

Cost of a solution H (a non-empty subset of the candidate sites C):

    f(H) = sum_i w_i * min_{h in H} dist(p_i, h)  +  lambda * |H|

Algorithms: hill climbing, simulated annealing, genetic algorithm.
A solution is a boolean vector of length m (True = build at that site).

Input  : a random instance (--seed) or a JSON file (--input)
         {"points": [[x,y],...], "weights": [...], "candidates": [[x,y],...]}
Output : chosen sites, their coordinates, cost and runtime (JSON)

Examples:
    python hospital.py --algo sa --lam 50
    python hospital.py --algo ga --lam 10 --input instance.json --out result.json
"""
import argparse
import json
import math
import time
from dataclasses import dataclass

import numpy as np


class Problem:
    def __init__(self, points, weights, candidates, lam):
        if lam <= 0:
            raise ValueError("lambda must be positive")
        self.points = np.asarray(points, dtype=float)
        self.weights = np.asarray(weights, dtype=float)
        self.candidates = np.asarray(candidates, dtype=float)
        if len(self.points) != len(self.weights):
            raise ValueError("need one weight per population point")
        self.lam = float(lam)
        self.m = len(self.candidates)
        # dist[i, j] = distance from person i to candidate j (computed once)
        diff = self.points[:, None, :] - self.candidates[None, :, :]
        self.dist = np.sqrt((diff ** 2).sum(axis=2))
        self.evaluations = 0

    def cost(self, sol):
        """Total cost of a boolean solution vector. Empty set is infeasible."""
        self.evaluations += 1
        k = int(sol.sum())
        if k == 0:
            return math.inf
        nearest = self.dist[:, sol].min(axis=1)
        return float(self.weights @ nearest) + self.lam * k

    def travel_stats(self, sol):
        """(weighted total distance, mean distance per person, worst distance)."""
        nearest = self.dist[:, sol].min(axis=1)
        total = float(self.weights @ nearest)
        return total, total / self.weights.sum(), float(nearest.max())


@dataclass
class Result:
    solution: np.ndarray
    cost: float
    runtime: float
    history: list  # best cost after each iteration / generation


def random_instance(seed=0, n=100, m=100):
    """Baseline instance: uniform points in [0,100]^2, integer weights 1..10."""
    rng = np.random.default_rng(seed)
    points = rng.uniform(0, 100, (n, 2))
    weights = rng.integers(1, 11, n)
    candidates = rng.uniform(0, 100, (m, 2))
    return points, weights, candidates


def random_solution(m, rng, low=0.10, high=0.20):
    """Random solution with 10-20% of the sites selected."""
    k = int(rng.integers(max(1, int(low * m)), max(2, int(high * m) + 1)))
    sol = np.zeros(m, dtype=bool)
    sol[rng.choice(m, k, replace=False)] = True
    return sol


def neighbor(sol, rng):
    """One random move: add a site, remove a site, or swap (equal chance)."""
    new = sol.copy()
    on = np.flatnonzero(sol)
    off = np.flatnonzero(~sol)
    move = rng.integers(3)
    if move == 0 and len(off):                      # add
        new[rng.choice(off)] = True
    elif move == 1 and len(on) > 1:                 # remove
        new[rng.choice(on)] = False
    elif len(on) and len(off):                      # swap
        new[rng.choice(on)] = False
        new[rng.choice(off)] = True
    return new


def hill_climbing(problem, rng, max_iter=500, neighbors=30):
    """Each iteration samples some neighbours and moves to the best one if it
    improves. Stops at max_iter or after 20 iterations without improvement."""
    start = time.perf_counter()
    cur = random_solution(problem.m, rng)
    cur_cost = problem.cost(cur)
    history = [cur_cost]
    stuck = 0
    for _ in range(max_iter):
        cands = [neighbor(cur, rng) for _ in range(neighbors)]
        costs = [problem.cost(c) for c in cands]
        best = int(np.argmin(costs))
        if costs[best] < cur_cost:
            cur, cur_cost = cands[best], costs[best]
            stuck = 0
        else:
            stuck += 1
        history.append(cur_cost)
        if stuck >= 20:
            break
    return Result(cur, cur_cost, time.perf_counter() - start, history)


def simulated_annealing(problem, rng, t0=1000.0, alpha=0.95,
                        moves_per_temp=100, t_min=0.1):
    """Geometric cooling T <- alpha*T. A worse neighbour is accepted with
    probability exp(-delta / T)."""
    start = time.perf_counter()
    cur = random_solution(problem.m, rng)
    cur_cost = problem.cost(cur)
    best, best_cost = cur, cur_cost
    history = [best_cost]
    t = t0
    while t > t_min:
        for _ in range(moves_per_temp):
            cand = neighbor(cur, rng)
            cost = problem.cost(cand)
            delta = cost - cur_cost
            if delta < 0 or rng.random() < math.exp(-delta / t):
                cur, cur_cost = cand, cost
                if cost < best_cost:
                    best, best_cost = cand, cost
        history.append(best_cost)
        t *= alpha
    return Result(best, best_cost, time.perf_counter() - start, history)


def genetic_algorithm(problem, rng, pop_size=200, generations=100,
                      mutation_rate=0.05, tournament=3, elite=2):
    """Tournament selection, uniform crossover, bit-flip mutation, elitism."""
    start = time.perf_counter()
    m = problem.m
    pop = np.array([random_solution(m, rng) for _ in range(pop_size)])
    costs = np.array([problem.cost(s) for s in pop])
    history = [float(costs.min())]
    for _ in range(generations):
        order = np.argsort(costs)
        new_pop = [pop[i].copy() for i in order[:elite]]
        while len(new_pop) < pop_size:
            parents = []
            for _ in range(2):
                group = rng.integers(pop_size, size=tournament)
                parents.append(pop[group[np.argmin(costs[group])]])
            mask = rng.random(m) < 0.5
            child = np.where(mask, parents[0], parents[1])
            child ^= rng.random(m) < mutation_rate
            if not child.any():                     # repair empty solution
                child[rng.integers(m)] = True
            new_pop.append(child)
        pop = np.array(new_pop)
        costs = np.array([problem.cost(s) for s in pop])
        history.append(float(costs.min()))
    i = int(np.argmin(costs))
    return Result(pop[i], float(costs[i]), time.perf_counter() - start, history)


ALGORITHMS = {"hc": hill_climbing, "sa": simulated_annealing,
              "ga": genetic_algorithm}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--algo", choices=ALGORITHMS, default="sa")
    ap.add_argument("--lam", type=float, default=10.0, help="hospital cost")
    ap.add_argument("--seed", type=int, default=0, help="algorithm seed")
    ap.add_argument("--instance-seed", type=int, default=42)
    ap.add_argument("--input", help="JSON file with points, weights, candidates")
    ap.add_argument("--out", help="write the result to this JSON file")
    args = ap.parse_args()

    if args.input:
        with open(args.input) as f:
            d = json.load(f)
        points, weights, cands = d["points"], d["weights"], d["candidates"]
    else:
        points, weights, cands = random_instance(args.instance_seed)

    problem = Problem(points, weights, cands, args.lam)
    res = ALGORITHMS[args.algo](problem, np.random.default_rng(args.seed))
    total, mean, worst = problem.travel_stats(res.solution)
    sites = np.flatnonzero(res.solution)
    out = {
        "algorithm": args.algo, "lambda": args.lam, "cost": round(res.cost, 2),
        "num_hospitals": int(len(sites)),
        "hospital_indices": sites.tolist(),
        "hospital_coordinates": np.round(problem.candidates[sites], 2).tolist(),
        "weighted_total_distance": round(total, 2),
        "mean_distance_per_person": round(mean, 2),
        "max_distance": round(worst, 2),
        "runtime_seconds": round(res.runtime, 3),
    }
    text = json.dumps(out, indent=2)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text)
    print(text)


if __name__ == "__main__":
    main()
