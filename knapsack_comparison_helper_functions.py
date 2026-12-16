"""Experiment setup, timing and verification for the GA–ILP comparison."""

import random
from collections import Counter
from itertools import accumulate
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

import knapsack_lp_helper_functions as lp
from knapsack_ga_helper_functions import run_ga


def check_solution(bits, instance, claimed_value):
    weights, values, capacity = instance
    assert len(bits) == len(weights) == len(values) and all(x in (0, 1) for x in bits)
    weight = sum(x * w for x, w in zip(bits, weights))
    value = sum(x * v for x, v in zip(bits, values))
    assert weight <= capacity and value == claimed_value
    return weight, value


def capacity_dp(instance):
    weights, values, capacity = instance
    best = [0] * (capacity + 1)
    for weight, value in zip(weights, values):
        for limit in range(capacity, weight - 1, -1):
            best[limit] = max(best[limit], best[limit - weight] + value)
    return best[capacity]


def timed(solver, *args, **kwargs):
    start = perf_counter_ns()
    result = solver(*args, **kwargs)
    return result, (perf_counter_ns() - start) / 1e6


def search_diagnostics(instance):
    # A separate untimed replay counts calls to the original relaxation.
    counts = Counter()
    solve_relaxation = lp.fractional_relaxation
    def observe(weights, values, capacity, order, fixed):
        bound, solution = solve_relaxation(weights, values, capacity, order, fixed)
        counts["nodes"] += 1
        if not fixed:
            counts["root"] = bound
        return bound, solution
    with patch.object(lp, "fractional_relaxation", observe):
        result = lp.branch_and_bound(*instance)
    return result, counts


def run_ga_trials(instance, optimum, strategy, callbacks, seeds, **settings):
    weights, values, capacity = instance
    selection, crossover, replacement = strategy
    rows = []
    for seed in seeds:
        random.seed(seed)
        (bits, history), elapsed = timed(
            run_ga, *callbacks, weights=weights, values=values, capacity=capacity, **settings
        )
        trajectory = tuple(accumulate(history, max))
        weight, value = check_solution(bits, instance, trajectory[-1])
        assert len(history) == settings["generations"] + 1
        assert all(0 <= score <= optimum for score in history)
        rows.append({
            "Selection": selection, "Crossover": crossover,
            "Replacement": replacement, "Seed": seed, "Bits": tuple(bits), "Weight": weight,
            "Value": value, "Feasible": weight <= capacity, "Gap (%)": 100 * (optimum - value) / optimum,
            "Optimal": value == optimum, "Time (ms)": elapsed, "Best so far": trajectory,
        })
    return rows


def quality(group):
    value = group["Value"]
    return {"Runs": len(value), "Worst": value.min(), "Mean": value.mean(), "Best": value.max(),
            "SD": value.std(), "Mean weight": group["Weight"].mean(),
            "Feasible (%)": 100*group["Feasible"].mean(), "Mean gap (%)": group["Gap (%)"].mean(),
            "Optimal runs": int(group["Optimal"].sum()), "Success (%)": 100*group["Optimal"].mean()}


def hit_statistics(paths, target):
    hits = [next((g for g, value in enumerate(path) if value >= target), None) for path in paths]
    observed = [g for g in hits if g is not None]
    return {"Target hits": len(observed),
            "Median first hit": np.median(observed) if observed else np.nan}
