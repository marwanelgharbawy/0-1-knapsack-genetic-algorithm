"""Fractional knapsack relaxation and exact 0/1 branch and bound."""

from fractions import Fraction


def fractional_relaxation(weights, values, capacity, order, fixed):

    # initialization
    n = len(weights)
    x = [Fraction(0) for _ in range(n)]
    remaining = capacity
    bound = Fraction(0)

    # applying the branching constraints first
    for i, decision in fixed.items():
        x[i] = Fraction(decision)
        remaining -= weights[i] * decision
        bound += values[i] * decision

    # return if infeasible
    if remaining < 0:
        return None, None

    # solving the remaining continuous LP by fractional knapsack
    for i in order:
        if i in fixed:
            continue
        if remaining == 0:
            break
        if values[i] <= 0:
            break

        # select complete item
        if weights[i] <= remaining:
            x[i] = Fraction(1)
            remaining -= weights[i]
            bound += values[i]

        # select fraction of an item
        else:
            x[i] = Fraction(remaining, weights[i])
            bound += values[i] * x[i]
            break

    return bound, x


def branch_and_bound(weights, values, capacity):
    n = len(weights)
    order = sorted(
        range(n),
        key=lambda i: Fraction(values[i], weights[i]),
        reverse=True
    )

    # initialize lower bound and search tree
    optimal_value = 0
    best_binary_solution = [0] * n

    # stack containing the subproblems still need to be solved
    stack = [{}]


    while stack:
        fixed = stack.pop()
        ub, x = fractional_relaxation(weights, values, capacity, order, fixed)

        # infeasible solution
        if ub is None:
            continue

        # lower than optimal solution
        if ub <= optimal_value:
            continue

        # searches for the fractional variable
        fractional = next((i for i in order if 0 < x[i] < 1), None)


        if fractional is None:
            optimal_value = int(ub)
            best_binary_solution = [int(xi) for xi in x]
            continue

        # create 2 branches with 0 path and another one with 1
        stack.append({**fixed, fractional: 0})
        stack.append({**fixed, fractional: 1})

    return best_binary_solution, optimal_value
