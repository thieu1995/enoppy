"""Run a seeded MEALPY search with two weighted speed reducer objectives.

Design https://doi.org/10.1007/s00158-023-03568-y
Solver https://doi.org/10.1016/j.sysarc.2023.102871
Install the optional dependency with python -m pip install ".[examples]".
"""

import numpy as np

from enoppy.paper_based import moeosma_2023


def optimize_reducer(seed=42):
    """Return one weighted compromise found by the slime mould algorithm."""
    from mealpy import SMA, FloatVar

    reducer = moeosma_2023.SpeedReducerProblem()
    weights = [0.5, 0.5]
    # Weighting combines penalized weight and stress on their original
    # scales. A different weighting can select a different compromise.
    problem = {
        "bounds": FloatVar(lb=reducer.lb, ub=reducer.ub),
        "obj_func": reducer.evaluate,
        "minmax": "min",
        "obj_weights": weights,
        "log_to": None,
    }
    model = SMA.OriginalSMA(epoch=100, pop_size=50, pr=0.03)
    best = model.solve(problem, seed=seed)
    x = best.solution
    # Recompute the weighted score from the original encoded candidate.
    assert np.all((reducer.lb <= x) & (x <= reducer.ub))
    np.testing.assert_allclose(best.target.fitness, np.dot(weights, reducer.evaluate(x)), rtol=1e-9)
    return reducer, best


if __name__ == "__main__":
    reducer, best = optimize_reducer()
    design = reducer.amend_position(best.solution)
    print("Decoded design", design)
    print("Raw weight and stress", reducer.get_objs(design))
    print("Total violation", np.maximum(reducer.get_cons(design), 0).sum())
    print("Weighted penalized fitness", best.target.fitness)
