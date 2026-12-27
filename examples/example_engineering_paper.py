"""Evaluate the MOEOSMA speed reducer and bulk carrier from Luo et al. (2023).

Study https://doi.org/10.1007/s00158-023-03568-y
Ship accounting https://doi.org/10.1590/S0101-74382012005000014, Appendix A
"""

import numpy as np

from enoppy.paper_based import moeosma_2023


def speed_reducer():
    """Compare two feasible designs with opposite weight and stress preferences."""
    problem = moeosma_2023.SpeedReducerProblem()
    candidates = [
        [3.55, 0.7, 17.3, 7.5, 8.0, 3.55, 5.4],
        [3.6, 0.7, 17.8, 8.0, 8.2, 3.9, 5.5],
    ]
    for candidate in candidates:
        # The optimizer sees a float. Both designs have 17 teeth after decoding.
        design = problem.amend_position(candidate)
        assert design[2] == 17 and np.all(problem.get_cons(design) <= 0)
        weight, stress = problem.evaluate(candidate)
        print("Reducer", design, f"weight={weight:.4f} stress={stress:.4f}")
    return problem.n_fe


def bulk_carrier():
    """Compute cost and cargo at 14 knots for a 5000 nautical mile route."""
    problem = moeosma_2023.BulkCarriersProblem()
    x = [190, 30, 16, 10.5, 14, 0.7]  # length, beam, depth, draft, knots, block coefficient
    assert np.all(problem.get_cons(x) <= 0)
    # The third objective is negated so that lower scores mean more cargo.
    cost, lightship, negative_cargo = problem.evaluate(x)
    print(f"Cost per tonne {cost:.3f}, lightship {lightship:.1f} t, annual cargo {-negative_cargo:.1f} t")
    return cost, lightship, -negative_cargo


if __name__ == "__main__":
    print("Reducer evaluations", speed_reducer())
    bulk_carrier()
