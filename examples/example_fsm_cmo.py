"""Run with python -m examples.example_fsm_cmo from the repository root.

The 14 cases follow Li et al., Table 19, https://doi.org/10.1016/j.swevo.2025.102222.
"""

import numpy as np

from enoppy.paper_based import fsm_cmo_2026 as fsm


def designs():
    """One feasible candidate per row of Li et al. (2026), Table 19."""
    feed = 10 / (0.9 * (1 - np.exp(-2)))
    return [
        (fsm.RCM02(), [0.2, 0.3, 0.305, 0.4, 4]),
        (fsm.RCM03(), [0.01, 0.01, 2]),
        (fsm.RCM04(), [0.3, 5, 9, 0.4]),
        (fsm.RCM05(), [60, 90, 1500, 12]),
        (fsm.RCM06(), [3.55, 0.7, 17.3, 7.5, 8, 3.55, 5.4]),
        (fsm.RCM07(), [15, 20, 40, 52]),
        (fsm.RCM09(), [1, 2, 3, 2]),
        (fsm.RCM11(), [0.3, 0.05, 0.06]),
        (fsm.RCM14(), [70, 90, 1.5, 500, 4]),
        (fsm.RCM17(), [190, 30, 16, 10.5, 14, 0.7]),
        (fsm.RCM18(), [140, 60, 1.8]),
        (fsm.RCM25(), [0.5, 1]),
        (fsm.RCM26(), [1, np.log(2), 0]),
        (fsm.RCM28(), [feed, 0, 4, 0, 1, 0, feed]),
    ]


def sample_brakes():
    """Keep the non-dominated mass/time pairs in a reproducible sample."""
    problem = fsm.DiscBrakeProblem()
    rng = np.random.default_rng(42)
    candidates = rng.uniform(problem.lb, problem.ub, size=(500, problem.n_dims))
    feasible = []
    for candidate in candidates:
        design = problem.amend_position(candidate)
        if np.all(problem.get_cons(design) <= 0):
            mass, time = problem.get_objs(design)
            feasible.append((mass, time, design))
    # With mass increasing, only a new minimum time can improve the trade-off.
    fastest = np.inf
    for mass, time, design in sorted(feasible, key=lambda row: row[:2]):
        if time < fastest:
            yield mass, time, design
            fastest = time


if __name__ == "__main__":
    for problem, candidate in designs():
        design = problem.amend_position(candidate)
        residuals = problem.get_cons(design)
        scores = problem.evaluate(candidate)
        print(problem.name, design, scores, sep=" | ")
        assert np.all(residuals <= 0)
        np.testing.assert_allclose(scores, problem.get_objs(design))

    front = list(sample_brakes())
    print("Non-dominated brake designs in this sample", len(front))
    for label, (mass, time, design) in zip(("Lightest", "Fastest"), (front[0], front[-1])):
        print(label, design, f"mass={mass:.5f}", f"time={time:.5f}")
