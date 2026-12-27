"""Evaluate the extended CEC design catalogue and find feasible beam trade-offs.

Single-objective suite https://github.com/P-N-Suganthan/2020-RW-Constrained-Optimisation
Multi-objective suite https://doi.org/10.1016/j.swevo.2021.100961
"""

import numpy as np

from enoppy.paper_based import design_2020 as rw
from enoppy.paper_based import rwcmop_2021 as mo


def show_design(code, problem, candidate):
    design = problem.amend_position(candidate)
    residuals = problem.get_cons(design)
    objectives = problem.get_objs(design)
    violation = np.maximum(0, residuals).sum()
    print(code, problem.name, objectives, "violation", violation)
    # Pass the original candidate to evaluate. The default score includes a penalty.
    np.testing.assert_allclose(problem.evaluate(candidate), objectives + problem.w * violation)


def catalogue():
    rng = np.random.default_rng(2022)
    for suite, prefix, numbers in [(rw, "RC", [*range(25, 34), *range(44, 51)]), (mo, "RCM", range(1, 36))]:
        for number in numbers:
            code = f"{prefix}{number:02d}"
            problem = getattr(suite, code)()
            candidate = rng.uniform(problem.lb, problem.ub)
            if isinstance(problem, rw.InverterProblem):
                # Sort before checking the minimum gap of one millionth of a degree.
                candidate.sort()
            show_design(code, problem, candidate)


def beam_tradeoffs():
    # Keep length fixed. A larger diameter adds mass but reduces tip deflection.
    beam = mo.RoundCantileverProblem()
    for diameter in np.linspace(0.01, 0.05, 9):
        x = np.array([diameter, 0.4])
        if np.all(beam.get_cons(x) <= 0):
            mass, deflection = beam.evaluate(x)
            print(f"{diameter * 1000:.0f} mm diameter, {mass:.3f} kg, {deflection * 1000:.3f} mm deflection")


if __name__ == "__main__":
    catalogue()
    beam_tradeoffs()
    angles = np.linspace(1, 89, 30)
    show_design("RC49", rw.InverterProblem(levels=11), angles)
    show_design("RCM34", mo.InverterProblem(levels=11), angles)
