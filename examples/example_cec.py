"""Evaluate a reproducible trial design for every CEC engineering case.

The case index and source archives are listed in docs/source/pages/cec.rst.
"""

import numpy as np

from enoppy import cec


def evaluate_suite(year):
    codes = cec.problem_ids(year)
    print(f"CEC {year} has {len(codes)} cases")
    for code in codes:
        # Return raw objectives and residuals together, without a scalar penalty.
        problem = cec.get_problem(year, code, f_penalty=lambda f, c: (f, c))
        # The exact midpoint is singular in some cases, e.g. a zero AC voltage.
        weights = np.linspace(0.55, 0.4, problem.n_dims)
        x = problem.lb + weights * (problem.ub - problem.lb)
        objectives, residuals = problem.evaluate(x)
        assert np.isfinite(objectives).all() and np.isfinite(residuals).all()
        violation = np.maximum(0, residuals).sum()
        print(f"{code:6} D={problem.n_dims:3} f={objectives} total violation={violation:.6g}")


def compare_schedules():
    # F11.8–10 have identical discharge variables. Compare the same schedule
    # under the three models, keeping costs separate from physical violations.
    schedule = np.tile([8.5, 7.5, 24.5, 17.0], 24)
    for code in ("F11.8", "F11.9", "F11.10"):
        problem = cec.get_problem(2011, code)
        violations = np.count_nonzero(problem.get_cons(schedule) > 0)
        print(code, "fuel cost", problem.get_objs(schedule)[0], "violated constraints", violations)


if __name__ == "__main__":
    for competition in (2011, 2020, 2021):
        evaluate_suite(competition)
    compare_schedules()
