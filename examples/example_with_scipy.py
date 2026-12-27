"""Minimize spring weight with SLSQP using explicit inequality constraints.

Design from Xiao et al. (2022), section 5.1, https://doi.org/10.3934/mbe.2022512
Solver https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.minimize.html
"""

import numpy as np
from scipy.optimize import minimize

from enoppy.paper_based import ihaoavoa_2022


def optimize_spring():
    """Solve the continuous three-variable spring model from a feasible start."""
    problem = ihaoavoa_2022.TensionCompressionSpringProblem()
    start = np.array([0.06, 0.5, 8.0])
    # SLSQP expects nonnegative inequality residuals. Pass the raw objective
    # because the optimizer already accounts for all four constraints.
    result = minimize(
        lambda x: problem.get_objs(x)[0],
        x0=start,
        method="SLSQP",
        bounds=problem.bounds,
        constraints={"type": "ineq", "fun": lambda x: -problem.get_ineq_cons(x)},
        options={"ftol": 1e-10, "maxiter": 300},
    )
    if not result.success:
        raise RuntimeError(result.message)
    assert np.all((problem.lb <= result.x) & (result.x <= problem.ub))
    assert np.all(problem.get_cons(result.x) <= 1e-7)  # numerical solver tolerance
    assert result.fun < problem.get_objs(start)[0]
    return problem, result


if __name__ == "__main__":
    spring, optimum = optimize_spring()
    print("Wire diameter, mean coil diameter, active coils", optimum.x)
    print("Raw weight", optimum.fun)
    print("Inequality residuals", spring.get_ineq_cons(optimum.x))
