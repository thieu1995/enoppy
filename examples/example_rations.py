"""Evaluate a beef mix and solve three dairy rations with SciPy.

The feed tables and targets come from section 2.6 of the CEC 2020 report.
https://github.com/P-N-Suganthan/2020-RW-Constrained-Optimisation
"""

import numpy as np
from scipy.optimize import linprog

from enoppy import cec


def inspect_beef():
    problem = cec.get_problem(2020, "RC52")
    x = np.zeros(problem.n_dims)
    # Zero-based indices in the order of the CEC ingredient table.
    x[[16, 18, 35, 47, 50, 55, 58]] = [2.8, 1.4, 3.38987801364, 1.71636776312, 3.9505512872, 0.17630109437, 0.56690184167]
    print("RC52 ingredient cost", problem.get_objs(x)[0])
    print("Dry matter error", problem.get_eq_cons(x)[0])
    print("Paired lower and upper residuals", problem.get_ineq_cons(x).reshape(7, 2))
    assert problem.get_cons(x).max() < 1e-9  # rounded ingredients


def optimize_dairy(code):
    problem = cec.get_problem(2020, code)
    # The equality vector is A @ x - b. Evaluate the zero mix and the 64
    # individual ingredients to recover the LP using only the public API.
    target = -problem.get_eq_cons(np.zeros(problem.n_dims))
    ingredients = np.eye(problem.n_dims)
    nutrients = np.column_stack([problem.get_eq_cons(x) + target for x in ingredients])
    prices = np.array([problem.get_objs(x)[0] for x in ingredients])

    # The competition allows a small tolerance on either side of the target.
    # Reserve 1e-9 to keep floating-point round-off inside that tolerance.
    matrix = np.vstack((nutrients, -nutrients))
    limits = np.r_[target, -target] + problem.epsilon - 1e-9
    result = linprog(prices, A_ub=matrix, b_ub=limits, bounds=problem.bounds, method="highs")
    assert result.success, result.message
    assert np.all(problem.get_cons(result.x) <= 0)
    used = np.flatnonzero(result.x > 0)
    print(code, "cost", problem.evaluate(result.x)[0])
    print("Ingredient indices", used, "amounts", result.x[used])


if __name__ == "__main__":
    inspect_beef()
    for case in ("RC55", "RC56", "RC57"):
        optimize_dairy(case)
