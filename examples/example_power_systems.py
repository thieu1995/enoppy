"""Construct feasible transfers, inspect AC equations and dispatch six units.

F9 https://github.com/P-N-Suganthan/CEC-2011--Real_World_Problems
RC36 https://github.com/P-N-Suganthan/2020-RW-Constrained-Optimisation
RCM49 and RCM50 https://github.com/P-N-Suganthan/2021-RW-MOP
"""

import numpy as np
from scipy.optimize import brentq

from enoppy import cec


def allocate_transfers():
    problem = cec.get_problem(2011, "F9")
    # At zero transfers the residuals give the negative uncommitted quantities.
    supply, demand = np.split(-problem.get_eq_cons(problem.lb), [6])
    x = (np.outer(supply, demand) / supply.sum()).ravel()
    assert np.all((problem.lb <= x) & (x <= problem.ub))
    assert np.all(problem.get_cons(x) <= 0)
    generator, load = problem.tariffs(x)
    print("Generator rates", generator)
    print("Load rates", load)
    print("Squared tariff error", problem.evaluate(x)[0])


def inspect_networks():
    # RC36 has 37 non-reference buses and five generator/capacitor pairs.
    # Start near rated voltage with zero imaginary components and injections.
    p = cec.get_problem(2020, "RC36")
    x = np.zeros(p.n_dims)
    x[:37] = 0.98
    x[148:153], x[153:] = 0.2, 0.18
    current_real, current_imag, active, reactive = np.split(p.get_eq_cons(x), 4)
    print("RC36 max current mismatch", np.hypot(current_real, current_imag).max())
    print("RC36 max power mismatch", np.hypot(active, reactive).max())

    # The six-bus microgrid uses five variable complex voltages, frequency,
    # reference voltage and two sets of three droop coefficients.
    p = cec.get_problem(2021, "RCM49")
    x = np.r_[np.full(5, 0.99), np.zeros(5), 0.995, 1 - 1e-5, [20, 25, 30], [5, 10, 15]]
    print("RCM49 raw active loss, reactive loss and voltage deviation", p.get_objs(x))
    print("RCM49 current residuals", p.get_eq_cons(x))


def dispatch_generators():
    p = cec.get_problem(2021, "RCM50")

    def outputs(fraction):
        return p.lb + fraction * (p.ub - p.lb)

    # Move every unit through the same fraction of its available range.
    # Solve the nonlinear MW balance including transmission losses.
    fraction = brentq(lambda t: p.get_eq_cons(outputs(t))[0], 0, 1)
    x = outputs(fraction)
    assert np.all(p.get_cons(x) <= 0)
    cost, emissions = p.evaluate(x)
    print("Outputs in MW", x, "loss in MW", x.sum() - 1200)
    print("Fuel cost", cost, "emissions", emissions)


if __name__ == "__main__":
    allocate_transfers()
    inspect_networks()
    dispatch_generators()
