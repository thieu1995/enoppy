"""Regression values and individual balance equations on the CEC networks.

The networks use FunctionPS tables and CEC2021_func.m, distributed at
https://github.com/P-N-Suganthan/2020-RW-Constrained-Optimisation and
https://github.com/P-N-Suganthan/2021-RW-MOP.
"""

import numpy as np
import pytest

from enoppy import cec
from enoppy.paper_based import power_systems as power


# A nonuniform design exercises all admittance, load and droop tables. Include
# the norm of the entire equality vector as well as each objective in CEC order.
@pytest.mark.parametrize("code, dims, equalities, objectives, norm", [
    ("RC34", 118, 108, [20.35549844], 42.44195196),
    ("RC35", 153, 148, [1221.79759025], 1368.56022111),
    ("RC36", 158, 148, [945.18405934], 1369.57979584),
    ("RC37", 126, 116, [2.96388809], 20.06074374),
    ("RC38", 126, 116, [15.58009399], 20.06074374),
    ("RC39", 126, 116, [19.49891006], 20.06074374),
    ("RC40", 76, 76, [874447.32001145], 1900.25076180),
    ("RC41", 74, 74, [23023.18180805], 1342.74076973),
    ("RC42", 86, 76, [165.61543920], 3022.99020282),
    ("RC43", 86, 76, [510.58025768], 3022.99020282),
    ("RCM36", 28, 24, [241.06695488, 842.97136644], 85.27887088),
    ("RCM37", 28, 24, [241.06695488, 1217.14149853], 85.27887088),
    ("RCM38", 28, 24, [1217.14149853, 842.97136644], 85.27887088),
    ("RCM39", 28, 24, [241.06695488, 842.97136644, 1217.14149853], 85.27887088),
    ("RCM40", 34, 26, [4.99016006, -14.83421211], 2.14376698),
    ("RCM41", 34, 26, [4.99016006, -14.83421211, 10.59255115], 2.14376698),
    ("RCM42", 34, 26, [4.99016006, 10.59255115], 2.14376698),
    ("RCM43", 34, 26, [3.83189918, 4.99016006], 2.14376698),
    ("RCM44", 34, 26, [3.83189918, 4.99016006, 16.10439912], 2.14376698),
    ("RCM45", 34, 26, [3.83189918, 4.99016006, 10.59255115], 2.14376698),
    ("RCM46", 34, 26, [3.83189918, 4.99016006, 16.10439912, 10.59255115], 2.14376698),
    ("RCM47", 18, 12, [49.55488721, 572.66386172], 5061.50411305),
    ("RCM48", 18, 12, [49.55488721, 4.27798590], 5061.50411305),
    ("RCM49", 18, 12, [49.55488721, 572.66386172, 4.27798590], 5061.50411305),
    ("RCM50", 6, 1, [42361.23592032, 550.08461705], 408.15350435),
])
def test_network_cases(code, dims, equalities, objectives, norm):
    p = cec.get_problem(2021 if code.startswith("RCM") else 2020, code)
    assert (p.n_dims, p.n_eq_cons, p.n_ineq_cons, p.n_objs) == (dims, equalities, 0, len(objectives))
    x = p.lb + (p.ub - p.lb) * np.linspace(0.55, 0.4, dims)
    np.testing.assert_allclose(p.get_objs(x), objectives, rtol=1e-8)
    assert np.linalg.norm(p.get_eq_cons(x)) == pytest.approx(norm, rel=1e-8)


@pytest.mark.parametrize("cls", [
    power.DistributionSizingProblem, power.OptimalPowerFlowProblem, power.MicrogridProblem,
    power.PhasePlanningProblem, power.MultiObjectivePowerFlowProblem, power.DroopPlanningProblem,
])
def test_invalid_case(cls):
    with pytest.raises(ValueError, match="case"):
        cls(case=0)


def test_pricing_balance_and_cost_recovery():
    p = cec.get_problem(2011, "F9")
    assert (p.n_dims, p.n_eq_cons, p.n_ineq_cons) == (126, 27, 0)
    supply = np.array([1.459, 0.441, 0.191, 0.053, 0.099, 0.091])
    demand = np.array([0.217, 0.024, 0.026, 0.892, 0.128, 0.250, 0.058, 0.087, 0.062, 0.082, 0.035,
                       0.065, 0.032, 0.095, 0.022, 0.025, 0.032, 0.087, 0.035, 0.024, 0.056])
    np.testing.assert_allclose(p.get_eq_cons(p.lb), -np.r_[supply, demand])
    x = (np.outer(supply, demand) / supply.sum()).ravel()
    assert np.all((p.lb <= x) & (x <= p.ub))
    np.testing.assert_allclose(p.get_eq_cons(x), 0, atol=1e-14)
    generation, load = p.tariffs(x)
    np.testing.assert_allclose(generation, [31.26439764, 30.59399141, 28.603259, 32.40431955, 64.97834079, 66.98850147])
    assert generation @ supply == pytest.approx(load @ demand)
    np.testing.assert_allclose(p.evaluate(x), [78.02144231])
    np.testing.assert_allclose(p.get_objs(p.ub / 2), [144192.93923963])
    np.testing.assert_allclose(p.get_objs(p.lb), [162577.09217355])


def test_hydrothermal_valve_ripple_and_forbidden_intervals():
    p = cec.get_problem(2011, "F11.10")
    assert (p.n_dims, p.n_eq_cons, p.n_ineq_cons) == (96, 4, 432)
    zones = cec.get_problem(2011, "F11.9")
    x = np.tile([8.5, 7.5, 24.5, 17], 24)
    np.testing.assert_allclose(p.get_cons(x), zones.get_cons(x))
    np.testing.assert_allclose(p.get_ineq_cons(x)[-96:], np.tile([0.5, 0.5, 2.5, 1], 24))
    # Recover hourly thermal generation from the lower capacity residuals.
    thermal = 500 - p.get_ineq_cons(x)[288:312]
    ripple = np.abs(700 * np.sin(0.085 * (500 - thermal))).sum()
    assert ripple > 0
    np.testing.assert_allclose(p.get_objs(x), zones.get_objs(x) + ripple)


def test_generator_location_and_voltage_sensitive_demand():
    p = power.DistributionSizingProblem(36)
    x = np.zeros(158)
    x[:37] = 0.8
    x[148] = 0.2
    x[-1] = 0.1
    _, _, active, reactive = np.split(p.get_eq_cons(x), 4)
    assert active[0] == pytest.approx(0.1 * 0.8**0.92)
    assert reactive[0] == pytest.approx(0.06 * 0.8**4.04)
    np.testing.assert_allclose(active[-5:], [-0.2, 0, 0, 0, 0])
    np.testing.assert_allclose(reactive[-5:], [0, 0, 0, 0, -0.1])
    x[1] = 0
    assert np.flatnonzero(np.isinf(p.get_eq_cons(x))).tolist() == [1, 38]
    assert np.isposinf(p.evaluate(x)[0])


def test_microgrid_objective_matches_current_mismatch():
    for case in (40, 41):
        p = power.MicrogridProblem(case)
        x = np.r_[np.ones(37) * 0.93, np.zeros(37)]
        if case == 40:
            x = np.r_[x, 0.99, 0.97]
        ir, ii = np.split(p.get_eq_cons(x), 2)
        voltage = np.full(len(ir), 0.93)
        if case == 40:
            voltage[0] = 0.97001
        expected = np.sum(voltage**2 * (ir**2 + ii**2))
        np.testing.assert_allclose(p.get_objs(x), [expected])


def test_droop_reference_frequency_and_flat_voltage():
    # Equal complex voltages force every line current to zero. At rated
    # frequency and voltage, the only nonzero injections are the two loads.
    p = power.DroopPlanningProblem(49)
    x = np.r_[np.ones(5), np.zeros(5), 1, 1 - 1e-5, np.arange(6) * 100]
    demand = np.array([0.16138989835002382, 0, 0.21451873678268588, 0, 0, 0])
    reactive = np.array([0.10680528035555388, 0, 0.15161777012574437, 0, 0, 0])
    np.testing.assert_allclose(p.get_eq_cons(x), np.r_[demand, -reactive], atol=1e-12)
    np.testing.assert_allclose(p.get_objs(x), [-demand.sum(), -reactive.sum(), 0], atol=1e-12)


def test_dispatch_with_transmission_loss():
    p = power.EnvironmentalDispatchProblem()
    np.testing.assert_allclose(p.get_objs(p.lb), [20366.3085, 199.57705])
    np.testing.assert_allclose(p.get_objs(p.ub), [71015.225, 1470.7874])
    np.testing.assert_allclose(p.get_eq_cons(p.lb), [-859.914975])
    np.testing.assert_allclose(p.get_eq_cons(p.ub), [90.745775])
