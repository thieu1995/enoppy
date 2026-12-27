"""RWCO case numbering and numerical checks. See https://doi.org/10.1016/j.swevo.2020.100693."""

import numpy as np

from enoppy.paper_based import rwco_2020 as rwco


def test_heat_exchanger_cost_has_three_power_terms():
    x = [12000, 16000, 32000, 0.01, 0.02, 0.04, 150, 200, 200, 200, 250]
    np.testing.assert_allclose(rwco.p2().get_objs(x), [2 * 10000**0.6 + 20000**0.6])


def test_flowsheet_can_generate_a_feasible_design():
    p = rwco.p10()
    np.testing.assert_allclose(p.lb[:2], [0.2, -2.22554])
    np.testing.assert_allclose(p.ub[:2], [1, -1])
    assert (p.get_cons([0.2, -1, 0]) <= 0).all()


def test_pulley_constraints_are_flat_and_real():
    p = rwco.p23()
    x = [30, 30, 45, 45, 45]
    assert p.get_eq_cons(x).shape == (3,)
    assert p.get_cons(x).shape == (11,)
    np.testing.assert_allclose(p.get_cons(x)[3], -0.99084933917)
    assert np.isfinite(p.evaluate(p.ub)).all()


def test_exchanger_log_and_blending_stream_indices():
    exchanger = rwco.p1()
    x = exchanger.lb.copy()
    x[5:9] = [2, 300, 400, 200]
    np.testing.assert_allclose(exchanger.get_eq_cons(x)[7], 2 * np.log((100 + 1e-8) / 600) + 700)
    blending = rwco.p4()
    x = np.zeros(38)
    x[17], x[37] = 2, 0.4
    np.testing.assert_allclose(blending.get_eq_cons(x)[10], -0.8)


def test_two_reactor_mass_balance_has_feasible_solution():
    p = rwco.p11()
    feed = 10 / (0.9 * (1 - np.exp(-2)))
    x = [feed, 0, 10, 0, 4, 0, 1, 0]
    assert np.all(p.get_cons(x) <= 0)


def test_synthesis_counts_the_sixth_variable_in_the_first_limit():
    p = rwco.p12()
    x = [0.1, 0.75, 1.4, 1, 1, 1, 0]
    np.testing.assert_allclose(p.get_cons(x)[0], 0.25)
    np.testing.assert_allclose(p.evaluate(x), p.get_objs(x) + 0.25 * p.w)
    x[5] = 0
    assert np.all(p.get_cons(x) <= 0)


def test_process_design_near_cec_reference_minimum():
    p = rwco.p13()
    x = [38.7919, 27, 45, 78, 33]
    np.testing.assert_allclose(p.get_cons(x), [-600.6704368, -9.305967162813, -4.82841e-6], atol=1e-10)
    np.testing.assert_allclose(p.evaluate(x), [26887.43564542], rtol=1e-10)


def test_truss_second_stress_is_not_overwritten():
    x = [0.7, 0.3]
    denominator = np.sqrt(2) * 0.7**2 + 2 * 0.7 * 0.3
    np.testing.assert_allclose(rwco.p20().get_cons(x)[1], 0.6 / denominator - 2)


def test_clutch_brake_uses_five_integer_variables():
    p = rwco.p21()
    candidate = [70.9, 90.9, 1.9, 1000.9, 2.9]
    np.testing.assert_array_equal(p.amend_position(candidate), [70, 90, 1, 1000, 2])
    np.testing.assert_array_equal(p.amend_position(p.ub), [80, 110, 3, 1000, 9])
    np.testing.assert_allclose(p.evaluate(candidate), [0.23524245790])


def test_planetary_gear_discrete_indices_and_geometry():
    p = rwco.p22()
    x = [40, 30, 30, 25, 30, 90, 4, 1, 2]
    assert p.get_eq_cons(x)[0] == 1
    assert p.get_ineq_cons(x)[0] == 2.25 * 92.5 - p.Dmax
    np.testing.assert_allclose(p.evaluate(np.array(x) + 0.1), p.evaluate(x))
    x[2] = x[5] = 50
    assert p.get_ineq_cons(x)[7] == 1e6


def test_gripper_force_range_and_opening_limits():
    p = rwco.p24()
    assert isinstance(p, rwco.RobotGripperProblem)
    x = [145, 131, 151, 13, 107, 187, 2.72]
    np.testing.assert_allclose(p.get_cons(x), [-33.25896221, -16.74103779, -25.33010927, -24.66989073, -41038, -7832.0174, -87.0001])
    np.testing.assert_allclose(p.evaluate(x), [16.744189446])
    # This geometry has an interior force maximum.
    np.testing.assert_allclose(p.get_objs([120, 90, 120, 0, 20, 180, 2.9]), [11.50597173])
    assert p.get_objs(p.lb)[0] == 1e4
    assert p.get_cons(p.lb)[4] > 0
    # The two shortest links cannot span the fully open gripper.
    assert p._force(p.lb, 0) == p.invalid_geometry
