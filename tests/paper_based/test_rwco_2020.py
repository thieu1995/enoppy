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
