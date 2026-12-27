"""Numerical cases for Table 19, checked against CEC2021_func.m on decoded inputs.

Reference https://doi.org/10.1016/j.swevo.2025.102222
"""

import numpy as np
import pytest

from enoppy.paper_based import fsm_cmo_2026 as fsm


@pytest.mark.parametrize("cls,x,objectives,inequalities", [
    (fsm.RCM02, [0.2, 0.3, 0.305, 0.4, 4], [-0.009809533724018, 812.8], [-1725.12, -0.1, -0.05, -0.005, -0.005]),
    (fsm.RCM03, [0.01, 0.01, 2], [0.067082039325, 4472.135955], [-0.032917960675, -95527.864045, -91055.72809]),
    (fsm.RCM04, [0.3, 5, 9, 0.4], [3.7878435, 0.007528120713], [-6605.229341987, -14444.44444444, -0.1, -681243.1772512]),
    (fsm.RCM05, [60, 90, 1500, 12], [2.4255, 4.785575048733], [-10, -0.2938428874735, -0.91564, -53683.2]),
    (fsm.RCM06, [3.55, 0.7, 17, 7.5, 8, 3.55, 5.4], [3149.813236778, 924.85304025],
     [-0.003220693598, -0.000526526598, -0.294919694046, -0.46753501289, -28.1, -6.92857142857,
      -0.071428571429, -0.275, -0.16, -375.1469597501, -52.36433925208]),
    (fsm.RCM07, [15, 20, 40, 52], [0.002333333333, 52], [-0.499663348242]),
    (fsm.RCM09, [1, 2, 3, 2], [2214.213562373, 0.034714045208], []),
    (fsm.RCM11, [0.3, 0.05, 0.06], [73450.5107, 900, 1426734.482471, 2199699.323419, 7726.66666667],
     [-0.690933333333, -1.01328, -42164.01893333, -16074.06353333, -10089.50326667, -2033.258145, -555.678866667]),
    (fsm.RCM14, [70, 90, 1.5, 500, 4], [0.588106144752, 0.014920744774],
     [0, -20, -0.950264080284, -9.991557837127, -9.830260244074, -14.98507925523, -96440, -0.014920744774]),
    (fsm.RCM17, [190, 30, 16, 10.5, 14, 0.7], [-12990.10674739, 6317.507950938, 272.411611392],
     [-1 / 3, -3.125, -0.904761904762, -1.194538592052, -1.4, -0.308082994409, -1.18581632653, -33624.86704906, -463375.132951]),
    (fsm.RCM18, [140, 60, 1.8], [1.008295879985, 1.123431247339], [-24, -12, -0.16]),
    (fsm.RCM25, [0.5, 1], [2, -1.25], [0, -0.1]),
    (fsm.RCM26, [1, np.log(2), 0], [2.69314718056, -1.69314718056], [-0.30685281944]),
    (fsm.RCM28, [12, 3, 5, 1, 1, 0, 15], [123.5, 15], [-5.000001, 1, -8, 3]),
])
def test_reference_values(cls, x, objectives, inequalities):
    p = cls()
    np.testing.assert_allclose(p.get_objs(x), objectives, rtol=1e-9)
    np.testing.assert_allclose(p.get_ineq_cons(x), inequalities, rtol=1e-9)
    if cls is fsm.RCM28:
        np.testing.assert_allclose(p.get_eq_cons(x), [0, 0.7047139043764, 0, -0.08651798513811])
    else:
        np.testing.assert_allclose(p.evaluate(x), objectives, rtol=1e-9)


def test_reactor_balances_and_cost_at_a_feasible_point():
    p = fsm.TwoReactorProblem()
    feed = 10 / (0.9 * (1 - np.exp(-2)))
    x = [feed, 0, 4, 0, 0.7, 0.1, feed]
    np.testing.assert_allclose(p.get_eq_cons(p.amend_position(x)), 0, atol=1e-12)
    np.testing.assert_allclose(p.evaluate(x), [35.5 + 5 * feed, feed])
    x[-1] += 1
    assert p.get_cons(p.amend_position(x))[2] == pytest.approx(1 - p.epsilon)


def test_discrete_search_bins():
    p = fsm.GearTrainProblem()
    np.testing.assert_equal(p.amend_position([11.51, 24.49, 24.5, 60.49]), [12, 24, 25, 60])
    assert fsm.RCM06().amend_position(fsm.RCM06().lb)[2] == 17
    assert fsm.RCM25().amend_position([0.5, 0.5])[1] == 1
    assert fsm.RCM26().amend_position([1, 0.7, -0.49])[2] == 0


@pytest.mark.parametrize("outer", [75, 76])
def test_disc_brake_invalid_radii(outer):
    p = fsm.DiscBrakeProblem()
    x = [76, outer, 1500, 12]
    assert p.get_cons(x)[0] > 0
    assert np.isposinf(p.evaluate(x)).all()
