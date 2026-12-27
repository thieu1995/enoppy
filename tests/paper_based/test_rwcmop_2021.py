"""Cross-checks for the expanded CEC 2021 selection.

Reference https://doi.org/10.1016/j.swevo.2021.100961
"""

import numpy as np
import pytest

from enoppy.paper_based import fsm_cmo_2026, rwcmop_2021 as mo, rwco_2020


def test_suite_numbering():
    cases = [getattr(mo, f"RCM{i:02}")() for i in range(1, 36)]
    assert [p.n_dims for p in cases] == [4, 5, 3, 4, 4, 7, 4, 7, 4, 2, 3, 4, 7, 5, 3, 2, 6, 3, 10, 4, 6, 9, 6, 9, 2, 3, 3, 7, 7, 25, 25, 25, 30, 30, 30]
    for i in (2, 3, 4, 5, 6, 7, 9, 11, 14, 17, 18, 25, 26, 28):
        assert type(cases[i - 1]) is getattr(fsm_cmo_2026, f"RCM{i:02}")


def test_vessel_codes_and_volume():
    p = mo.RCM01()
    x = p.amend_position([15.5, 8.3, 40, 100])
    np.testing.assert_allclose(p.get_objs(x), [1.7781 * 1600 + 0.6224 * 800 + 316.61 + 19.84 * 40, -np.pi * 1600 * (100 + 160 / 3)])
    np.testing.assert_allclose(p.get_cons(x), [0.00954 * 40 - 0.5, 0.0193 * 40 - 1])


def test_impact_response_surfaces():
    p = mo.RCM08()
    x = np.array([0.9, 0.81, 0.9, 0.9, 1.575, 0.72, 0.72])
    np.testing.assert_allclose(p.get_objs(x), [40.4660142, 4.13149, 12.36044625])
    np.testing.assert_allclose(p.get_cons(x)[[0, 1, 7]], [-0.11933282, -0.110553692, 0.13149])
    assert p.n_cons == 9


def test_plane_truss_and_beams():
    p = mo.RCM10()
    x = np.ones(2)
    np.testing.assert_allclose(p.get_objs(x), [56.6 * np.sqrt(2), 28.3 * np.sqrt(2) / 3e7])
    np.testing.assert_allclose(p.get_cons(x), [104 - 2e4, -2e4])
    beam = mo.RCM12()
    # With a zero-height web the flanges form a solid 10 by 10 square.
    solid = np.array([10, 10, 1, 5])
    np.testing.assert_allclose(beam.get_objs(solid), [100, 6])
    assert beam.get_cons(solid)[0] == pytest.approx(179)
    round_beam = mo.RCM16()
    mass, tip = round_beam.get_objs([0.02, 0.4])
    np.testing.assert_allclose(round_beam.get_objs([0.04, 0.4]), [mass * 4, tip / 16])
    assert round_beam.get_cons([0.02, 0.4])[1] == pytest.approx(tip - 0.005)


def test_shaft_limits():
    p = mo.RCM13()
    x = p.amend_position([3, 0.74, 21.3, 7.7, 7.7, 3.3, 5.2])
    np.testing.assert_allclose(p.get_objs(x), [3623.50487466, 1148.53809461, 892.93128751])
    np.testing.assert_allclose(p.get_cons(x)[-2:], p.get_objs(x)[1:] - [1300, 1100])
    assert p.get_cons(x)[-1] == pytest.approx(mo.RCM06().get_cons(x)[-1] - 250)


def test_batch_plant_bins_and_capacity():
    p = mo.RCM19()
    x = p.amend_position([0.51, 1.5, 2.5, 500, 900, 1000, 10, 8, 200, 100])
    assert x[:3].tolist() == [1, 2, 3]
    np.testing.assert_allclose(p.get_objs(x)[1:], [31200, 3600])
    np.testing.assert_allclose(p.get_cons(x)[:4], [-2400, 300, 300, 100])


def test_train_regression_and_windows():
    p = mo.RCM21()
    x = np.array([1.46, 2.9, 1.46, 1.46, 1.46, 1.46])
    np.testing.assert_allclose(p.get_objs(x), [1.309312976938, 22.287071523013], rtol=1e-11)
    np.testing.assert_allclose(p.get_cons(x).reshape(2, 2).sum(axis=1), [-5, -28])


def test_process_balance_reuse():
    pool = mo.RCM22()
    x = np.arange(1, 10, dtype=float)
    assert pool.get_objs(x).sum() == rwco_2020.HaverlyPoolingProblem().get_objs(x)[0]
    np.testing.assert_allclose(pool.get_eq_cons(x), [8, -11, -12, 122])
    p = mo.RCM23()
    x = np.array([0.2, 0.5, 0.6, 0.3, 1, 4])
    np.testing.assert_allclose(p.get_objs(x), [-0.3, 3])
    np.testing.assert_allclose(p.get_eq_cons(x), rwco_2020.ReactorNetworkDesignProblem().get_eq_cons(x)[[0, 2, 1, 3]])
    assert p.get_cons(x)[-1] == -1
    heat = mo.RCM24()
    x = np.array([1, 2, 30, 10, 10000, 50, 250, 500, 850])
    np.testing.assert_allclose(heat.get_objs(x), [35 * (1 + 2**0.6), 1970, 10000])
    np.testing.assert_allclose(heat.get_eq_cons(x)[:4], [-1499970, -490000, -999970, -490000])
    assert np.isfinite(heat.get_eq_cons(heat.lb)).all()


def test_process_binary_decisions():
    p = mo.RCM27()
    x = p.amend_position([0.5, -1.2, 0.5])
    np.testing.assert_allclose(p.get_objs(x), [0.1, -0.5])
    np.testing.assert_allclose(p.get_cons(x), [1.2 - np.exp(0.3), -1.1, -0.7])
    p = mo.RCM29()
    x = p.amend_position([1, 2, 3, -0.49, 0.49, 0.5, 1.49])
    np.testing.assert_allclose(p.get_objs(x), [2 - np.log(2.000001), 0])
    np.testing.assert_allclose(p.get_cons(x), [2, 9.5, -0.2, 0.2, 1.5, 0.8, 2.36, 5.75, 4.36])
