"""PDO engineering limits. See https://doi.org/10.1007/s00521-022-07530-9."""

import numpy as np

from enoppy.paper_based import pdo_2022 as pdo


def test_tubular_geometry_uses_declared_thickness_limit():
    # The four geometric constraints must be tight at their respective bounds.
    p = pdo.TCD()
    np.testing.assert_array_equal(p.get_cons(p.lb)[[2, 4]], [0, 0])
    np.testing.assert_array_equal(p.get_cons(p.ub)[[3, 5]], [0, 0])
    np.testing.assert_allclose(p.get_cons([5, 0.4])[-1], -0.5)


def test_reinforced_concrete_beam_imports_are_compatible():
    assert pdo.ReinforcedConcreteBeamProblem is pdo.RCB is pdo.ReinforcedConcreateBeamProblem
    np.testing.assert_allclose(pdo.RCB().amend_position([1.7, 32.9, 8.5]), [6.16, 32, 8.5])


def test_pressure_vessel_thickness_and_minimum_capacity():
    p = pdo.PVP()
    small = p.get_cons([1, 0.3, 41, 100])
    large = p.get_cons([1, 0.5, 41, 200])
    np.testing.assert_allclose(small[1], 0.00954 * 41 - 0.3)
    assert small[2] > 0 > large[2]
    assert p.get_cons([1, 0.5, 41, 100])[2] == small[2]


def test_compression_spring_stress_is_independent_of_coil_count():
    p = pdo.CSP()
    assert p.get_cons([0.05, 0.35, 10])[1] == p.get_cons([0.05, 0.35, 12])[1]


def test_design_bounds_and_welded_beam_constraint_count():
    p = pdo.SRD()
    assert p.bounds[2] == (17, 28)
    assert p.bounds[4] == (7.3, 8.3)
    assert pdo.WBP().n_cons == 7


def test_truss_stress_and_bulkhead_depth():
    np.testing.assert_allclose(pdo.TBTD().get_cons([1, 1])[1], 2 / (np.sqrt(2) + 2) - 2)
    np.testing.assert_allclose(pdo.CBHD().get_cons([10, 3, 5, 2])[0], -2 * 3 * (4 + 5 / 6) + 8.94 * 14)
