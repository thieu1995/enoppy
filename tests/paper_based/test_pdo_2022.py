import numpy as np

from enoppy.paper_based import pdo_2022 as pdo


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
