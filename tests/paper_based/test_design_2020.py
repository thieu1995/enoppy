"""Numerical checks for CEC engineering design and inverter benchmarks.

Reference https://github.com/P-N-Suganthan/2020-RW-Constrained-Optimisation
"""

import numpy as np
import pytest

from enoppy.paper_based import design_2020 as rw
from enoppy.paper_based import rwcmop_2021 as mo


def test_bearing_performance_and_singular_film():
    x = np.array([6, 3, 7e-6, 9])
    single, multi = rw.RC25(), mo.RCM20()
    np.testing.assert_allclose(multi.get_objs(x), [10730.02768654, 1.1648495443e-6])
    np.testing.assert_allclose(single.get_objs(x), multi.get_objs(x)[:1])
    np.testing.assert_allclose(single.get_cons(x), multi.get_cons(x))
    assert single.get_cons(x)[5] == pytest.approx(multi.get_objs(x)[1] - 0.001)
    assert np.isposinf(multi.evaluate([6, 6, 7e-6, 9])).all()


def test_gearbox_stage_geometry_and_pitch_limits():
    p = rw.RC26()
    x = p.amend_position([10, 20, 20, 40, 25, 50, 12, 30, 1, 2, 3, 4, 1, 4, 5, 6, 7, 1, 1, 1, 1, 1])
    assert p.get_objs(x)[0] == pytest.approx(228.98898043)
    g = p.get_cons(x)
    np.testing.assert_allclose(g[[12, 16, 20, 24]], [0, -25.4, -99.06, 2.54], atol=1e-12)
    np.testing.assert_allclose(g[-2:], [-5, -5])
    for block in (g[52:68], g[68:84]):
        np.testing.assert_array_equal(block.reshape(4, 4) != 0, np.eye(4, dtype=bool))
    factor = (8.255 - 3.175) * (8.255 - 5.715) * (12.7 - 8.255)
    assert g[78] == pytest.approx((75 - 0.646 * 63.5) * factor)
    np.testing.assert_array_equal(p.get_cons(p.amend_position(p.lb))[:8], np.full(8, 1e6))


def test_frequency_modes_and_mass():
    p = rw.RC27()
    x = np.full(10, 0.001)
    assert p.get_objs(x)[0] == pytest.approx(2.77 * 9.144 * (6 + 4 * np.sqrt(2)))
    f = p.frequencies(x)
    np.testing.assert_allclose(f[:3], [4.45921069, 13.51235011, 14.35048271])
    np.testing.assert_allclose(p.get_cons(x), [7, 15, 20] / f[:3] - 1)
    assert (np.diff(f) > 0).all()
    assert (p.frequencies(2 * x) > f).all()


def test_rolling_bearing_integer_packing():
    p = rw.RC28()
    x = p.amend_position([135, 18.9, 22.5, 0.549, 0.549, 0.44, 0.64, 0.34, 0.052, 0.7])
    assert x[2] == 23
    assert p.get_objs(x)[0] == pytest.approx(66324.7148215)
    assert p.get_cons(x)[0] == pytest.approx(10.087565359)
    x[1] = 35 / 3  # Removable singularity in the original cosine law.
    assert np.isfinite(p.get_cons(x)).all()


def test_compressor_boundary_and_gear_ratio():
    p = rw.RC29()
    x = np.array([25, 2, 27, 3])
    expected = 861000 * 5 * 2 / (9 * np.sqrt(3)) + 36900 * 27 + (7.72e8 * 2**0.219 - 765.43e6) / 25
    assert p.get_cons(x)[0] == 0
    assert p.evaluate(x)[0] == pytest.approx(expected)
    assert rw.RC31().evaluate([12, 12, 24, 6.931 * 6])[0] < 1e-30


def test_spring_wire_table_and_stress():
    single, multi = rw.RC30(), mo.RCM15()
    x = single.amend_position([9.5, 1, 24.5])
    assert x.tolist() == [10, 1, 25]
    assert single.get_objs(x)[0] == pytest.approx(3 * np.pi**2 * 0.0105**2)
    x[2] = 42
    volume, stress = multi.get_objs(x)
    assert volume == single.get_objs(x)[0]
    assert stress == pytest.approx(8000 * (7 / 4 + 0.615 / 2) / (np.pi * 0.5**3))
    assert single.get_cons(x)[0] == pytest.approx(stress - 189000)
    assert multi.get_cons(x)[6] == 0


def test_himmelblau_known_solution():
    x = np.array([78, 33, 29.9952560256816, 45, 36.7758129057882])
    p = rw.RC32()
    assert p.get_objs(x)[0] == pytest.approx(-30665.538672)
    assert abs(p.get_cons(x).max()) < 1e-7


def test_topology_compliance_and_filtered_scaling():
    # Table of reference objectives in Problem-Definitions.pdf, p. 38.
    p = rw.RC33()
    assert p.evaluate(p.ub)[0] == pytest.approx(2.639346497)
    np.testing.assert_allclose(p.get_objs(p.ub / 2), 8 * p.get_objs(p.ub))
    np.testing.assert_allclose(p.get_cons(p.ub / 2), 16 * p.get_cons(p.ub))
    assert (p.get_cons(p.ub) < 0).all()


def test_wind_wakes_and_last_turbine():
    layout = np.array([[a, b] for a in range(100, 1900, 400) for b in (100, 900, 1700)], dtype=float)
    p = rw.RC44()
    assert p.evaluate(layout.ravel())[0] == pytest.approx(-4193.72104664)
    np.testing.assert_allclose(p.evaluate(layout[::-1].ravel()), p.evaluate(layout.ravel()))
    layout[-1] = layout[0]
    legacy = rw.RC44(all_pairs=False)
    assert p.get_cons(layout.ravel()).max() == 200
    assert legacy.get_cons(layout.ravel()).shape == (91,)
    assert legacy.get_cons(layout.ravel()).max() < 0
    np.testing.assert_allclose(p.get_objs(layout.ravel()), legacy.get_objs(layout.ravel()))


@pytest.mark.parametrize("index,distortion,residual", [
    (0, 0.53283177354, 0.17292748825), (1, 0.77509874898, 0.44181225548), (2, 0.54827398853, 0.19871087805),
    (3, 0.72579575619, 0.94726628382), (4, 0.56061380532, 0.99367401901), (5, 0.53562370830, 1.69575693436),
])
def test_sopwm_levels(index, distortion, residual):
    single = getattr(rw, f"RC{45 + index}")()
    multi = getattr(mo, f"RCM{30 + index}")()
    assert single.n_dims == multi.n_dims == (25 if index < 3 else 30)
    assert single.levels == multi.levels == 3 + 2 * index
    x = np.linspace(1, 89, single.n_dims)
    assert single.get_objs(x)[0] == pytest.approx(distortion)
    assert single.get_eq_cons(x)[0] == pytest.approx(residual)
    modulation = [0.32, 0.32, 0.36, 0.32, 0.3333, 0.32][index]
    np.testing.assert_allclose(multi.evaluate(x), [distortion * (index + 1), (residual + index * modulation)**2])
    assert multi.n_eq_cons == 0
    assert np.all(single.get_ineq_cons(x[::-1]) > 0)
    assert multi.get_cons(np.zeros(len(x)))[0] == pytest.approx(1e-6)


def test_invalid_level_count():
    with pytest.raises(ValueError, match="levels"):
        rw.InverterProblem(levels=4)
