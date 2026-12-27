"""Physical invariants and objective values on small CEC 2011 designs.

Reference https://github.com/P-N-Suganthan/CEC-2011--Real_World_Problems
"""

import numpy as np
import pytest

from enoppy.paper_based import real_world_2011 as rw


def test_fm_target_and_sign_symmetry():
    p = rw.FMSoundProblem()
    assert p.waveform(np.ones(6)).shape == (101,)
    for x in ([1, 5, -1.5, 4.8, 2, 4.9], [1, 5, 1.5, -4.8, -2, 4.9]):
        assert p.evaluate(x)[0] < 1e-24
    assert p.evaluate(np.zeros(6))[0] > 0


def test_cluster_pair_energy():
    p = rw.LennardJonesProblem()
    assert p.lb[:4].tolist() == [0, 0, 0, -4]
    assert p.ub[-1] == 6
    points = np.column_stack((np.linspace(-4, 5, 10), np.zeros((10, 2))))
    energy = sum((10 - k) * (k**-12 - 2 * k**-6) for k in range(1, 10))
    assert p.get_objs(points.ravel())[0] == pytest.approx(energy)
    assert np.isinf(p.evaluate(np.zeros(30))[0])


@pytest.mark.parametrize("model,alpha,beta,a,b", [("B", 3.2394, 1.3258, 3264.7, 95.373), ("C", 2.4799, 1.7322, 1830.8, 471.18)])
def test_silicon_cutoff_and_triplets(model, alpha, beta, a, b):
    p = rw.SiliconClusterProblem(model)
    # A single isolated bond with all other pair distances above cutoff.
    corners = np.array([[i, j, k] for i in (-4, 4) for j in (-4, 4) for k in (-4, 4)])
    points = np.vstack(([0, 0, 0], [2, 0, 0], corners))
    assert p.evaluate(points.ravel())[0] == pytest.approx(a * np.exp(-2 * alpha) - b * np.exp(-2 * beta))
    points[2] = [1, 1, 0]
    assert p.get_objs(points.ravel())[0] == pytest.approx(p.get_objs(points[::-1].ravel())[0])
    assert np.isinf(p.evaluate(np.zeros(30))[0])


def test_unknown_silicon_model():
    with pytest.raises(ValueError, match="model"):
        rw.SiliconClusterProblem(model="A")


def test_reactor_physics():
    catalyst = rw.CatalystBlendProblem()
    for fraction in (0.6, 0.7, 0.8, 0.9):
        outlet = catalyst.outlet([fraction])
        assert (outlet >= 0).all()
        assert outlet.sum() == pytest.approx(1, abs=1e-10)
        assert catalyst.evaluate([fraction])[0] == pytest.approx(-1000 * outlet[6])
    assert catalyst.evaluate([0.7])[0] == pytest.approx(-8.18774174)
    tank = rw.StirredTankProblem()
    assert tank.evaluate([0])[0] == pytest.approx(0.29677765)
    assert tank.evaluate([5])[0] == pytest.approx(1.8370302)


def test_radar_against_explicit_sums():
    p = rw.PolyphaseRadarProblem()
    x = np.linspace(0.1, 6.2, 20)
    correlations = []
    for lag in range(1, 41):
        terms = [np.cos(sum(x[abs(lag - j):j])) for j in range(lag // 2 + 1, 21)]
        correlations.append(sum(terms) + (0.5 if lag % 2 == 0 else 0))
    assert p.evaluate(x)[0] == pytest.approx(max(correlations))
    assert p.evaluate(np.zeros(20))[0] == 20


def test_parallel_lines_and_dc_flow():
    p = rw.TransmissionExpansionProblem()
    assert p.amend_position([0, 1, 1.1, 2, 2.9, 14.5, 15]).tolist() == [1, 1, 2, 2, 3, 15, 15]
    x = p.amend_position(p.lb)
    assert p.get_objs(x)[0] == 30 + 7 * 40
    limits = p.get_cons(x)
    # Bus 6 exports 5.45 per unit via one line of capacity 1.
    assert limits[6] == pytest.approx(4.45)
    np.testing.assert_allclose(limits[7:14], limits[0])
    assert limits[14] == 4


def test_antenna_without_a_radiation_pattern():
    # At zero excitation there are no lobes to compare. Exercise the
    # raw objective in this limiting case outside the search box.
    p = rw.CircularAntennaProblem()
    assert np.isposinf(p.get_objs(np.zeros(12))[0])


def test_antenna_conjugate_pairs():
    p = rw.CircularAntennaProblem()
    x = np.r_[np.ones(6), np.zeros(6)]
    assert p.gain(x, [np.pi])[0] == pytest.approx(12)
    assert p.evaluate(x)[0] == pytest.approx(-6.80176546)
    angles = np.linspace(-np.pi, np.pi, 25)
    phases = np.deg2rad(np.arange(6) * 27)
    positions = np.arange(12) * np.pi / 6
    x[6:] = np.rad2deg(phases)
    phase = 6 * (np.cos(angles[:, None] - positions) - np.cos(np.pi - positions)) + np.r_[phases, -phases]
    np.testing.assert_allclose(p.gain(x, angles), abs(np.exp(1j * phase).sum(axis=1)), atol=1e-12)
