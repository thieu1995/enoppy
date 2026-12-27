"""IHAOAVOA designs from sections 5.1–5.5. See https://doi.org/10.3934/mbe.2022512."""

import numpy as np

from enoppy.paper_based import ihaoavoa_2022


def test_welded_beam_table_14():
    # Xiao et al. (2022), section 5.2, https://doi.org/10.3934/mbe.2022512
    # Use the rounded IHAOAVOA vector, so its cost is only approximate.
    p = ihaoavoa_2022.WBP()
    x = [0.20573, 3.4705, 9.0366, 0.20573]
    assert np.all(p.get_cons(x) <= 0)
    np.testing.assert_allclose(p.evaluate(x), [1.7249], atol=0.0001)
    stress = 6 * 6000 * 14 / (30e6 * x[2]**2 * x[3])
    np.testing.assert_allclose(p.get_cons(x)[1:3], [stress - 30000, 14**2 * stress - 0.25])


def test_positive_diameter_spring_can_be_feasible():
    p = ihaoavoa_2022.TCSP()
    x = [0.06, 0.5, 8]
    assert (p.get_cons(x) <= 0).all()
    np.testing.assert_allclose(p.evaluate(x), [0.018])


def test_speed_reducer_issue_4():
    problem = ihaoavoa_2022.SpeedReducerProblem()
    x = [3.5, 0.7, 17.0002, 7.30091, 7.82289, 3.35022, 5.28669]
    np.testing.assert_allclose(problem.get_objs(x), [2996.89886901], rtol=1e-10)
    # The rounded design in the report slightly exceeds the second shaft stress limit.
    constraints = problem.get_cons(x)
    assert np.isfinite(constraints).all()
    np.testing.assert_allclose(constraints[5], 5.830431675e-7)
    np.testing.assert_allclose(problem.evaluate(x), [3055.20318576], rtol=1e-9)


def test_paper_specific_bounds_and_constraint_offset():
    # Sections 5.3 and 5.4 of Xiao et al. use different constants from PDO.
    assert ihaoavoa_2022.SRP().lb[4] == 7.8
    np.testing.assert_allclose(ihaoavoa_2022.CBP().get_cons([5] * 5), [-0.08])


def test_rolling_bearing_angles():
    p = ihaoavoa_2022.REBP()
    x = [135, 21, 15, 0.53, 0.53, 0.45, 0.65, 0.33, 0.06, 0.7]
    np.testing.assert_allclose(p.get_cons(x)[0], 1.51770138424)
    x[1] = (p.D - p.d) / 6
    assert np.isfinite(p.get_cons(x)).all()
