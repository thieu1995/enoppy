"""Cross-check rounded CNNT-PSO sections from Tables 2, 3, 7 and 9 of doi:10.3390/math8071087."""

import numpy as np
import pytest

from enoppy.paper_based import truss


@pytest.mark.parametrize("problem,sections,pounds", [
    (truss.TenBarTrussProblem(), [30.5171, 0.1, 23.1999, 15.2198, 0.1, 0.5512, 7.4574, 21.03931, 21.5310, 0.1], 5060.854),
    (truss.TenBarTrussProblem(case=2), [23.5186, 0.1, 25.2897, 14.3685, 0.1, 1.9697, 12.3894, 12.8299, 20.3371, 0.1], 4676.9239),
    (truss.TwentyFiveBarTrussProblem(), [0.01, 1.9870, 2.9935, 0.01, 0.01, 0.6839, 1.6769, 2.6622], 545.1627),
    (truss.SeventyTwoBarTrussProblem(), [1.8861, 0.5123, 0.1, 0.1, 1.2685, 0.5117, 0.1, 0.1,
                                         0.5236, 0.5171, 0.1, 0.1, 0.1565, 0.5456, 0.4103, 0.5697], 379.6148),
])
def test_published_sections(problem, sections, pounds):
    # The printed areas have four decimal places, so small violations are expected.
    x = np.array(sections)
    assert problem.get_objs(x)[0] == pytest.approx(pounds, abs=0.006)
    assert abs(problem.get_cons(x).max()) < 4e-4
    assert problem.get_cons(problem.lb).max() > 0
    assert problem.get_cons(problem.ub).max() < 0

    # Uniformly doubling all areas halves stresses and translations under fixed loads.
    x = problem.ub
    stress, movement = problem.responses(x)
    half_stress, half_movement = problem.responses(x / 2)
    np.testing.assert_allclose(half_stress, 2 * stress, atol=1e-10)
    np.testing.assert_allclose(half_movement, 2 * movement, atol=1e-10)


def test_ten_bar_loads_and_units():
    with pytest.raises(ValueError):
        truss.TenBarTrussProblem(case=3)
    p = truss.TenBarTrussProblem()
    x = np.full(10, 10.0)
    assert p.get_objs(x)[0] == pytest.approx(360 * (6 + 4 * np.sqrt(2)))
    stress, motion = p.responses(x)
    # Vertical equilibrium at the bottom right and horizontal equilibrium at the top right.
    assert 10 * (stress[0, 5] + stress[0, 8] / np.sqrt(2)) == pytest.approx(100)
    assert abs(stress[0, 1] + stress[0, 9] / np.sqrt(2)) < 1e-10
    assert motion[0, 3] < 0


def test_seventeen_bar_free_end():
    p = truss.SeventeenBarTrussProblem()
    x = np.full(17, 10.0)
    # Seven diagonals and ten horizontal/vertical members. The last joint
    # connects only to bars 13 and 14, whose forces follow from statics.
    assert p.get_objs(x)[0] == pytest.approx(0.268 * 1000 * (10 + 7 * np.sqrt(2)))
    stress, displacement = p.responses(x)
    np.testing.assert_allclose(stress[0, 12:14], [10 * np.sqrt(2), -10])
    assert displacement[0, -1] == pytest.approx(-1.659829847)
    assert p.get_cons(x).max() < 0
    assert p.get_cons(p.lb).max() > 0
