"""Exercise every CEC case, including non-default variants and old paper aliases."""

import numpy as np
import pytest

from enoppy import cec
from enoppy.paper_based import design_2020, rwco_2020, rwcmop_2021


CASES = {
    2011: [f"F{i}" for i in range(1, 11)] + [f"F11.{i}" for i in range(1, 11)] + ["F12", "F13"],
    2020: [f"RC{i:02d}" for i in range(1, 58)],
    2021: [f"RCM{i:02d}" for i in range(1, 51)],
}


@pytest.mark.parametrize("year", CASES)
def test_ids(year):
    assert cec.problem_ids(year) == tuple(CASES[year])


@pytest.mark.parametrize("year, code", [(year, code) for year, codes in CASES.items() for code in codes])
def test_evaluate_all_cases(year, code):
    problem = cec.get_problem(year, code, f_penalty=lambda f, c: (f, c))
    x = problem.lb + np.linspace(0.55, 0.4, problem.n_dims) * (problem.ub - problem.lb)
    original = x.copy()
    f, c = problem.evaluate(x)
    np.testing.assert_array_equal(x, original)
    assert f.shape == (problem.n_objs,) and np.all(np.isfinite(f))
    assert c.shape == (problem.n_cons,) and np.all(np.isfinite(c))
    assert problem.n_cons == problem.n_ineq_cons + problem.n_eq_cons
    if year != 2021:
        assert len(f) == 1
    else:
        assert len(f) >= 2
    other = cec.get_problem(year, code)
    assert other.n_fe == 0
    np.testing.assert_allclose(other.evaluate(x), f + other.w * np.maximum(0, c).sum())


@pytest.mark.parametrize("year, code", [(2000, "F1"), (2011, "F11"), (2011, 11.1), (2020, "RC00"), (2021, "RC51")])
def test_bad_lookup(year, code):
    with pytest.raises(ValueError, match="Unknown CEC"):
        cec.get_problem(year, code)


def test_paper_and_competition_numbering():
    assert (design_2020.RC03, design_2020.RC04, design_2020.RC05, design_2020.RC06) == (
        rwco_2020.p6, rwco_2020.p7, rwco_2020.p3, rwco_2020.p4)
    paper, case = rwco_2020.p5(), design_2020.RC07()
    np.testing.assert_array_equal(case.ub[:6], [35, 90, 90, 140, 90, 35])
    np.testing.assert_array_equal(paper.ub[:6], [150] * 6)
    x = case.ub / 2
    h = paper.get_eq_cons(x)
    np.testing.assert_allclose(case.get_eq_cons(x), np.r_[h[:27], h[30:], h[27:30]])


def test_competition_reactor_and_batch_variants():
    reactor = design_2020.RC11()
    assert reactor.n_dims == 7 and rwco_2020.p11().n_dims == 8
    x = reactor.amend_position([14, 0, 10, 0, 0.6, 0.4, 14])
    np.testing.assert_allclose(reactor.get_objs(x), [147.5])
    np.testing.assert_allclose(reactor.get_ineq_cons(x), [0, 0, -6, 0])
    assert rwcmop_2021.RCM28().get_ineq_cons(x)[0] == -1e-6
    batch = design_2020.RC14()
    assert batch.n_cons == 10 and rwco_2020.p14().n_cons == 13
    x = batch.amend_position([1.5, 2.8, 1.4, 600, 800, 900, 12, 8, 110, 75])
    np.testing.assert_allclose(batch.get_objs(x), rwcmop_2021.RCM19().get_objs(x)[:1])
    np.testing.assert_allclose(batch.get_ineq_cons(x)[1:], [-80, -20, -235, -16, -16, -4, 0, -20, -4])
