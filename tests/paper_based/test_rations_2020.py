"""Check CEC diets against ingredient rows, feasible mixes and published costs.

See CEC 2020, section 2.6 and Table 3, https://github.com/P-N-Suganthan/2020-RW-Constrained-Optimisation.
"""

import numpy as np
import pytest
from scipy.optimize import linprog

from enoppy import cec
from enoppy.paper_based import design_2020


@pytest.mark.parametrize("cls", [design_2020.BeefRationProblem, design_2020.DairyRationProblem])
def test_bad_ration(cls):
    with pytest.raises(ValueError, match="case"):
        cls(case=5)


def test_one_ingredient_and_empty_beef_ration():
    p = design_2020.RC51()
    assert (p.n_dims, p.n_ineq_cons, p.n_eq_cons) == (59, 14, 1)
    assert np.isposinf(p.evaluate(p.lb)[0])
    x = p.lb.copy()
    x[0] = 2
    np.testing.assert_allclose(p.get_objs(x), [400])
    np.testing.assert_allclose(p.get_eq_cons(x), [1.2 - 6.9])
    np.testing.assert_allclose(p.get_ineq_cons(x), [
        1.09 - 0.0498, 0.0498 - 2.17, 4.87 - 0.588, 0.588 - 5.2, 0.043 - 0.0046, 0.0046 - 0.086,
        0.023 - 0.0024, 0.0024 - 0.046, 0.295 - 1, 1 - 0.36, 0.3 - 0.4, 0.4 - 0.4712, 9.2, -11.5,
    ])


def test_rc51_dry_matter_lower_bound():
    # The concentrate minimum, roughage minimum and moisture maximum
    # already imply more dry matter than the allowed target plus tolerance.
    p = design_2020.RC51()
    for ingredient in np.eye(59):
        dry = p.get_eq_cons(ingredient)[0] + 6.9
        moisture = p.get_ineq_cons(ingredient)[11] + 0.4712
        assert dry + moisture >= 1 - 1e-14
    assert 9.2 * (1 - 0.4712) / (1 - 0.295) > 6.9 + p.epsilon


@pytest.mark.parametrize("code, indices, amounts, price", [
    ("RC52", [16, 18, 35, 47, 50, 55, 58],
     [2.8, 1.4, 3.38987801364, 1.71636776312, 3.9505512872, 0.17630109437, 0.56690184167], 3348.98624977),
    ("RC53", [12, 36, 37, 39, 50, 54],
     [1.07759562842, 7.44596046686, 0.74858224482, 0.84044673904, 2.47124452657, 0.0937660227], 4998.05011433),
    ("RC54", [12, 36, 47, 52, 53, 54, 58],
     [2.49, 6.45948437965, 0.0017484581, 0.01517391146, 0.92458264771, 0.03860881607, 0.030401787], 4241.33975383),
])
def test_feasible_beef_mixes(code, indices, amounts, price):
    # Sparse LP solutions for exact dry matter balance. Rounding the amounts
    # can leave a residual of a few units in the last decimal place.
    p = cec.get_problem(2020, code)
    x = np.zeros(59)
    x[indices] = amounts
    np.testing.assert_allclose(p.get_objs(x), [price])
    np.testing.assert_allclose(p.get_eq_cons(x), 0, atol=1e-10)
    assert np.max(p.get_ineq_cons(x)) < 1e-10


@pytest.mark.parametrize("code, target, cost", [
    ("RC55", [25.67, 0.0218, 0.062, 0.034, 0.021, 0.999], 6696.4145128),
    ("RC56", [65.24, 0.066, 0.159, 0.103, 0.052, 2.644], 14746.5015568),
    ("RC57", [30.05, 0.0259, 0.077, 0.096, 0.025, 1.214], 3213.2917019),
])
def test_dairy_cost_at_competition_tolerance(code, target, cost):
    p = cec.get_problem(2020, code)
    assert (p.n_dims, p.n_ineq_cons, p.n_eq_cons) == (64, 0, 6)
    np.testing.assert_allclose(-p.get_eq_cons(p.lb), target)
    prices = np.array([p.get_objs(x)[0] for x in np.eye(64)])
    nutrients = np.column_stack([p.get_eq_cons(x) + target for x in np.eye(64)])
    np.testing.assert_allclose(nutrients[:, 0], [0, 0.0047, 0.0454, 0.0022, 0.0008, 0.2956])
    result = linprog(prices, np.vstack((nutrients, -nutrients)), np.r_[target, -np.array(target)] + p.epsilon,
                     bounds=p.bounds, method="highs")
    assert result.success and np.max(p.get_cons(result.x)) < 1e-8
    # RC55 and RC57 also match the report's best-known costs. For RC56
    # use the LP result, which improves on the reported heuristic solution.
    assert result.fun == pytest.approx(cost, rel=1e-7)
