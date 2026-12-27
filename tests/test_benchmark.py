#!/usr/bin/env python
# Created by "Thieu" at 20:21, 30/06/2022 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

import numpy as np
import pytest

from enoppy.engineer import Engineer


def test_incomplete_problem_reports_missing_equations():
    # A missing method is only an error if its residual count is nonzero.
    p = Engineer()
    with pytest.raises(NotImplementedError, match="get_objs"):
        p.get_objs([])
    assert p.get_cons([]).size == 0
    p._n_cons = 1
    with pytest.raises(NotImplementedError, match="inequality"):
        p.get_cons([])
    p._n_eq_cons = 1
    with pytest.raises(NotImplementedError, match="equality"):
        p.get_cons([])


def test_penalty_preserves_fractional_violations_and_rejects_nonfinite_values():
    p = Engineer()
    p.w = 1.5
    np.testing.assert_allclose(p.default_penalty([1, 2], [-3, 0, 0.5]), [1.75, 2.75])
    np.testing.assert_allclose(p.default_penalty([1], []), [1])
    assert np.isposinf(p.default_penalty([1], [np.nan])).all()
    assert np.isposinf(p.default_penalty([np.nan], [])).all()


def test_invalid_candidates_are_rejected_before_evaluation():
    from enoppy.paper_based import pdo_2022

    p = pdo_2022.TBTD()
    hidden_complex = np.array([np.complex128(0.5j), 0.8], dtype=object)
    for x in (4, [1], [[1], [2]], [1, np.nan], [np.inf, 0], [1 + 1j, 2],
              np.array([0.5j, 0.8]), hidden_complex, [object(), 0], [10**500, 0]):
        with pytest.raises(ValueError):
            p.check_solution(x)
        with pytest.raises(ValueError):
            p.evaluate(x)
    assert p.n_fe == 0
    assert np.isposinf(p.evaluate([0, 0])).all()
    np.testing.assert_allclose(p.evaluate(np.array([1, 1], dtype=object)), p.evaluate([1, 1]))


def test_validation_hook_and_penalty_reset():
    from enoppy.paper_based import pdo_2022

    class CheckedTruss(pdo_2022.TBTD):
        def check_solution(self, x):
            super().check_solution(x)
            if np.any(x < self.lb):
                raise ValueError("Below the lower bound")

    p = CheckedTruss(f_penalty=lambda f, c: (f, c))
    with pytest.raises(ValueError, match="Below"):
        p.evaluate([-1, 0.5])
    f, c = p.evaluate([1, 1])
    p.check_penalty_func()
    np.testing.assert_allclose(p.evaluate([1, 1]), p.default_penalty(f, c))
    assert p.n_fe == 2


def test_label_decoding_is_independent_of_container_and_dtype():
    from enoppy.paper_based import moeosma_2023, pdo_2022

    for p, x in [(moeosma_2023.SP(), [32, 2, 5]), (pdo_2022.RCB(), [1, 30, 6])]:
        design = p.amend_position(x)
        assert design[0] == p.le.unique_labels[x[0]]
        for candidate in (x, tuple(x), np.array(x), np.array(x, dtype=float)):
            np.testing.assert_allclose(p.evaluate(candidate), p.default_penalty(p.get_objs(design), p.get_cons(design)))
            np.testing.assert_array_equal(candidate, x)
