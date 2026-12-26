#!/usr/bin/env python
# Created by "Thieu" at 20:21, 30/06/2022 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

import numpy as np
from enoppy.engineer import Engineer


def test_Benchmark_class():
    ndim = 10
    bounds = np.array([[-15, ] * ndim, [15, ] * ndim]).T
    problem = Engineer()
    problem._bounds = bounds

    x = np.random.uniform(problem.lb, problem.ub)

    assert len(problem.lb) == len(x)
    assert isinstance(problem.lb, np.ndarray)
    assert isinstance(problem.bounds, np.ndarray)
    assert problem.bounds.shape[0] == ndim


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
    for x in (4, [1], [[1], [2]], [1, np.nan], [np.inf, 0]):
        with np.testing.assert_raises(ValueError):
            p.evaluate(x)
    assert p.n_fe == 0
    assert np.isposinf(p.evaluate([0, 0])).all()


def test_label_decoding_is_independent_of_container_and_dtype():
    from enoppy.paper_based import moeosma_2023, pdo_2022

    for p, x in [(moeosma_2023.SP(), [32, 2, 5]), (pdo_2022.RCB(), [1, 30, 6])]:
        design = p.amend_position(x)
        assert design[0] == p.le.unique_labels[x[0]]
        for candidate in (x, tuple(x), np.array(x), np.array(x, dtype=float)):
            np.testing.assert_allclose(p.evaluate(candidate), p.default_penalty(p.get_objs(design), p.get_cons(design)))
            np.testing.assert_array_equal(candidate, x)
