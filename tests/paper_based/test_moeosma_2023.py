#!/usr/bin/env python
# Created by "Thieu" at 13:57, 07/05/2023 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

from enoppy.paper_based import moeosma_2023
import numpy as np


def test_SpeedReducerProblem():
    p1 = moeosma_2023.SpeedReducerProblem()
    x0 = [2.6, 0.7, 17, 7.3, 7.3, 2.9, 5.0]

    assert len(p1.bounds) == len(p1.lb)
    assert p1.n_dims == len(p1.bounds)
    assert p1.n_objs == 2
    assert p1.n_cons == 11

    np.testing.assert_allclose(p1.get_objs(x0), [2352.44784872, 1695.96387746], rtol=1e-10)
    assert len(p1.get_cons(x0)) == p1.n_cons
    np.testing.assert_allclose(p1.evaluate(x0), [74930754304.56, 74930753648.07], rtol=1e-10)
