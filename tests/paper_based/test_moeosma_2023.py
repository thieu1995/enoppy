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


def test_spring_constraints_use_the_same_stress_as_the_objective():
    p = moeosma_2023.SP()
    design = [0.225, 1.5, 20]
    constraints = p.get_cons(design)
    np.testing.assert_allclose(constraints[1], p.get_objs(design)[1] - 189000)
    np.testing.assert_allclose(constraints[5], 3 - 1.5 / 0.225)


def test_hydrostatic_bearing_pressure_and_load():
    p = moeosma_2023.HTBP()
    x = [7, 6, 6e-6, 5]
    np.testing.assert_allclose(p.get_objs(x), [2904.79097332, 5.00665088577e-6])
    cons = p.get_cons(x)
    pressure = p.Pmax + cons[1]
    load = np.pi * pressure / 2 * (7**2 - 6**2) / np.log(7 / 6)
    np.testing.assert_allclose(p.Ws - cons[0], load)
    np.testing.assert_allclose(cons[5] + 0.001, p.get_objs(x)[1])
    assert np.all(cons <= 0)
    assert np.isposinf(p.evaluate([7, 7, 6e-6, 5])).all()


def test_batch_plant_does_not_cancel_violations_between_stages():
    p = moeosma_2023.MPBPP()
    x = [2, 1, 3, 750, 500, 700, 10, 9, 100, 50]
    assert len(p.bounds) == p.n_dims == 10
    assert p.n_cons == 10
    np.testing.assert_allclose(p.get_objs(x), [75158.37380339, 57200, 7600])
    np.testing.assert_allclose(p.get_cons(x), [1600, -350, 100, -150, -12, 10, -22, -2, -5, -23])
    np.testing.assert_allclose(p.evaluate(x), p.get_objs(x) + p.w * (1600 + 100 + 10))
