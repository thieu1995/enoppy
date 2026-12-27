"""Contract checks for every problem class, excluding its aliases."""

import inspect
from importlib import import_module
from pkgutil import iter_modules

import numpy as np
import pytest

from enoppy import paper_based
from enoppy.engineer import Engineer


def problem_classes():
    for info in iter_modules(paper_based.__path__, paper_based.__name__ + "."):
        module = import_module(info.name)
        for name, cls in inspect.getmembers(module, inspect.isclass):
            if cls.__module__ == info.name and cls.__name__ == name and issubclass(cls, Engineer) and not inspect.isabstract(cls):
                yield pytest.param(cls, id=f"{info.name.split('.')[-1]}.{name}")


@pytest.mark.parametrize("problem_class", list(problem_classes()))
def test_problem_contract(problem_class):
    p = problem_class()
    assert np.shape(p.bounds) == (p.n_dims, 2)
    assert np.all(p.lb < p.ub)
    assert p.n_eq_cons >= 0 and p.n_ineq_cons >= 0
    assert p.n_cons == p.n_eq_cons + p.n_ineq_cons
    # An optimizer can obtain the encoded search space from get_paras().
    parameters = p.get_paras()
    assert parameters["n_dims"] == p.n_dims
    np.testing.assert_array_equal(parameters["bounds"], np.column_stack((p.lb, p.ub)))
    for key, value in p.paras.items():
        assert parameters[key] == value
    sample = p.create_solution()
    assert sample.shape == (p.n_dims,)
    assert np.all((p.lb <= sample) & (sample <= p.ub))

    # Use distinct interior coordinates, avoiding equal bearing radii.
    x = p.lb + (p.ub - p.lb) * np.linspace(0.55, 0.4, p.n_dims)
    original = x.copy()
    design = p.amend_position(x)
    with np.errstate(all="raise"):
        objectives = p.get_objs(design)
        eq = p.get_eq_cons(design)
        ineq = p.get_ineq_cons(design)
        cons = p.get_cons(design)
    assert objectives.shape == (p.n_objs,)
    assert eq.shape == (p.n_eq_cons,)
    assert ineq.shape == (p.n_ineq_cons,)
    assert cons.shape == (p.n_cons,)
    assert np.isfinite(objectives).all()
    assert np.isfinite(cons).all()
    np.testing.assert_allclose(cons, np.concatenate((np.abs(eq) - p.epsilon, ineq)))

    expected = objectives + p.w * sum(max(0, c) for c in cons)
    for candidate in (x, x.tolist(), tuple(x)):
        np.testing.assert_allclose(p.evaluate(candidate), expected)
        np.testing.assert_array_equal(candidate, original)
    assert p.n_fe == 3
    with pytest.raises(ValueError):
        p.evaluate(x[:-1])
    assert p.n_fe == 3

    def penalty(values, constraints):
        np.testing.assert_allclose(values, objectives)
        np.testing.assert_allclose(constraints, cons)
        return 42.0

    assert problem_class(f_penalty=penalty).evaluate(x) == 42.0

    # Singular boundary designs can receive +inf, never NaN or -inf.
    for boundary in (p.lb, p.ub, (p.lb + p.ub) / 2):
        score = p.evaluate(boundary)
        assert score.shape == (p.n_objs,)
        assert np.all(np.isfinite(score) | np.isposinf(score))
