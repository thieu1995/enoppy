#!/usr/bin/env python
# Created by "Thieu" at 16:39, 05/05/2023 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

from abc import ABC

import numpy as np


class Engineer(ABC):
    """
    Base class for single- and multi-objective engineering problems.

    Subclasses define the bounds, objectives and constraint residuals.
    The shared evaluator decodes a candidate once and applies the penalty.

    Attributes
    ----------
    epsilon : float
        Equality tolerance for this formulation. A signed residual h
        contributes a violation only when its absolute value exceeds epsilon.
    w : float
        Weight applied to the sum of violations by the default penalty.
    n_fe : int
        Number of decoded candidates submitted to the evaluator. Direct
        calls to the objective and constraint methods leave this unchanged.
    """

    name = "Benchmark name"
    linear = False
    convex = True
    differentiable = True
    parametric = True
    _integer_indices = ()

    def __init__(self):
        self._bounds = None
        self._n_dims = None
        self._n_objs = 1
        self._n_cons = 0
        self._n_ineq_cons = None
        self._n_eq_cons = 0

        self.f_penalty = self.default_penalty
        self.f_global = None
        self.x_global = None
        self.n_fe = 0
        self.paras = {}
        self.epsilon = 1e-8
        self.w = 1e8

    def get_objs(self, x):
        """Return the raw objective vector for a decoded design."""
        raise NotImplementedError("Subclasses must implement get_objs")

    def get_cons(self, x):
        """
        Return residuals for a decoded design. A feasible design has all
        residuals less than or equal to zero. Equalities come first.
        """
        if not self.n_eq_cons:
            return self.get_ineq_cons(x)
        equalities = np.abs(self.get_eq_cons(x)) - self.epsilon
        if not self.n_ineq_cons:
            return equalities
        return np.concatenate((equalities, self.get_ineq_cons(x)))

    def get_eq_cons(self, x):
        """Return signed equality errors for a decoded design, before tolerance."""
        if self.n_eq_cons:
            raise NotImplementedError("Missing equality constraints")
        return np.empty(0)

    def get_ineq_cons(self, x):
        """Return inequality residuals for a decoded design. Positive values violate limits."""
        if self.n_ineq_cons:
            raise NotImplementedError("Missing inequality constraints")
        return np.empty(0)

    def get_paras(self):
        """Return candidate bounds, dimension and any model-specific settings."""
        return {"bounds": self.bounds, "n_dims": self.n_dims, **self.paras}

    @property
    def bounds(self):
        """
        One (lower, upper) pair per encoded variable. Pass these bounds
        to the optimizer. Evaluation does not clip out-of-range candidates.
        """
        return self._bounds

    @property
    def n_dims(self):
        """
        The dimensionality of the problem.
        """
        return self._n_dims

    @property
    def n_objs(self):
        """
        The number of objective functions of the problem.
        """
        return self._n_objs

    @property
    def n_cons(self):
        """
        The number of constraint functions of the problem.
        """
        return self._n_cons

    @property
    def n_eq_cons(self):
        """
        The number of equality constraint functions of the problem.
        """
        return self._n_eq_cons

    @property
    def n_ineq_cons(self):
        """
        The number of inequality constraint functions of the problem.
        """
        if self._n_ineq_cons is None:
            return self.n_cons - self.n_eq_cons
        return self._n_ineq_cons

    @property
    def lb(self):
        """
        The lower bounds for the problem

        Returns
        -------
        lb : 1D-vector
            The lower bounds for the problem
        """
        return np.array([x[0] for x in self.bounds])

    @property
    def ub(self):
        """
        The upper bounds for the problem

        Returns
        -------
        ub : 1D-vector
            The upper bounds for the problem
        """
        return np.array([x[1] for x in self.bounds])

    def amend_position(self, x, lb=None, ub=None):
        """
        Decode an optimizer candidate into a design for get_objs and get_cons.
        Discrete indices use truncation toward zero.

        Parameters
        ----------
        x : np.ndarray
            The current position (solution)
        """
        design = np.array(x, dtype=float, copy=True)
        for i in self._integer_indices:
            design[i] = int(design[i])
        return design

    def create_solution(self):
        """
        Sample a uniform candidate within the box using NumPy's global RNG.
        Other constraints can still be violated. For reproducible samples
        with a local generator, use ``rng.uniform(problem.lb, problem.ub)``.
        """
        return np.random.uniform(self.lb, self.ub)

    @staticmethod
    def _real_vector(x):
        if isinstance(x, np.ndarray) and x.dtype == float:
            return np.asarray(x)
        # Converting a complex ndarray directly to float can discard its
        # imaginary part and accidentally evaluate a different design.
        try:
            x = np.asarray(x)
            # Object arrays can hide NumPy complex scalars from iscomplexobj.
            if np.iscomplexobj(x) or (x.dtype.kind == "O" and any(np.iscomplexobj(v) for v in x.flat)):
                raise ValueError("Solution variables must be real.")
            # A finite long double can exceed the float64 range. Let the
            # finiteness check below report this as an invalid candidate.
            with np.errstate(over="ignore"):
                return np.asarray(x, dtype=float)
        except (TypeError, OverflowError) as exc:
            raise ValueError("Solution variables must be real numbers representable as floats.") from exc

    def check_solution(self, x):
        """Raise ValueError for a malformed, complex or nonfinite candidate."""
        x = self._real_vector(x)
        if x.shape != (self.n_dims,):
            raise ValueError(f"Expected a vector of {self.n_dims} variables, got shape {x.shape}.")
        if not np.all(np.isfinite(x)):
            raise ValueError("Solution variables must be finite.")

    def default_penalty(self, list_objs=None, list_cons=None):
        """Add the sum of positive constraint violations to each objective."""
        objectives = np.asarray(list_objs, dtype=float)
        constraints = np.asarray(list_cons, dtype=float)
        if not np.isfinite(objectives).all() or not np.isfinite(constraints).all():
            return np.full_like(objectives, np.inf)
        return objectives + self.w * np.maximum(constraints, 0).sum()

    def check_penalty_func(self, func=None):
        """Set a callback accepting objectives and residuals, or restore the default."""
        if callable(func):
            self.f_penalty = func
        else:
            self.f_penalty = self.default_penalty

    def evaluate(self, x):
        """
        Decode and evaluate a candidate without modifying the caller's data.
        Pass the encoded candidate directly, including for discrete problems.

        Parameters
        ----------
        x : np.ndarray, list, tuple
            A finite, real vector of shape ``(n_dims,)`` within the search bounds.

        Returns
        -------
        val : numpy.ndarray or the return value of the custom penalty
            The default returns one penalized value per objective. A singular
            design with undefined objectives or constraints receives +infinity.
        """
        x = self._real_vector(x)
        self.check_solution(x)
        design = self.amend_position(x)
        self.n_fe += 1
        # Some bounds include singular designs, e.g. a truss of zero area.
        # Expose their raw residuals to custom penalties and reject them by default.
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            objectives = self.get_objs(design)
            constraints = self.get_cons(design)
        return self.f_penalty(objectives, constraints)
