#!/usr/bin/env python
# Created by "Thieu" at 16:39, 05/05/2023 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

import numpy as np
from abc import ABC


class Engineer(ABC):
    """
    Defines an abstract class for engineering design problems.

    Subclasses define the bounds, objectives and constraint residuals.
    The shared evaluator decodes a candidate once and applies the penalty.

    Attributes
    ----------
    bounds : list
        The lower/upper bounds of the problem. This a 2D-matrix of [lower, upper] array that contain the lower and upper bounds.
        By default, each problem has its own bounds. But user can try to put different bounds to test the problem.
    n_dims : int
        The number of decision variables, equal to the number of bounds.
    lb : np.ndarray
        The lower bounds for the problem
    ub : np.ndarray
        The upper bounds for the problem
    f_global : float
        The global optimum of the evaluated function.
    x_global : np.ndarray
        A list of vectors that provide the locations of the global minimum.
        Note that some problems have multiple global minima, not all of which may be listed.
    n_fe : int
        The number of function evaluations that the object has been asked to calculate.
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
        """
        Compute the values of the objective functions for a given set of input values.
        """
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
        """
        Compute the values of the equality constraint functions for a given set of input values.
        """
        if self.n_eq_cons:
            raise NotImplementedError("Missing equality constraints")
        return np.empty(0)

    def get_ineq_cons(self, x):
        """
        Compute the values of the inequality constraint functions for a given set of input values.
        """
        if self.n_ineq_cons:
            raise NotImplementedError("Missing inequality constraints")
        return np.empty(0)

    def get_paras(self):
        """
        Return the parameters of the problem. Depended on function
        """
        default = {"bounds": self._bounds, "n_dims": self._n_dims, }
        return {**default, **self.paras}

    @property
    def bounds(self):
        """
        The lower/upper bounds to be used for optimization problem. This a 2D-matrix of [lower, upper] array that contain the lower and upper
        bounds for the problem. The problem should not be asked for evaluation outside these bounds. ``len(bounds) == n_dims``.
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
        Create a random solution for the current problem

        Returns
        -------
        solution: np.ndarray
            The random solution
        """
        return np.random.uniform(self.lb, self.ub)

    def check_solution(self, x):
        """
        Check that the input is a finite, one-dimensional candidate.

        Parameters
        ----------
        x : np.ndarray
            The solution
        """
        if np.shape(x) != (self.n_dims,):
            raise ValueError(f"Expected a vector of {self.n_dims} variables, got shape {np.shape(x)}.")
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
            The candidate vector for evaluating the benchmark problem. Must have ``len(x) == self.n_dims``.

        Returns
        -------
        val : numpy.ndarray or the return value of the custom penalty
            The default returns one penalized value per objective. A singular
            design with undefined objectives or constraints receives +infinity.
        """
        x = np.asarray(x, dtype=float)
        self.check_solution(x)
        design = self.amend_position(x)
        self.n_fe += 1
        # Some bounds include singular designs, e.g. a truss of zero area.
        # Expose their raw residuals to custom penalties and reject them by default.
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            objectives = self.get_objs(design)
            constraints = self.get_cons(design)
        return self.f_penalty(objectives, constraints)
