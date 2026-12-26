"""Common metadata and decoding for fixed engineering designs."""

from abc import abstractmethod

import numpy as np

from enoppy.engineer import Engineer


class _FixedProblem(Engineer):
    """Fixed bounds and dimensions shared by instances of each problem."""

    convex = False
    _objectives = 1
    _equalities = 0
    _inequalities = 0
    _nearest = ()

    def __init__(self, f_penalty=None):
        super().__init__()
        self._bounds = self._limits
        self._n_dims = len(self._bounds)
        self._n_objs = self._objectives
        self._n_eq_cons = self._equalities
        self._n_ineq_cons = self._inequalities
        self._n_cons = self._equalities + self._inequalities
        self.epsilon = 1e-4
        self.check_penalty_func(f_penalty)

    def amend_position(self, x, lb=None, ub=None):
        """Decode the half-unit bins in the search bounds."""
        design = super().amend_position(x, lb, ub)
        for i in self._nearest:
            design[i] = np.floor(design[i] + 0.5)
        return design

    @abstractmethod
    def get_objs(self, x):
        """Return the raw objective vector."""
