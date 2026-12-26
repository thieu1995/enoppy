"""Continuous sizing under static loads for the 10-, 17-, 25- and 72-bar trusses.

The first four designs in https://doi.org/10.32604/cmes.2022.020819 and an
additional 10-bar loading from https://doi.org/10.3390/math8071087.
Units are inches, kips and ksi.
"""

from abc import abstractmethod

import numpy as np

from enoppy.paper_based._base import _FixedProblem


class _StaticTruss(_FixedProblem):
    """Linear elastic pin-jointed bars with shared section sizes."""

    differentiable = False
    _tension = 25
    _compression = 25
    _density = 0.1
    _modulus = 10000

    @abstractmethod
    def _structure(self):
        """Return coordinates, zero-based bar endpoints, group sizes and nodal forces."""

    def __init__(self, f_penalty=None):
        nodes, bars, counts, forces = self._structure()
        self._groups = np.repeat(np.arange(len(counts)), counts)
        self._forces = forces.reshape(len(forces), -1)
        self._inequalities = len(forces) * (len(bars) + len(self._monitored))
        super().__init__(f_penalty)

        # The free nodes precede the fixed nodes. Each compatibility row maps
        # nodal translations to the axial extension of one member.
        start, end = np.array(bars).T
        delta = nodes[end] - nodes[start]
        self._length = np.linalg.norm(delta, axis=1)
        incidence = np.eye(len(nodes))[end] - np.eye(len(nodes))[start]
        directions = delta / self._length[:, None]
        rows = (incidence[:, :, None] * directions[:, None, :]).reshape(len(bars), -1)
        self._compatibility = rows[:, :self._forces.shape[1]]

    def get_objs(self, x):
        """Return weight in pounds."""
        return np.array([self._density * (self._length @ x[self._groups])])

    def responses(self, x):
        """Return axial stresses and free displacements, one row per load case."""
        strain_map = self._compatibility / self._length[:, None]
        stiffness = self._compatibility.T @ ((self._modulus * x[self._groups])[:, None] * strain_map)
        displacement = np.linalg.solve(stiffness, self._forces.T).T
        return self._modulus * (displacement @ strain_map.T), displacement

    def get_ineq_cons(self, x):
        stress, displacement = self.responses(x)
        limits = np.maximum(stress - self._tension, -stress - self._compression)
        movement = abs(displacement[:, self._monitored]) - self._deflection
        return np.hstack((limits, movement)).ravel()


class TenBarTrussProblem(_StaticTruss):
    """Planar ten-bar cantilever with one of two alternative static load cases."""

    name = "Ten-bar planar truss"
    _monitored = range(8)
    _deflection = 2

    def __init__(self, case=1, f_penalty=None):
        if case not in (1, 2):
            raise ValueError("case must be 1 or 2")
        self.case = case
        self._limits = ((0.1, 33.5 if case == 1 else 35),) * 10
        super().__init__(f_penalty)
        self.paras["case"] = case

    def _structure(self):
        nodes = 360 * np.array([[2, 1], [2, 0], [1, 1], [1, 0], [0, 1], [0, 0]])
        bars = [(4, 2), (2, 0), (5, 3), (3, 1), (2, 3), (0, 1), (4, 3), (5, 2), (2, 1), (3, 0)]
        forces = np.zeros((1, 4, 2))
        forces[0, :, 1] = [0, -100, 0, -100] if self.case == 1 else [50, -150, 50, -150]
        return nodes, bars, [1] * 10, forces


class SeventeenBarTrussProblem(_StaticTruss):
    """Four-bay planar cantilever under a 100 kip vertical tip load."""

    name = "Seventeen-bar planar truss"
    _limits = ((0.1, 33.5),) * 17
    _monitored = range(14)
    _deflection = 2
    _tension = _compression = 50
    _density = 0.268
    _modulus = 30000

    def _structure(self):
        # Node order 3 through 9 followed by supports 1 and 2 in Figure 10.
        nodes = 100 * np.array([[1, 0], [1, 1], [2, 0], [2, 1], [3, 0], [3, 1], [4, 0], [0, 0], [0, 1]])
        bars = [(8, 1), (8, 0), (7, 0), (0, 1), (1, 3), (1, 2), (0, 2), (2, 3),
                (3, 5), (3, 4), (2, 4), (4, 5), (5, 6), (4, 6), (7, 1), (0, 3), (2, 5)]
        forces = np.zeros((1, 7, 2))
        forces[0, 6, 1] = -100
        return nodes, bars, [1] * 17, forces


class TwentyFiveBarTrussProblem(_StaticTruss):
    """Spatial tower with eight area groups, two load cases and asymmetric stress limits."""

    name = "Twenty-five-bar spatial truss"
    _limits = ((0.01, 3.5),) * 8
    _monitored = range(18)
    _deflection = 0.35
    _tension = 40
    _compression = np.repeat([35.092, 11.590, 17.305, 35.092, 35.092, 6.759, 6.959, 11.082], [1, 4, 4, 2, 2, 4, 4, 4])

    def _structure(self):
        nodes = np.array([[-37.5, 0, 200], [37.5, 0, 200], [-37.5, 37.5, 100], [37.5, 37.5, 100],
                          [37.5, -37.5, 100], [-37.5, -37.5, 100], [-100, 100, 0], [100, 100, 0],
                          [100, -100, 0], [-100, -100, 0]])
        bars = [(0, 1), (1, 2), (0, 3), (0, 4), (1, 5), (1, 3), (1, 4), (0, 2), (0, 5),
                (2, 5), (3, 4), (2, 3), (4, 5), (2, 9), (5, 6), (3, 8), (4, 7),
                (3, 6), (2, 7), (4, 9), (5, 8), (5, 9), (2, 6), (3, 7), (4, 8)]
        forces = np.zeros((2, 6, 3))
        forces[0, :2] = [[0, 20, -5], [0, -20, -5]]
        forces[1, :2] = [[1, 10, -5], [0, 10, -5]]
        forces[1, [2, 5], 0] = 0.5
        return nodes, bars, [1, 4, 4, 2, 2, 4, 4, 4], forces


class SeventyTwoBarTrussProblem(_StaticTruss):
    """Four-story tower with sixteen area groups and horizontal top displacement limits."""

    name = "Seventy-two-bar spatial truss"
    _limits = ((0.01, 4),) * 16
    _monitored = (0, 1, 3, 4, 6, 7, 9, 10)
    _deflection = 0.25

    def _structure(self):
        corners = [(0, 0), (120, 0), (120, 120), (0, 120)]
        nodes = np.array([(a, b, 60 * floor) for floor in range(4, -1, -1) for a, b in corners])
        bars = []
        # Area groups proceed from bottom to top. Each story contains posts,
        # side braces, horizontal edges and two floor diagonals.
        for first in (12, 8, 4, 0):
            ring = np.arange(first, first + 4)
            edges = list(zip(ring, np.roll(ring, -1)))
            bars.extend((i, i + 4) for i in ring)
            for i, j in edges:
                bars.extend([(i, j + 4), (j, i + 4)])
            bars.extend(edges)
            bars.extend([(first, first + 2), (first + 1, first + 3)])
        forces = np.zeros((2, 16, 3))
        forces[0, 0] = [5, 5, -5]
        forces[1, :4, 2] = -5
        return nodes, bars, [4, 8, 4, 2] * 4, forces
