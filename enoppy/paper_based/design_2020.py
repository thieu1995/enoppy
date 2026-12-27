"""Additional single-objective engineering designs from the CEC 2020 RWCO suite.

The case numbers follow Kumar et al., Problem Definitions and Evaluation
Criteria for the CEC 2020 Competition on Real-World Constrained Optimization.

Report and input data https://github.com/P-N-Suganthan/2020-RW-Constrained-Optimisation
"""

from functools import partial

import numpy as np
from scipy.linalg import eigvalsh
from scipy.spatial.distance import pdist

from enoppy.paper_based._base import _FixedProblem
from enoppy.paper_based import fsm_cmo_2026, ihaoavoa_2022, moeosma_2023, power_systems, rwco_2020
from enoppy.paper_based.data import _table


class NonsharpSeparationProblem(rwco_2020.PropaneIsobutaneNButaneNonsharpSeparationProblem):
    """RC07. Separation with the tighter CEC flow bounds and balance order."""

    def __init__(self, f_penalty=None):
        super().__init__(f_penalty)
        self._bounds[:20, 1] = 35
        self._bounds[[1, 2, 4, 12, 13, 14], 1] = 90
        self._bounds[3, 1] = 140
        self._bounds[[23, 25, 27, 30], 0] = 0.849999

    def get_eq_cons(self, x):
        balances = super().get_eq_cons(x)
        return np.r_[balances[:27], balances[30:], balances[27:30]]


class TwoReactorProblem(fsm_cmo_2026.TwoReactorProblem):
    """RC11. Seven-variable reactor selection with one cost objective."""

    _objectives = 1
    _volume_margin = 0
    _limits = ((0, 20), (0, 20), (0, 10), (0, 10), (-0.51, 1.49), (-0.51, 1.49), (0, 40))

    def get_objs(self, x):
        return super().get_objs(x)[:1]


class BatchPlantProblem(moeosma_2023.MultiProductBatchPlantProblem):
    """RC14. Minimize capital cost subject to ten joint production constraints."""

    _integer_indices = ()
    _objectives = 1
    differentiable = False

    def __init__(self, f_penalty=None):
        super().__init__(f_penalty)
        self._n_objs = self._objectives
        self._bounds[:3] = [(0.51, 3.49)] * 3
        self.epsilon = 1e-4

    def amend_position(self, x, lb=None, ub=None):
        design = super().amend_position(x, lb, ub)
        design[:3] = np.floor(design[:3] + 0.5)
        return design

    def get_objs(self, x):
        return super().get_objs(x)[:self._objectives]


class HydrostaticBearingProblem(_FixedProblem):
    """RC25. Minimize power loss given radii, viscosity and feed flow."""

    name = "Hydrostatic thrust bearing"
    _limits = ((1, 16), (1, 16), (1e-6, 16e-6), (1, 16))
    _inequalities = 7

    @staticmethod
    def _performance(x):
        radius, recess, viscosity, flow = x
        exponent = (10.04 - np.log10(np.log10(8.122e6 * viscosity + 0.8))) / 3.55
        rise = 2 * (10**exponent - 560)
        friction = 9336 * flow * 0.0307 * 0.5 * rise
        moment = (radius**4 - recess**4) / 4
        gap = (25 * np.pi)**2 * 2 * np.pi * viscosity * moment / friction - 1e-5
        log_ratio = np.log(radius / recess)
        pressure = 6 * viscosity * flow * log_ratio / (np.pi * gap**3) if gap else np.inf
        area = np.pi * (radius**2 - recess**2)
        load = pressure * area / (2 * (log_ratio - 1e-5)) if log_ratio != 1e-5 else np.inf
        loss = (flow * pressure / 0.7 + friction) / 12
        flow_ratio = 0.0307 * flow / (386.4 * pressure * 2 * np.pi * radius * gap) if gap and pressure else np.inf
        return loss, flow_ratio, load, pressure, rise, gap, area

    def get_objs(self, x):
        return np.array(self._performance(x)[:self.n_objs])

    def get_ineq_cons(self, x):
        _, ratio, load, pressure, rise, gap, area = self._performance(x)
        stress = load / (area + 1e-5) if area != -1e-5 else np.inf
        return np.array([101000 - load, pressure - 1000, rise - 50, 0.001 - gap, x[1] - x[0], ratio - 0.001, stress - 5000])


class FourStageGearboxProblem(_FixedProblem):
    """RC26. Minimize gear volume with integer tooth counts, width indices and shaft locations."""

    name = "Four-stage gearbox"
    differentiable = False
    _limits = ((6.51, 76.49),) * 8 + ((0.51, 4.49),) * 4 + ((0.51, 9.49),) * 10
    _nearest = range(22)
    _inequalities = 86
    _widths = np.array([3.175, 5.715, 8.255, 12.7])

    def _stages(self, x):
        pinion, gear = x[:8].reshape(4, 2).T
        widths = self._widths[x[8:12].astype(int) - 1]
        centers = 12.7 * x[12:].reshape(2, 5)
        distances = np.linalg.norm(centers[:, 1:] - centers[:, :1], axis=0)
        return pinion, gear, widths, centers, distances

    def get_objs(self, x):
        p, g, width, _, distance = self._stages(x)
        volume = width * distance**2 * (p**2 + g**2) / (p + g)**2
        return np.array([np.pi / 1000 * volume.sum()])

    def get_ineq_cons(self, x):
        p, g, width, centers, distance = self._stages(x)
        total = p + g
        scale = distance / total
        ratios = np.cumprod(np.r_[1, g / p])
        speed = 5000 / ratios[-1]
        phi = np.deg2rad(20)
        sine, cosine = np.sin(phi), np.cos(phi)
        load = 55.9 * 1.5 * 1.6
        numerator = 366000 * ratios[:-1] / (np.pi * 5000) + 2 * scale * p
        stress = np.divide(numerator, 4 * width * scale**2 * p, out=np.zeros(4), where=distance > 0)
        bending = stress - 2090 * 0.2 / (0.0167 * load)
        contact = stress * total / (g * p) - (3290 / 464)**2 * sine * cosine / (0.0334 * load)
        bending[distance == 0] = contact[distance == 0] = 1e6
        overlap = 1.4 * np.pi * cosine + sine * total / 2
        for teeth in (p, g):
            overlap -= np.sqrt((teeth * sine / 2)**2 + teeth + 1)
        limits = [bending, contact, overlap, 25.4 - 2 * scale * p, 25.4 - 2 * scale * g]
        for teeth, positions in ((p, centers[:, [0, 2, 3, 4]]), (g, centers[:, 1:])):
            radius = (teeth + 2) * scale
            for coord in positions:
                limits.extend([coord + radius - 127, radius - coord])
        # Each width activates one pair of pitch limits for its stage.
        for sign, thresholds in ((1, (0.945, 0.646, 0.504, 0)), (-1, (1.812, 0.945, 0.646, 0.504))):
            for selected, threshold in zip(self._widths, thresholds):
                others = self._widths[self._widths != selected]
                factor = np.prod(abs(selected - others)) * (width == selected)
                limits.append(sign * (threshold * distance - total) * factor)
        return np.concatenate(limits + [[245 - speed, speed - 255]])


class TenBarFrequencyProblem(_FixedProblem):
    """RC27. Minimize mass in kg subject to the first three natural frequency limits."""

    name = "Ten-bar truss with frequency constraints"
    _limits = ((0.645e-4, 50e-4),) * 10
    _inequalities = 3
    _nodes = 9.144 * np.array([[2, 1], [2, 0], [1, 1], [1, 0], [0, 1], [0, 0]])
    _members = np.array([[2, 4], [0, 2], [3, 5], [1, 3], [2, 3], [0, 1], [3, 4], [2, 5], [1, 2], [0, 3]])

    def __init__(self, f_penalty=None):
        super().__init__(f_penalty)
        delta = self._nodes[self._members[:, 1]] - self._nodes[self._members[:, 0]]
        self._length = np.linalg.norm(delta, axis=1)
        self._direction = delta / self._length[:, None]

    def get_objs(self, x):
        return np.array([2770 * (x @ self._length)])

    def frequencies(self, x):
        """Return the eight free vibration frequencies in Hz, in ascending order."""
        stiffness = np.zeros((12, 12))
        mass = 454 * np.eye(12)
        template = np.kron([[2, 1], [1, 2]], np.eye(2)) / 6
        for area, length, direction, (start, end) in zip(x, self._length, self._direction, self._members):
            dofs = [2 * start, 2 * start + 1, 2 * end, 2 * end + 1]
            indices = np.ix_(dofs, dofs)
            axis = np.r_[direction, -direction]
            stiffness[indices] += 6.98e10 * area / length * np.outer(axis, axis)
            mass[indices] += 2770 * area * length * template
        # Both left nodes are fixed.
        return np.sqrt(eigvalsh(stiffness[:8, :8], mass[:8, :8])) / (2 * np.pi)

    def get_ineq_cons(self, x):
        return np.array([7, 15, 20]) / self.frequencies(x)[:3] - 1


class RollingBearingProblem(ihaoavoa_2022.RollingElementBearingProblem):
    """RC28. CEC packing angle and rounded ball count, with the published positive load rating."""

    _integer_indices = ()
    differentiable = False

    def __init__(self, f_penalty=None):
        super().__init__(f_penalty)
        self._bounds[2] = (4.51, 50.49)
        self.epsilon = 1e-4

    def amend_position(self, x, lb=None, ub=None):
        design = super().amend_position(x, lb, ub)
        design[2] = np.floor(design[2] + 0.5)
        return design

    def get_ineq_cons(self, x):
        residuals = super().get_ineq_cons(x)
        clearance = self.D - self.d - 2 * x[1]
        ratio = ((self.D - self.d) / 2 - 0.75 * clearance) / (self.d + clearance / 2)
        residuals[0] = x[2] - 1 - (np.pi - np.arccos(ratio)) / np.arcsin(x[1] / x[0])
        return residuals


class GasCompressorProblem(_FixedProblem):
    """RC29. Gas transmission compressor design with a single operating limit."""

    name = "Gas transmission compressor"
    _limits = ((20, 50), (1, 10), (20, 50), (0.1, 60))
    _inequalities = 1

    def get_objs(self, x):
        a, b, c, d = x
        return np.array([861000 * np.sqrt(a / d) * b * c**(-2 / 3) + 36900 * c + (7.72e8 * b**0.219 - 765.43e6) / a])

    def get_ineq_cons(self, x):
        return np.array([(x[3] + 1) / x[1]**2 - 1])


class CatalogueSpringProblem(_FixedProblem):
    """RC30. Coil count, mean diameter and a one-based wire size index."""

    name = "Discrete-wire spring"
    differentiable = False
    _limits = ((0.51, 70.49), (0.6, 3), (0.51, 42.49))
    _nearest = (0, 2)
    _inequalities = 8
    # Keep the CEC table order, including the non-monotone entry 25.
    wire_sizes = (0.009, 0.0095, 0.0104, 0.0118, 0.0128, 0.0132, 0.014, 0.015, 0.0162, 0.0173, 0.018, 0.020, 0.023, 0.025,
                  0.028, 0.032, 0.035, 0.041, 0.047, 0.054, 0.063, 0.072, 0.080, 0.092, 0.0105, 0.120, 0.135, 0.148,
                  0.162, 0.177, 0.192, 0.207, 0.225, 0.244, 0.263, 0.283, 0.307, 0.331, 0.362, 0.394, 0.4375, 0.500)

    @staticmethod
    def _stress(diameter, wire):
        ratio = diameter / wire
        correction = (4 * ratio - 1) / (4 * ratio - 4) + 0.615 / ratio
        return 8000 * correction * diameter / (np.pi * wire**3)

    def get_objs(self, x):
        coils, diameter, index = x
        wire = self.wire_sizes[int(index) - 1]
        return np.array([np.pi**2 * diameter * wire**2 * (coils + 2) / 4])

    def get_ineq_cons(self, x):
        coils, diameter, index = x
        wire = self.wire_sizes[int(index) - 1]
        compliance = 8 * coils * diameter**3 / (11.5e6 * wire**4)
        length = 1000 * compliance + 1.05 * (coils + 2) * wire
        return np.array([self._stress(diameter, wire) - 189000, length - 14, 0.2 - wire, diameter - 3,
                         3 - diameter / wire, 300 * compliance - 6, 0, 1.25 - 700 * compliance])


class HimmelblauProcessProblem(_FixedProblem):
    """RC32. Five-variable chemical process with three two-sided process limits."""

    name = "Himmelblau process design"
    _limits = ((78, 102), (33, 45)) + ((27, 45),) * 3
    _inequalities = 6

    def get_objs(self, x):
        a, _, c, _, e = x
        return np.array([5.3578547 * c**2 + 0.8356891 * a * e + 37.293239 * a - 40792.141])

    def get_ineq_cons(self, x):
        a, b, c, d, e = x
        first = 85.334407 + 0.0056858 * b * e + 0.0006262 * a * d - 0.0022053 * c * e
        second = 80.51249 + 0.0071317 * b * e + 0.0029955 * a * b + 0.0021813 * c**2
        third = 9.300961 + 0.0047026 * c * e + 0.0012547 * a * c + 0.0019085 * c * d
        return np.array([first - 92, -first, second - 110, 90 - second, third - 25, 20 - third])


class GearRatioProblem(_FixedProblem):
    """RC31. Continuous relaxation of four gear tooth counts in CEC variable order."""

    name = "Gear ratio matching"
    _limits = ((12, 60),) * 4

    def get_objs(self, x):
        return np.array([(1 / 6.931 - x[0] * x[1] / (x[2] * x[3]))**2])


class TopologyProblem(_FixedProblem):
    """RC33. Compliance and filtered sensitivities of a 3 by 10 cantilever mesh."""

    name = "Cantilever topology optimization"
    _limits = ((0.001, 1),) * 30
    _inequalities = 30

    def __init__(self, f_penalty=None):
        super().__init__(f_penalty)
        column, row = np.indices((3, 10)).reshape(2, -1)
        self._dofs = 2 * (11 * column + row)[:, None] + [0, 1, 22, 23, 24, 25, 2, 3]
        distances = np.hypot(column[:, None] - column, row[:, None] - row)
        weights = np.maximum(1.5 - distances, 0)
        self._filter = weights / weights.sum(axis=1, keepdims=True)
        nu = 0.3
        entries = np.array([0.5 - nu / 6, (1 + nu) / 8, -0.25 - nu / 12, (3 * nu - 1) / 8,
                            -0.25 + nu / 12, -(1 + nu) / 8, nu / 6, (1 - 3 * nu) / 8])
        # Plane stress stiffness of a four-node square element.
        order = np.array([[0, 1, 2, 3, 4, 5, 6, 7], [1, 0, 7, 6, 5, 4, 3, 2],
                          [2, 7, 0, 5, 6, 3, 4, 1], [3, 6, 5, 0, 7, 2, 1, 4],
                          [4, 5, 6, 7, 0, 1, 2, 3], [5, 4, 3, 2, 1, 0, 7, 6],
                          [6, 3, 4, 1, 2, 7, 0, 5], [7, 2, 1, 4, 3, 6, 5, 0]])
        self._element = 206e6 * entries[order] / (1 - nu**2)

    def _energies(self, x):
        stiffness = np.zeros((88, 88))
        np.add.at(stiffness, (self._dofs[:, :, None], self._dofs[:, None, :]), x[:, None, None]**3 * self._element)
        # Clamp the 11 nodes on the left. Load the opposite bottom corner.
        force = np.zeros(66)
        force[-1] = -10000
        displacement = np.zeros(88)
        displacement[22:] = np.linalg.solve(stiffness[22:, 22:], force)
        local = displacement[self._dofs]
        return np.einsum("ij,ij->i", local @ self._element, local)

    def get_objs(self, x):
        return np.array([x**3 @ self._energies(x)])

    def get_ineq_cons(self, x):
        return -3 * (self._filter @ (x**3 * self._energies(x))) / x


class WindFarmProblem(_FixedProblem):
    """RC44. Check all pairs by default. Use all_pairs=False for the published 91 limits."""

    name = "Wind farm layout"
    differentiable = False
    _limits = ((40, 1960),) * 30
    _angles = np.deg2rad(7.5 + 15 * np.arange(24))
    _scales = np.array([7, 5, 5, 5, 5, 4, 5, 6, 7, 7, 8, 9.5, 10, 8.5, 8.5, 6.5, 4.6, 2.6, 8, 5, 6.4, 5.2, 4.5, 3.9])
    _probabilities = np.array([0.0003, 0.0072, 0.0237, 0.0242, 0.0222, 0.0301, 0.0397, 0.0268, 0.0626, 0.0801, 0.1025, 0.1445,
                               0.1909, 0.1162, 0.0793, 0.0082, 0.0041, 0.0008, 0.0010, 0.0005, 0.0013, 0.0031, 0.0085, 0.0222])

    def __init__(self, all_pairs=True, f_penalty=None):
        self._inequalities = 105 if all_pairs else 91
        super().__init__(f_penalty)
        self.paras["all_pairs"] = all_pairs

    def get_objs(self, x):
        east, north = x.reshape(-1, 2).T
        dx = east[None, :] - east[:, None]
        dy = north[None, :] - north[:, None]
        cosine, sine = np.cos(self._angles)[:, None, None], np.sin(self._angles)[:, None, None]
        along = cosine * dx + sine * dy
        cross = abs(sine * dx - cosine * dy)
        wake = (along > 0) & (cross < 80 + 0.01 * along)
        deficit = wake * (1 - np.sqrt(0.2)) / (1 + along / 4000)**2
        scale = self._scales[:, None] * (1 - np.linalg.norm(deficit, axis=1))
        edges = np.linspace(3.5, 14, 36)
        power = 1500 / (1 + 5 * np.exp(7.5 - (edges[1:] + edges[:-1]) / 2))
        # Weibull survival probabilities at bin edges, including the cut-out speed.
        with np.errstate(divide="ignore", under="ignore", over="ignore"):
            survival = np.exp(-(np.r_[edges, 25] / scale[:, :, None])**2)
            expected = -np.diff(survival, axis=2) @ np.r_[power, 1500]
            return np.array([-self._probabilities @ expected.sum(axis=1)])

    def get_ineq_cons(self, x):
        count = 15 if self.n_ineq_cons == 105 else 14
        return 200 - pdist(x.reshape(-1, 2)[:count])


class InverterProblem(_FixedProblem):
    """RC45 to RC50. Synchronous optimal pulse width modulation, angles in degrees."""

    name = "Multilevel inverter"
    _equalities = 1
    _harmonics = np.array([5, 7, 11, 13, 17, 19, 23, 25, 29, 31, 35, 37, 41, 43, 47, 49, 53, 55, 59, 61, 65, 67, 71, 73, 77, 79, 83, 85, 91, 95, 97])
    # Each row gives the modulation index and the signed switching sequence.
    _patterns = {
        3: (0.32, "+-" * 12 + "+"),
        5: (0.32, "+-++-+-+--+-++-+-+--+-++-"),
        7: (0.36, "+-+++---++--+++---++--+++"),
        9: (0.32, "++++-+---+--++++-+---+--++++-+"),
        11: (0.3333, "+-+++---++++--+---++++-++--+--"),
        13: (0.32, "+++-+-+-++++----+-+-++++---+-+"),
    }

    def __init__(self, levels=3, f_penalty=None):
        if levels not in self._patterns:
            raise ValueError(f"levels must be one of {tuple(self._patterns)}")
        self.levels = levels
        self._modulation, pattern = self._patterns[levels]
        self._signs = np.array([1 if symbol == "+" else -1 for symbol in pattern])
        self._limits = ((0, 90),) * len(pattern)
        self._inequalities = len(pattern) - 1
        super().__init__(f_penalty)
        self.paras["levels"] = levels

    def _components(self, x):
        angles = np.deg2rad(x)
        spectrum = np.cos(np.outer(self._harmonics, angles)) @ self._signs
        distortion = np.sqrt(np.average(spectrum**2, weights=self._harmonics**-4.0))
        return distortion, np.cos(angles) @ self._signs

    def get_objs(self, x):
        distortion, _ = self._components(x)
        return np.array([distortion * 2 / (self.levels - 1)])

    def get_eq_cons(self, x):
        return np.array([np.cos(np.deg2rad(x)) @ self._signs - (self.levels - 1) / 2 * self._modulation])

    def get_ineq_cons(self, x):
        return 1e-6 - np.diff(x)


class BeefRationProblem(_FixedProblem):
    """RC51–54. Least-cost allocation of 59 ingredients for four beef cattle cases."""

    name = "Beef cattle ration"
    _limits = ((0, 10),) * 59
    _equalities = 1
    _inequalities = 14
    # Dry matter target and paired limits in the CEC residual order.
    _requirements = {
        1: (6.9, [(1.09, 2.17), (4.87, 5.2), (0.043, 0.086), (0.023, 0.046), (0.295, 0.36), (0.3, 0.4712), (9.2, 11.5)]),
        2: (9.8, [(1.28, 2.56), (7.30, 7.81), (0.005, 0.094), (0.031, 0.062), (0.2, 0.24), (0.3, 0.4), (9.8, 16.4)]),
        3: (8.7, [(1.17, 2.34), (6.94, 7.43), (0.038, 0.076), (0.034, 0.068), (0.085, 0.111), (0.25, 0.4), (11.6, 14.5)]),
        4: (5.6, [(0.56, 1.12), (3.23, 3.46), (0.018, 0.036), (0.0116, 0.04), (0.25, 0.9), (0.3, 0.4384), (7.47, 9.34)]),
    }

    def __init__(self, case=1, f_penalty=None):
        if case not in self._requirements:
            raise ValueError("case must be 1, 2, 3 or 4")
        self._dry_matter, ranges = self._requirements[case]
        self._lower, self._upper = np.array(ranges).T
        self._ingredients = _table("beef").T
        super().__init__(f_penalty)
        self.paras["case"] = case

    def get_objs(self, x):
        return np.array([self._ingredients[0] @ x])

    def get_eq_cons(self, x):
        return np.array([self._ingredients[1] @ x - self._dry_matter])

    def get_ineq_cons(self, x):
        total = x.sum()
        if total == 0:
            return np.full(self.n_ineq_cons, np.inf)
        moisture, energy, protein, calcium, phosphorus = self._ingredients[2:] @ x
        values = np.array([protein, energy, calcium, phosphorus, x[:17].sum() / total, moisture / total, x[33:].sum()])
        return np.column_stack((self._lower - values, values - self._upper)).ravel()


class DairyRationProblem(_FixedProblem):
    """RC55–57. Least-cost allocation of 64 ingredients with six nutrient balances."""

    name = "Dairy cattle ration"
    _limits = ((0, 10),) * 64
    _equalities = 6
    linear = True
    convex = True
    _requirements = {
        1: (25.67, 0.0218, 0.062, 0.034, 0.021, 0.999),
        2: (65.24, 0.066, 0.159, 0.103, 0.052, 2.644),
        3: (30.05, 0.0259, 0.077, 0.096, 0.025, 1.214),
    }

    def __init__(self, case=1, f_penalty=None):
        if case not in self._requirements:
            raise ValueError("case must be 1, 2 or 3")
        data = _table("dairy").T
        self._prices = data[0]
        self._balances = np.vstack((data[[11, 1, 2, 12, 13]], data[1:11].sum(axis=0)))
        self._targets = self._requirements[case]
        super().__init__(f_penalty)
        self.paras["case"] = case

    def get_objs(self, x):
        return np.array([self._prices @ x])

    def get_eq_cons(self, x):
        return self._balances @ x - self._targets


# The earlier paper uses a different order for cases 3–7. Keep the p aliases
# in rwco_2020 unchanged for callers using that numbering and encoding.
RC01 = rwco_2020.p1
RC02 = rwco_2020.p2
RC03 = rwco_2020.p6
RC04 = rwco_2020.p7
RC05 = rwco_2020.p3
RC06 = rwco_2020.p4
RC07 = NonsharpSeparationProblem
RC08 = rwco_2020.p8
RC09 = rwco_2020.p9
RC10 = rwco_2020.p10
RC11 = TwoReactorProblem
RC12 = rwco_2020.p12
RC13 = rwco_2020.p13
RC14 = BatchPlantProblem
RC15 = rwco_2020.p15
RC16 = rwco_2020.p16
RC17 = rwco_2020.p17
RC18 = rwco_2020.p18
RC19 = rwco_2020.p19
RC20 = rwco_2020.p20
RC21 = rwco_2020.p21
RC22 = rwco_2020.p22
RC23 = rwco_2020.p23
RC24 = rwco_2020.p24
RC25 = HydrostaticBearingProblem
RC26 = FourStageGearboxProblem
RC27 = TenBarFrequencyProblem
RC28 = RollingBearingProblem
RC29 = GasCompressorProblem
RC30 = CatalogueSpringProblem
RC31 = GearRatioProblem
RC32 = HimmelblauProcessProblem
RC33 = TopologyProblem
RC34 = power_systems.PhaseBalancingProblem
RC35 = partial(power_systems.DistributionSizingProblem, case=35)
RC36 = partial(power_systems.DistributionSizingProblem, case=36)
RC37 = partial(power_systems.OptimalPowerFlowProblem, case=37)
RC38 = partial(power_systems.OptimalPowerFlowProblem, case=38)
RC39 = partial(power_systems.OptimalPowerFlowProblem, case=39)
RC40 = partial(power_systems.MicrogridProblem, case=40)
RC41 = partial(power_systems.MicrogridProblem, case=41)
RC42 = partial(power_systems.MicrogridProblem, case=42)
RC43 = partial(power_systems.MicrogridProblem, case=43)
RC44 = WindFarmProblem
RC45 = partial(InverterProblem, levels=3)
RC46 = partial(InverterProblem, levels=5)
RC47 = partial(InverterProblem, levels=7)
RC48 = partial(InverterProblem, levels=9)
RC49 = partial(InverterProblem, levels=11)
RC50 = partial(InverterProblem, levels=13)
RC51 = partial(BeefRationProblem, case=1)
RC52 = partial(BeefRationProblem, case=2)
RC53 = partial(BeefRationProblem, case=3)
RC54 = partial(BeefRationProblem, case=4)
RC55 = partial(DairyRationProblem, case=1)
RC56 = partial(DairyRationProblem, case=2)
RC57 = partial(DairyRationProblem, case=3)
