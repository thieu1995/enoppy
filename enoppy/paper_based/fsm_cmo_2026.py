"""The 14 real-world problems in Li, Liu and Su (2026), Table 19.

https://doi.org/10.1016/j.swevo.2025.102222

RCM numbers refer to Kumar et al.'s RWCMOP suite. The benchmark guide
documents differences between the printed equations and reference software.
All objectives are minimized. Evaluate only within the encoded bounds.
"""

from abc import abstractmethod

import numpy as np

from enoppy.engineer import Engineer


class _RWCMOP(Engineer):
    """Fixed bounds and dimensions shared by instances of each problem."""

    convex = False
    _objectives = 2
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
        """Decode the half-unit bins in the RWCMOP search bounds."""
        design = super().amend_position(x, lb, ub)
        for i in self._nearest:
            design[i] = np.floor(design[i] + 0.5)
        return design

    @abstractmethod
    def get_objs(self, x):
        """Return the raw objective vector."""


class VibratingPlatformProblem(_RWCMOP):
    """RCM02. Minimize negative frequency and cost for three layers, width and length."""

    name = "Vibrating platform design"
    _limits = ((0.05, 0.5), (0.2, 0.5), (0.2, 0.6), (0.35, 0.5), (3, 6))
    _inequalities = 5

    @staticmethod
    def _mass_per_length(d1, d2, d3, width):
        return 2 * width * (100 * d1 + 2770 * (d2 - d1) + 7780 * (d3 - d2))

    def get_objs(self, x):
        d1, d2, d3, width, length = x
        mass = self._mass_per_length(d1, d2, d3, width)
        # Reproduce the final linear term and frequency scale in the CEC executable.
        rigidity = 2 * width / 3 * (1.6 * d1**3 + 70 * (d2**3 - d1**3) + 7780 * (d3 - d2))
        frequency = np.pi * np.sqrt(abs(rigidity / mass)) / (2 * length)**2 if mass else np.inf
        cost = 2 * width * length * (500 * d1 + 1500 * (d2 - d1) + 800 * (d3 - d2))
        return np.array([-frequency, cost])

    def get_ineq_cons(self, x):
        d1, d2, d3, width, length = x
        mass = length * self._mass_per_length(d1, d2, d3, width)
        return np.array([mass - 2800, d1 - d2, d2 - d1 - 0.15, d2 - d3, d3 - d2 - 0.01])


class TwoBarTrussProblem(_RWCMOP):
    """RCM03. Minimize volume and first member stress over two areas and height."""

    name = "Two bar truss design"
    _limits = ((1e-5, 100), (1e-5, 100), (1, 3))
    _inequalities = 3

    def get_objs(self, x):
        a, b, height = x
        left, right = np.hypot(4, height), np.hypot(1, height)
        return np.array([a * left + b * right, 20 * left / (height * a)])

    def get_ineq_cons(self, x):
        volume, stress = self.get_objs(x)
        other = 80 * np.hypot(1, x[2]) / (x[2] * x[1])
        return np.array([volume - 0.1, stress - 1e5, other - 1e5])


class WeldedBeamProblem(_RWCMOP):
    """RCM04. Minimize fabrication cost and deflection over weld and beam dimensions."""

    name = "Welded beam design"
    _limits = ((0.125, 5), (0.1, 10), (0.1, 10), (0.125, 5))
    _inequalities = 4
    _load, _span, _young, _shear = 6000, 14, 30e6, 12e6

    def get_objs(self, x):
        h, length, depth, width = x
        cost = 1.10471 * h**2 * length + 0.04811 * depth * width * (self._span + length)
        deflection = 4 * self._load * self._span**3 / (self._young * width * depth**3)
        return np.array([cost, deflection])

    def get_ineq_cons(self, x):
        h, length, depth, width = x
        area = np.sqrt(2) * h * length
        radius = np.hypot(length, h + depth) / 2
        inertia = 2 * area * (length**2 / 12 + ((h + depth) / 2)**2)
        direct = self._load / area
        torsion = self._load * (self._span + length / 2) * radius / inertia
        stress = np.sqrt(direct**2 + direct * torsion * length / radius + torsion**2)
        bending = 6 * self._load * self._span / (width * depth**2)
        # The executable uses a sum under the radical in the buckling load.
        critical = 4.013 * self._young * np.hypot(depth, width**3) / (6 * self._span**2)
        critical *= 1 - depth / (2 * self._span) * np.sqrt(self._young / (4 * self._shear))
        return np.array([stress - 13600, bending - 30000, h - width, self._load - critical])


class DiscBrakeProblem(_RWCMOP):
    """RCM05. Minimize mass and stopping time over radii, force and friction surfaces."""

    name = "Disc brake design"
    _limits = ((55, 80), (75, 110), (1000, 3000), (11, 20))
    _inequalities = 4

    def get_objs(self, x):
        inner, outer, force, surfaces = x
        if outer <= inner:
            return np.full(2, np.inf)
        area, moment = outer**2 - inner**2, outer**3 - inner**3
        return np.array([4.9e-5 * area * (surfaces - 1), 9.82e6 * area / (force * surfaces * moment)])

    def get_ineq_cons(self, x):
        inner, outer, force, surfaces = x
        gap = 20 - (outer - inner)
        if outer <= inner:
            return np.array([gap, np.inf, np.inf, np.inf])
        area, moment = outer**2 - inner**2, outer**3 - inner**3
        return np.array([gap, force / (3.14 * area) - 0.4, 0.00222 * force * moment / area**2 - 1,
                         900 - 0.0266 * force * surfaces * moment / area])


class SpeedReducerProblem(_RWCMOP):
    """RCM06. Minimize mass and shaft stress. The third variable is a tooth count."""

    name = "Speed reducer design"
    _limits = ((2.6, 3.6), (0.7, 0.8), (16.51, 28.49), (7.3, 8.3), (7.3, 8.3), (2.9, 3.9), (5, 5.5))
    _inequalities = 11
    _nearest = (2,)
    differentiable = False

    @staticmethod
    def _stress(pitch, length, diameter, constant):
        return 10 * np.sqrt((745 * length / pitch)**2 + constant) / diameter**3

    def get_objs(self, x):
        width, module, teeth, l1, l2, d1, d2 = x
        gear = 0.7854 * width * module**2 * (10 * teeth**2 / 3 + 14.933 * teeth - 43.0934)
        shafts = 7.477 * (d1**3 + d2**3) + 0.7854 * (l1 * d1**2 + l2 * d2**2)
        mass = gear + shafts - 1.508 * width * (d1**2 + d2**2)
        return np.array([mass, self._stress(module * teeth, l1, d1, 1.69e7)])

    def get_ineq_cons(self, x):
        width, module, teeth, l1, l2, d1, d2 = x
        pitch = module * teeth
        return np.array([1 / (width * module * pitch) - 1 / 27, 1 / (width * pitch**2) - 1 / 397.5,
                         l1**3 / (pitch * d1**4) - 1 / 1.93, l2**3 / (pitch * d2**4) - 1 / 1.93,
                         pitch - 40, width / module - 12, 5 - width / module,
                         1.9 - l1 + 1.5 * d1, 1.9 - l2 + 1.1 * d2,
                         self._stress(pitch, l1, d1, 1.69e7) - 1300, self._stress(pitch, l2, d2, 1.575e8) - 850])


class GearTrainProblem(_RWCMOP):
    """RCM07. Minimize absolute ratio error and the largest of four tooth counts."""

    name = "Gear train design"
    _limits = ((11.51, 60.49),) * 4
    _inequalities = 1
    _nearest = (0, 1, 2, 3)
    differentiable = False

    def get_objs(self, x):
        a, b, c, d = x
        return np.array([abs(6.931 - c * d / (a * b)), max(x)])

    def get_ineq_cons(self, x):
        return np.array([self.get_objs(x)[0] / 6.931 - 0.5])


class FourBarPlaneTrussProblem(_RWCMOP):
    """RCM09. Minimize mass and compliance over four cross-sectional areas."""

    name = "Four bar plane truss"
    _limits = ((1, 3), (np.sqrt(2), 3), (np.sqrt(2), 3), (1, 3))

    def get_objs(self, x):
        a, b, c, d = x
        mass = 200 * (2 * a + np.sqrt(2) * (b + c) + d)
        compliance = 0.02 * (1 / a + np.sqrt(2) * (1 / b - 1 / c) + 1 / d)
        return np.array([mass, compliance])


class WaterResourceManagementProblem(_RWCMOP):
    """RCM11. Five cost and environmental indices for three design variables."""

    name = "Water resources management"
    _limits = ((0.01, 0.45), (0.01, 0.1), (0.01, 0.1))
    _objectives = 5
    _inequalities = 7

    def get_objs(self, x):
        a, b, c = x
        return np.array([106780.37 * (b + c) + 61704.67, 3000 * a, 305700 * 2289 * b / (0.06 * 2289)**0.65,
                         572250 * np.exp(2.74 - 39.75 * b + 9.9 * c), 25 * (1.39 / (a * b) + 4940 * c - 80)])

    def get_ineq_cons(self, x):
        product, c = x[0] * x[1], x[2]
        return np.array([0.00139 / product + 4.94 * c - 1.08, 0.000306 / product + 1.082 * c - 1.0986,
                         12.307 / product + 49408.24 * c + 4051.02 - 50000, 2.098 / product + 8046.33 * c - 16696.71,
                         2.138 / product + 7883.39 * c - 10705.04, 0.417 * product + 1721.26 * c - 2136.54,
                         0.164 / product + 631.13 * c - 604.48])


class MultipleDiskClutchBrakeProblem(_RWCMOP):
    """RCM14. Minimize mass and stopping time with five continuous variables."""

    name = "Multiple disk clutch brake design"
    _limits = ((60, 80), (90, 110), (1, 3), (0, 1000), (2, 9))
    _inequalities = 8

    @staticmethod
    def _state(x):
        inner, outer, _, force, surfaces = x
        area = outer**2 - inner**2
        moment = (2 / 3) * (outer**3 - inner**3)
        omega = np.pi * 250 / 30
        torque = 0.6 * force * surfaces * moment / area
        speed = omega * moment / (outer * inner)**2
        return np.pi * area, torque, speed, 55 * omega / (torque + 3)

    def get_objs(self, x):
        area, _, _, time = self._state(x)
        return np.array([area * x[2] * (x[4] + 1) * 7.8e-6, time])

    def get_ineq_cons(self, x):
        inner, outer, thickness, force, surfaces = x
        area, torque, speed, time = self._state(x)
        pressure = force / area
        return np.array([inner + 20 - outer, (surfaces + 1) * (thickness + 0.5) - 30, pressure - 1,
                         pressure * speed - 10, speed - 10, time - 15, 60 - torque, -time])


class BulkCarrierProblem(_RWCMOP):
    """RCM17. Minimize unit cost, light ship weight and negative annual cargo."""

    name = "Bulk carrier design"
    _limits = ((150, 274.32), (20, 32.31), (13, 25), (10, 11.71), (14, 18), (0.63, 0.75))
    _objectives = 3
    _inequalities = 9

    @staticmethod
    def _ship(x):
        length, beam, depth, draft, knots, block = x
        displacement = 1.025 * length * beam * draft * block
        froude = 0.5144 / np.sqrt(9.8065 * length)
        a = 4977.06 * block**2 - 8105.61 * block + 4456.51
        b = -10847.2 * block**2 + 12817 * block - 6960.32
        power = displacement**(2 / 3) * knots**3 / (a + b * froude)
        steel = 0.034 * length**1.7 * beam**0.6 * depth**0.4 * block**0.5
        outfit = length**0.8 * beam**0.6 * depth**0.3 * block**0.1
        light = steel + outfit + 0.17 * power**0.9
        return steel, outfit, power, light, displacement - light, froude

    def get_objs(self, x):
        steel, outfit, power, light, deadweight, _ = self._ship(x)
        sea_days = 5000 * x[4] / 24
        fuel = 0.19 * 24 * power / 1000 + 0.2
        cargo = deadweight - fuel * (sea_days + 5) - 2 * np.sqrt(deadweight)
        trips = 350 / (sea_days + 2 * (cargo / 8000 + 0.5))
        annual = cargo * trips
        capital = 0.26 * (2000 * steel**0.85 + 3500 * outfit + 2400 * power**0.8)
        running = 40000 * deadweight**0.3
        voyage = (105 * fuel * sea_days + 6.3 * deadweight**0.8) * trips
        return np.array([(capital + running + voyage) / annual, light, -annual])

    def get_ineq_cons(self, x):
        length, beam, depth, draft, _, block = x
        *_, deadweight, froude = self._ship(x)
        stability = 0.53 * draft + (0.085 * block - 0.002) * beam**2 / (draft * block)
        return np.array([6 - length / beam, length / depth - 15, length / draft - 19, draft - 0.45 * deadweight**0.31,
                         draft - 0.7 * depth - 0.7, froude - 0.32, 1 + 0.52 * depth + 0.07 * beam - stability,
                         3000 - deadweight, deadweight - 500000])


class FrontRailProblem(_RWCMOP):
    """RCM18. Minimize inverse absorbed energy and force ratios over height, width and thickness."""

    name = "Front rail design"
    _limits = ((136, 146), (56, 68), (1.4, 2.2))
    _inequalities = 3

    def get_objs(self, x):
        h, w, t = x
        energy = (-70973.4 + 958.656 * w + 614.173 * h - 3.827 * w * h + 57.023 * w * t
                  + 63.274 * h * t - 3.582 * w**2 - 1.4842 * h**2 - 1890.174 * t**2)
        force = 111.854 - 20.210 * w + 7.560 * h - 0.025 * w * h + 2.731 * w * t - 1.479 * h * t + 0.165 * w**2
        return np.array([14496.5 / energy, force / 234.9])

    def get_ineq_cons(self, x):
        h, w, t = x
        return np.array([(h - 136) * (h - 146), (w - 58) * (w - 66), (t - 1.4) * (t - 2.2)])


class ProcessSynthesisProblem(_RWCMOP):
    """RCM25. Two process objectives with one continuous and one binary variable."""

    name = "Process synthesis"
    _limits = ((0, 1.6), (-0.49, 1.49))
    _inequalities = 2
    _nearest = (1,)
    differentiable = False

    def get_objs(self, x):
        flow, switch = x
        return np.array([2 * flow + switch, -flow**2 - switch])

    def get_ineq_cons(self, x):
        return np.array([1.25 - x[0]**2 - x[1], x[0] + x[1] - 1.6])


class ProcessSynthesisAndDesignProblem(_RWCMOP):
    """RCM26. Two continuous variables and a binary switch with an exponential balance."""

    name = "Process synthesis and design"
    _limits = ((0.5, 1.4), (0.5, 1.4), (-0.49, 1.49))
    _equalities = 1
    _inequalities = 1
    _nearest = (2,)
    differentiable = False

    def get_objs(self, x):
        a, b, switch = x
        return np.array([2 * a + b - switch, -a**2 - b + a * switch])

    def get_eq_cons(self, x):
        return np.array([x[0] - 2 * np.exp(-x[1])])

    def get_ineq_cons(self, x):
        return np.array([x[1] - x[0] + x[2]])


class TwoReactorProblem(_RWCMOP):
    """RCM28. Minimize cost and combined feed with two binary reactor selections."""

    name = "Two reactor problem"
    _limits = ((0, 20), (0, 20), (0, 10), (0, 10), (-0.49, 1.49), (-0.49, 1.49), (0, 40))
    _equalities = 4
    _inequalities = 4
    _nearest = (4, 5)
    differentiable = False

    def get_objs(self, x):
        a, b, v1, v2, y1, y2, total = x
        return np.array([7.5 * y1 + 5.5 * y2 + 7 * v1 + 6 * v2 + 5 * total, a + b])

    def get_eq_cons(self, x):
        a, b, v1, v2, y1, y2, total = x
        z1 = -0.9 * np.expm1(-0.5 * v1) * a
        z2 = -0.8 * np.expm1(-0.4 * v2) * b
        return np.array([y1 + y2 - 1, z1 + z2 - 10, a + b - total, z1 * y1 + z2 * y2 - 10])

    def get_ineq_cons(self, x):
        a, b, v1, v2, y1, y2, _ = x
        return np.array([v1 - 10 * y1 - 1e-6, v2 - 10 * y2, a - 20 * y1, b - 20 * y2])


RCM02 = VibratingPlatformProblem
RCM03 = TwoBarTrussProblem
RCM04 = WeldedBeamProblem
RCM05 = DiscBrakeProblem
RCM06 = SpeedReducerProblem
RCM07 = GearTrainProblem
RCM09 = FourBarPlaneTrussProblem
RCM11 = WaterResourceManagementProblem
RCM14 = MultipleDiskClutchBrakeProblem
RCM17 = BulkCarrierProblem
RCM18 = FrontRailProblem
RCM25 = ProcessSynthesisProblem
RCM26 = ProcessSynthesisAndDesignProblem
RCM28 = TwoReactorProblem
