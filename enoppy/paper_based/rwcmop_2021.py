"""CEC 2021 constrained multiobjective engineering designs, RCM01 through RCM50.

See Kumar et al., A benchmark-suite of real-world constrained multi-objective
optimization problems and some baseline results (2021). The fourteen cases
already available in fsm_cmo_2026 retain their original implementations.

Study https://doi.org/10.1016/j.swevo.2021.100961
Reference software https://github.com/P-N-Suganthan/2021-RW-MOP
"""

from functools import partial

import numpy as np

from enoppy.paper_based import design_2020, fsm_cmo_2026, power_systems, rwco_2020
from enoppy.paper_based.fsm_cmo_2026 import _RWCMOP


class PressureVesselProblem(_RWCMOP):
    """RCM01. Fabrication cost and negative volume using two thickness codes."""

    name = "Pressure vessel cost and volume"
    _limits = ((0.51, 99.49),) * 2 + ((10, 200),) * 2
    _nearest = (0, 1)
    _inequalities = 2
    differentiable = False

    def get_objs(self, x):
        shell, head, radius, length = x
        thickness = shell / 16
        # The CEC evaluator uses the head code in the second cost term.
        cost = thickness * (1.7781 * radius**2 + 0.6224 * head * length + thickness * (3.1661 * length + 19.84 * radius))
        return np.array([cost, -np.pi * radius**2 * (length + 4 * radius / 3)])

    def get_ineq_cons(self, x):
        return np.array([0.00954 * x[2] - x[1] / 16, 0.0193 * x[2] - x[0] / 16])


class CarSideImpactProblem(_RWCMOP):
    """RCM08. Three crash responses with the nine CEC safety constraints."""

    name = "Car side impact"
    _objectives = 3
    _limits = ((0.5, 1.5), (0.45, 1.35), (0.5, 1.5), (0.5, 1.5), (0.875, 2.625), (0.4, 1.2), (0.4, 1.2))
    _inequalities = 9

    @staticmethod
    def _responses(x):
        a, b, c, d, e, f, g = x
        return 4.72 - 0.5 * d - 0.19 * b * c, 10.58 - 0.674 * a * b - 0.67275 * b, 16.45 - 0.489 * c * g - 0.843 * e * f

    def get_objs(self, x):
        a, b, c, d, e, f, g = x
        mass = 1.98 + 4.9 * a * 6.67 * b + 6.98 * c + 4.01 * d + 1.78 * e + 1e-5 * f + 2.73 * g
        force, middle, front = self._responses(x)
        return np.array([mass, force, (middle + front) / 2])

    def get_ineq_cons(self, x):
        a, b, c, d, e, f, g = x
        force, middle, _ = self._responses(x)
        return np.array([
            0.16 - 0.3717 * b * d - 0.0092928 * c,
            -0.059 - 0.0159 * a * b - 0.06486 * a - 0.019 * b * g + 0.0144 * b * e + 0.0154464 * f,
            0.42 - 0.61 * b - 0.031296 * c - 0.031872 * g + 0.227 * b**2,
            -0.106 + 0.00817 * e - 0.0587118 * a + 0.03099 * b * f - 0.018 * b * g + 0.030408 * c - 0.00364 * e * f - 0.018 * b**2,
            1.86 + 2.95 * c - 5.057 * a * b - 3.795 * b - 3.4431 * g + 1.45728,
            -3.02 + 3.818 * c - 4.2 * a * b + 1.27296 * f - 2.68065 * g,
            14.36 - 9.9 * b - 4.4505 * a, force - 4, middle - 9.9,
        ])


class TwoBarPlaneTrussProblem(_RWCMOP):
    """RCM10. Weight and displacement with two stress limits."""

    name = "Two-bar plane truss"
    _limits = ((0.1, 2), (0.5, 2.5))
    _inequalities = 2

    def get_objs(self, x):
        ratio, area = x
        length = np.hypot(1, ratio)
        displacement = 28.3 * length**3 * np.hypot(1, ratio**2) / (2 * np.sqrt(2) * 3e7 * ratio**2 * area)
        return np.array([56.6 * area * length, displacement])

    def get_ineq_cons(self, x):
        ratio, area = x
        stress = 104 * np.hypot(1, ratio) / (2 * np.sqrt(2) * ratio * area)
        return stress * np.array([1 + ratio, 1 - ratio]) - 2e4


class SimplySupportedBeamProblem(_RWCMOP):
    """RCM12. Area and deflection of a simply supported I-section."""

    name = "Simply supported I-beam"
    _limits = ((10, 80), (10, 50), (0.9, 5), (0.9, 5))
    _inequalities = 1

    @staticmethod
    def _inertia_factor(x):
        height, width, web, flange = x
        core = height - 2 * flange
        return web * core**3 + 2 * width * flange * (4 * flange**2 + 3 * height * core)

    def get_objs(self, x):
        height, width, web, flange = x
        return np.array([2 * width * flange + web * (height - 2 * flange), 600 * 200**3 / (4 * 2e4 * self._inertia_factor(x))])

    def get_ineq_cons(self, x):
        height, width, web, flange = x
        lateral = (height - 2 * flange) * web**3 + 2 * flange * width**3
        return np.array([180000 * height / self._inertia_factor(x) + 15000 * width / lateral - 16])


class ThreeObjectiveReducerProblem(fsm_cmo_2026.SpeedReducerProblem):
    """RCM13. Reducer mass and stresses on both shafts."""

    name = "Speed reducer with two shaft objectives"
    _objectives = 3

    def get_objs(self, x):
        return np.append(super().get_objs(x), self._stress(x[1] * x[2], x[4], x[6], 1.575e8))

    def get_ineq_cons(self, x):
        residuals = super().get_ineq_cons(x)
        residuals[-1] -= 1100 - 850
        return residuals


class SpringProblem(design_2020.CatalogueSpringProblem):
    """RCM15. Discrete spring volume and shear stress."""

    _objectives = 2

    def get_objs(self, x):
        return np.append(super().get_objs(x), self._stress(x[1], self.wire_sizes[int(x[2]) - 1]))


class RoundCantileverProblem(_RWCMOP):
    """RCM16. Cantilever mass and tip deflection given diameter and length."""

    name = "Round cantilever beam"
    _limits = ((0.01, 0.05), (0.2, 1))
    _inequalities = 2

    def get_objs(self, x):
        diameter, length = x
        return np.array([1950 * np.pi * length * diameter**2, 64 * length**3 / (3 * 207e6 * np.pi * diameter**4)])

    def get_ineq_cons(self, x):
        return np.array([32 * x[1] / (np.pi * x[0]**3) - 3e5, self.get_objs(x)[1] - 0.005])


class BatchPlantProblem(design_2020.BatchPlantProblem):
    """RCM19. Batch plant with the CEC half-unit bins for unit counts."""

    _objectives = 3


class ThrustBearingProblem(design_2020.HydrostaticBearingProblem):
    """RCM20. Minimize power loss and flow ratio for a hydrostatic bearing."""

    _objectives = 2


class TrainCrashProblem(_RWCMOP):
    """RCM21. Two quadratic response surfaces for high-speed train crash energy management."""

    name = "High-speed train crash energy management"
    _limits = ((1.3, 1.7), (2.5, 3.5)) + ((1.3, 1.7),) * 4
    _inequalities = 4
    # Intercept, linear terms, squares and pairwise interactions in lexicographic order.
    _coefficients = np.array([
        [1.3667145844797, -0.00904459793976106, -0.0016193573938033, -0.00758531275221425, -0.00440727360327102,
         -0.00572216860791644, -0.00936039926190721, 2.62510221107328e-06, 4.92982681358861e-07, 2.25524989067108e-06,
         1.84605439400301e-06, 2.17175358243416e-06, 3.90158043948054e-06, 4.55276994245781e-07, -6.37013576290982e-07,
         8.26736480446359e-07, 5.66352809442276e-08, -3.20213897443278e-07, 1.18015467772812e-08, 9.25820391546515e-08,
         -1.05705364119837e-07, -4.74797783014687e-07, -5.02319867013788e-07, 9.54284258085225e-07, 1.80533309229454e-07,
         -1.07938022118477e-06, -1.81370642220182e-07, -2.24238851688047e-07],
        [-1.19896668942683, 3.04107017009774, 1.23535701600191, 2.13882039381528, 2.33495178382303, 2.68632494801975,
         3.43918953617606, -0.000789144544980703, -0.000206085185698215, -0.000715269900037858, -0.00078449237573837,
         -0.000931396896237177, -0.00140826531972195, -0.000160434988248392, 0.00020824655419411, -0.00030530659653553,
         -8.10145973591615e-05, 6.94728759651311e-05, 1.18015467772812e-08, 9.25820391546515e-08, -1.05705364119837e-07,
         0.000169935290196781, 2.32421829190088e-05, -0.00020808624041163476, 1.75576341867273e-05, 0.000268422081654044,
         4.39852066801981e-05, 2.96785446021357e-05],
    ])

    def get_objs(self, x):
        i, j = np.triu_indices(6, 1)
        return self._coefficients @ np.r_[1, x, x**2, x[i] * x[j]]

    def get_ineq_cons(self, x):
        first, second = self.get_objs(x)
        return np.array([first - 5, -first, second - 28, -second])


class PoolingProblem(rwco_2020.HaverlyPoolingProblem):
    """RCM22. Haverly blending with the two cost components separated."""

    def __init__(self, f_penalty=None):
        super().__init__(f_penalty)
        self._n_objs = 2

    def get_objs(self, x):
        return np.array([-9 * x[0] - 15 * x[1] + 6 * x[2] + 16 * x[3], 10 * (x[4] + x[5])])


class ReactorNetworkProblem(rwco_2020.ReactorNetworkDesignProblem):
    """RCM23. Negative product yield and reactor size."""

    def __init__(self, f_penalty=None):
        super().__init__(f_penalty)
        self._n_objs = 2

    def get_objs(self, x):
        return np.array([-x[3], np.sqrt(x[4]) + np.sqrt(x[5])])

    def get_eq_cons(self, x):
        return super().get_eq_cons(x)[[0, 2, 1, 3]]


class HeatExchangerProblem(rwco_2020.HeatExchangerNetworkDesignCase1Problem):
    """RCM24. Network cost and two signed heat-transfer balance objectives."""

    def __init__(self, f_penalty=None):
        super().__init__(f_penalty)
        self._n_objs = 3
        self._n_cons = self._n_eq_cons = 6

    def get_objs(self, x):
        return np.array([super().get_objs(x)[0], 200 * x[0] * x[3] - x[2], 200 * x[1] * x[5] - x[4]])

    def get_eq_cons(self, x):
        _, _, q1, d1, q2, d2, t1, t2, t3 = x
        return np.array([q1 - 1e4 * (t1 - 100), q2 - 1e4 * (300 - t1), q1 - 1e4 * (600 - t2), q2 - 1e4 * (900 - t3),
                         d1 * np.log((abs(t2 - 100) + 1e-6) / (abs(600 - t1) + 1e-6)) - t2 + t1 + 500,
                         d2 * np.log((abs(t3 - t1) + 1e-6) / 600) - t3 + t1 + 600])


class ProcessFlowsheetProblem(_RWCMOP):
    """RCM27. Two continuous process settings and a binary selection."""

    name = "Process flowsheet"
    _limits = ((0.2, 1), (-2.22554, -1), (-0.49, 1.49))
    _inequalities = 3
    _nearest = (2,)
    differentiable = False

    def get_objs(self, x):
        return np.array([5 * (0.5 - x[0])**2 + 0.8 - 0.7 * x[2], x[0] - x[2]])

    def get_ineq_cons(self, x):
        return np.array([-np.exp(x[0] - 0.2) - x[1], x[1] + 1.1 * x[2] - 1, x[0] - x[2] - 0.2])


class ProcessSynthesisProblem(rwco_2020.ProcessSynthesis02Problem):
    """RCM29. Separate binary and continuous process synthesis costs."""

    _integer_indices = ()
    differentiable = False

    def __init__(self, f_penalty=None):
        super().__init__(f_penalty)
        self._n_objs = 2
        self._bounds[3:] = [(-0.49, 1.49)] * 4

    def amend_position(self, x, lb=None, ub=None):
        design = super().amend_position(x, lb, ub)
        design[3:] = np.floor(design[3:] + 0.5)
        return design

    def get_objs(self, x):
        return np.array([np.sum((1 - x[3:6])**2) - np.log(abs(1 + x[6]) + 1e-6), np.sum(([1, 2, 3] - x[:3])**2)])


class InverterProblem(design_2020.InverterProblem):
    """RCM30 to RCM35. Harmonic distortion and squared modulation error."""

    _objectives = 2
    _equalities = 0

    def get_objs(self, x):
        distortion, fundamental = self._components(x)
        return np.array([distortion, (fundamental - self._modulation)**2])

    def get_eq_cons(self, x):
        return np.empty(0)


RCM01 = PressureVesselProblem
RCM02 = fsm_cmo_2026.RCM02
RCM03 = fsm_cmo_2026.RCM03
RCM04 = fsm_cmo_2026.RCM04
RCM05 = fsm_cmo_2026.RCM05
RCM06 = fsm_cmo_2026.RCM06
RCM07 = fsm_cmo_2026.RCM07
RCM08 = CarSideImpactProblem
RCM09 = fsm_cmo_2026.RCM09
RCM10 = TwoBarPlaneTrussProblem
RCM11 = fsm_cmo_2026.RCM11
RCM12 = SimplySupportedBeamProblem
RCM13 = ThreeObjectiveReducerProblem
RCM14 = fsm_cmo_2026.RCM14
RCM15 = SpringProblem
RCM16 = RoundCantileverProblem
RCM17 = fsm_cmo_2026.RCM17
RCM18 = fsm_cmo_2026.RCM18
RCM19 = BatchPlantProblem
RCM20 = ThrustBearingProblem
RCM21 = TrainCrashProblem
RCM22 = PoolingProblem
RCM23 = ReactorNetworkProblem
RCM24 = HeatExchangerProblem
RCM25 = fsm_cmo_2026.RCM25
RCM26 = fsm_cmo_2026.RCM26
RCM27 = ProcessFlowsheetProblem
RCM28 = fsm_cmo_2026.RCM28
RCM29 = ProcessSynthesisProblem
RCM30 = partial(InverterProblem, levels=3)
RCM31 = partial(InverterProblem, levels=5)
RCM32 = partial(InverterProblem, levels=7)
RCM33 = partial(InverterProblem, levels=9)
RCM34 = partial(InverterProblem, levels=11)
RCM35 = partial(InverterProblem, levels=13)
RCM36 = partial(power_systems.PhasePlanningProblem, case=36)
RCM37 = partial(power_systems.PhasePlanningProblem, case=37)
RCM38 = partial(power_systems.PhasePlanningProblem, case=38)
RCM39 = partial(power_systems.PhasePlanningProblem, case=39)
RCM40 = partial(power_systems.MultiObjectivePowerFlowProblem, case=40)
RCM41 = partial(power_systems.MultiObjectivePowerFlowProblem, case=41)
RCM42 = partial(power_systems.MultiObjectivePowerFlowProblem, case=42)
RCM43 = partial(power_systems.MultiObjectivePowerFlowProblem, case=43)
RCM44 = partial(power_systems.MultiObjectivePowerFlowProblem, case=44)
RCM45 = partial(power_systems.MultiObjectivePowerFlowProblem, case=45)
RCM46 = partial(power_systems.MultiObjectivePowerFlowProblem, case=46)
RCM47 = partial(power_systems.DroopPlanningProblem, case=47)
RCM48 = partial(power_systems.DroopPlanningProblem, case=48)
RCM49 = partial(power_systems.DroopPlanningProblem, case=49)
RCM50 = power_systems.EnvironmentalDispatchProblem
