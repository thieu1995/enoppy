#!/usr/bin/env python
# Created by "Thieu" at 16:38, 05/05/2023 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

"""Eight multi-objective designs studied by Luo et al. (2023).

See https://doi.org/10.1007/s00158-023-03568-y for the experiments.
The benchmark corrections log records differences from other formulations.
"""

import numpy as np
from enoppy.engineer import Engineer
from enoppy.utils.encoder import LabelEncoder


class SpeedReducerProblem(Engineer):
    """Minimize reducer weight and first-shaft stress.

    The vector gives width, module, tooth count, two shaft lengths and
    two shaft diameters. Only the tooth count is truncated.
    """

    name = "Speed Reducer Design Problem"
    _integer_indices = (2,)

    def __init__(self, f_penalty=None):
        super().__init__()
        self._n_dims = 7
        self._n_objs = 2
        self._n_cons = 11
        self._bounds = [(2.6, 3.6), (0.7, 0.8), (17, 28), (7.3, 8.3), (7.3, 8.3), (2.9, 3.9), (5.0, 5.5)]
        self.check_penalty_func(f_penalty)

    def get_objs(self, x):
        f1 = 0.7854 * x[0] * x[1]**2 * (14.9334 * x[2] + 3.3333 * x[2]**2 - 43.0934) - 1.508 * x[0] * (x[5]**2 + x[6]**2) \
            + 0.7854 * (x[3] * x[5]**2 + x[4] * x[6]**2) + 7.4777 * (x[5]**3 + x[6]**3)
        f2 = np.sqrt((745 * x[3] / (x[1] * x[2]))**2 + 16.9 * 10**6) / (0.1 * x[5]**3)
        return np.array([f1, f2])

    def get_ineq_cons(self, x):
        g1 = 27 / (x[0] * x[2] * x[1]**2) - 1
        g2 = 397.5 / (x[0] * x[1]**2 * x[2]**2) - 1
        g3 = 1.93 * x[3]**3 / (x[1] * x[2] * x[5]**4) - 1
        g4 = 1.93 * x[4]**3 / (x[1] * x[2] * x[6]**4) - 1
        g5 = x[1] * x[2] / 40 - 1
        g6 = x[0] / (12 * x[1]) - 1
        g7 = 5 * x[1] / x[0] - 1
        g8 = (1.5 * x[5] + 1.9) / x[3] - 1
        g9 = (1.1 * x[6] + 1.9) / x[4] - 1
        g10 = np.sqrt((745 * x[3] / (x[1] * x[2]))**2 + 16.9 * 10**6) / (0.1 * x[5]**3) - 1100 - 1
        g11 = np.sqrt((745 * x[4] / (x[1] * x[2]))**2 + 157.5 * 10**6) / (0.1 * x[6]**3) - 850 - 1
        return np.array([g1, g2, g3, g4, g5, g6, g7, g8, g9, g10, g11])


class SpringProblem(Engineer):
    """Minimize wire volume and stress using a discrete diameter catalogue.

    A candidate contains a zero-based wire index, mean coil diameter
    and coil count. Decoding replaces the index with a physical diameter
    from the sorted catalogue and truncates the number of coils.
    """

    name = "Spring Design Problem"
    _integer_indices = (2,)

    def __init__(self, f_penalty=None):
        super().__init__()
        self._n_dims = 3
        self._n_objs = 2
        self._n_cons = 8
        self.x0 = [0.009, 0.0095, 0.0104, 0.0118, 0.0128, 0.0132, 0.014,
                   0.015, 0.0162, 0.0173, 0.018, 0.020, 0.023, 0.025,
                   0.028, 0.032, 0.035, 0.041, 0.047, 0.054, 0.063,
                   0.072, 0.080, 0.092, 0.0105, 0.120, 0.135, 0.148,
                   0.162, 0.177, 0.192, 0.207, 0.225, 0.244, 0.263,
                   0.283, 0.307, 0.331, 0.362, 0.394, 0.4375, 0.500]
        self.le = LabelEncoder()
        self.le.fit(self.x0)
        self._bounds = [(0, 41.99), (1.0, 30.0), (1, 32)]
        self.check_penalty_func(f_penalty)

    def amend_position(self, x, lb=None, ub=None):
        x = super().amend_position(x, lb, ub)
        x[0] = self.le.inverse_transform([int(x[0])])[0]
        return x

    def get_objs(self, x):
        d, D, N = x
        C = D / d
        cf = (4 * C - 1) / (4 * C - 4) + 0.615 / C
        f1 = 0.25 * np.pi ** 2 * d ** 2 * D * (N + 2)
        f2 = 8000 * cf * D / (np.pi * d ** 3)
        return np.array([f1, f2])

    def get_ineq_cons(self, x):
        d, D, N = x
        K = 11.5e6 * d ** 4 / (8 * N * D ** 3)
        lf = 1.05 * d * (N + 2) + 1000 / K
        f1, f2 = self.get_objs(x)
        return np.array([f1 - 30, f2 - 189000, lf - 14, 0.2 - d,
                         d + D - 3, 3 - D / d, 300 / K - 6, 1.25 - 700 / K])


class HydrostaticThrustBearingProblem(Engineer):
    """Minimize power loss and flow ratio for a hydrostatic bearing.

    Use outer radius, recess radius, viscosity and feed flow in this order.
    Equal radii give a singular film. See the comparison with RC25 and RCM20
    in the engineering guide.
    """

    name = "Hydrostatic thrust bearing design problem"

    def __init__(self, f_penalty=None):
        super().__init__()
        self._n_dims = 4
        self._n_objs = 2
        self._n_cons = 7
        self.gamma = 0.0307
        self.g = 386.4
        self.N = 750
        self.Ws = 101000
        self.Pmax = 1000
        self.DeltaTmax = 50
        self.hmin = 0.001
        self.C = 0.5
        self.C1 = 10.04
        self.n = -3.55
        self._bounds = [(1., 16.), (1., 16.), (1e-6, 16e-6), (1., 16.)]
        self.check_penalty_func(f_penalty)

    def _bearing_state(self, x):
        R, R0, mu, Q = x
        P = (np.log10(np.log10(8.122e6 * mu + 0.8)) - self.C1) / self.n
        delta_t = 2 * (10**P - 560)
        loss = 9336 * Q * self.gamma * self.C * delta_t
        h = (2 * np.pi * self.N / 60)**2 * 2 * np.pi * mu / loss * (R**4 - R0**4) / 4
        if h == 0:
            # Equal radii leave no film area. Pressure and the flow ratio are undefined.
            return delta_t, loss, h, np.inf, np.inf, np.inf
        pressure_factor = 6 * mu * Q / (np.pi * h**3)
        pressure = pressure_factor * np.log(R / R0)
        flow_ratio = self.gamma / (self.g * pressure) * Q / (2 * np.pi * R * h)
        return delta_t, loss, h, pressure, pressure_factor, flow_ratio

    def get_objs(self, x):
        _, loss, _, pressure, _, flow_ratio = self._bearing_state(x)
        return np.array([(x[3] * pressure / 0.7 + loss) / 12, flow_ratio])

    def get_ineq_cons(self, x):
        delta_t, _, h, pressure, factor, flow_ratio = self._bearing_state(x)
        # Cancel log(R / R0) in the load and the annular area in the mean pressure.
        load = np.pi * factor * (x[0]**2 - x[1]**2) / 2 if h != 0 else 0.0
        return np.array([self.Ws - load, pressure - self.Pmax, delta_t - self.DeltaTmax,
                         self.hmin - h, x[1] - x[0], flow_ratio - 0.001, factor / 2 - 5000])


class VibratingPlatformProblem(Engineer):
    """Minimize negative fundamental frequency and material cost.

    The three layer boundaries precede the width and length. Stiffness
    and mass must both be positive for the frequency to be defined.
    """

    name = "Vibrating platform design problem"

    def __init__(self, f_penalty=None):
        super().__init__()
        self._n_dims = 5
        self._n_objs = 2
        self._n_cons = 5
        # Define constants
        self.E1 = 70 * 10 ** 9
        self.E2 = 1.6 * 10 ** 9
        self.E3 = 200 * 10 ** 9
        self.rho1 = 2770
        self.rho2 = 100
        self.rho3 = 7780
        self.c1 = 1500
        self.c2 = 500
        self.c3 = 800
        self._bounds = [(0.05, 0.5), (0.2, 0.5), (0.2, 0.6), (0.35, 0.5), (3, 6)]
        self.check_penalty_func(f_penalty)

    def get_objs(self, x):
        d1, d2, d3, b, L = x
        EI = (2 * b / 3) * (self.E1 * d1**3 - self.E2 * (d1**3 - d2**3) - self.E3 * (d2**3 - d3**3))
        mu = 2 * b * (self.rho1 * d1 - self.rho2 * (d1 - d2) - self.rho3 * (d2 - d3))
        # A nonphysical layer order can produce negative stiffness or mass.
        f1 = -np.pi / (2 * L**2) * np.sqrt(EI / mu) if EI > 0 and mu > 0 else np.inf
        f2 = 2 * b * L * (self.c1 * d1 - self.c2 * (d1 - d2) - self.c3 * (d2 - d3))
        return np.array([f1, f2])

    def get_ineq_cons(self, x):
        d1, d2, d3, b, L = x
        mu = 2 * b * (self.rho1 * d1 - self.rho2 * (d1 - d2) - self.rho3 * (d2 - d3))
        g1 = mu * L - 2800
        g2 = d1 - d2
        g3 = d2 - d1 - 0.15
        g4 = d2 - d3
        g5 = d3 - d2 - 0.01
        return np.array([g1, g2, g3, g4, g5])


class CarSideImpactProblem(Engineer):
    """Minimize mass, impact force and mean side intrusion velocity.

    Seven thicknesses determine ten limits. The last three check the
    impact force and the two velocities used in the objective vector.
    """

    name = "Car side impact design problem"

    def __init__(self, f_penalty=None):
        super().__init__()
        self._n_dims = 7
        self._n_objs = 3
        self._n_cons = 10
        self._bounds = [(0.5, 1.5), (0.45, 1.35), (0.5, 1.5), (0.5, 1.5), (0.875, 2.625), (0.4, 1.2), (0.4, 1.2)]
        self.check_penalty_func(f_penalty)

    def get_objs(self, x):
        c1 = np.array([4.90, 6.67, 6.98, 4.01, 1.78, 1e-5, 2.73])
        V_mbp = 10.58 - 0.67275 * x[1] - 0.674 * x[0] * x[1]
        V_fd = 16.45 - 0.489 * x[2] * x[6] - 0.843 * x[4] * x[5]
        f1 = np.dot(c1, x) + 1.98
        f2 = 4.72 - 0.19 * x[1] * x[2] - 0.5 * x[3]
        f3 = 0.5 * (V_mbp + V_fd)
        return np.array([f1, f2, f3])

    def get_ineq_cons(self, x):
        V_mbp = 10.58 - 0.67275 * x[1] - 0.674 * x[0] * x[1]
        V_fd = 16.45 - 0.489 * x[2] * x[6] - 0.843 * x[4] * x[5]
        g1 = 1.16 - 0.0092928 * x[2] - 0.3717 * x[1] * x[3] - 1
        g2 = 0.261 - 0.06486 * x[0] + 0.0154464 * x[5] - 0.0159 * x[0] * x[1] - 0.019 * x[1] * x[6] + 0.0144 * x[2] * x[4] - 0.32
        g3 = 0.214 - 0.0587118 * x[0] + 0.018 * x[1]**2 + 0.030408 * x[2] + 0.00817 * x[4] + 0.03099 * x[1] * x[5] - 0.018 * x[1] * x[6] - 0.00364 * x[4] * x[5] - 0.32
        g4 = 0.74 - 0.61 * x[1] + 0.227 * x[1]**2 - 0.031296 * x[2] - 0.031872 * x[6] - 0.32
        g5 = 28.98 + 3.818 * x[2] + 1.27296 * x[5] - 2.68065 * x[6] - 4.2 * x[0] * x[1] - 32
        g6 = 33.86 - 3.795 * x[1] + 2.95 * x[2] - 3.4431 * x[6] - 5.057 * x[0] * x[1] + 1.45728 - 32
        g7 = 46.36 - 4.4505 * x[0] - 9.9 * x[1] - 32
        g8 = 4.72 - 0.19 * x[1] * x[2] - 0.5 * x[3] - 4
        g9 = V_mbp - 9.9
        g10 = V_fd - 15.7
        return np.array([g1, g2, g3, g4, g5, g6, g7, g8, g9, g10])


class WaterResourceManagementProblem(Engineer):
    """Minimize five water resource costs subject to seven limits.

    The third objective uses 30570 in this variant. Use RCM11 for the
    different coefficients in the CEC 2021 competition.
    """

    name = "Water resource management problem"

    def __init__(self, f_penalty=None):
        super().__init__()
        self._n_dims = 3
        self._n_objs = 5
        self._n_cons = 7
        self._bounds = [(0.01, 0.45), (0.01, 0.1), (0.01, 0.1)]
        self.check_penalty_func(f_penalty)

    def get_objs(self, x):
        f1 = 106780.37 * (x[1] + x[2]) + 61704.67
        f2 = 3000 * x[0]
        f3 = 30570 * 2289 * x[1] / (0.06 * 2289)**0.65
        f4 = 250 * 2289 * np.exp(2.74 - 39.75 * x[1] + 9.9 * x[2])
        f5 = 25 * (1.39 / (x[0] * x[1]) + 4940 * x[2] - 80)
        return np.array([f1, f2, f3, f4, f5])

    def get_ineq_cons(self, x):
        t = x[0] * x[1]
        g1 = 4.94 * x[2] + 0.00139 / t - 1.08
        g2 = 1.082 * x[2] + 0.000306 / t - 1.0986
        g3 = 49408.24 * x[2] + 12.307 / t - 54051.02
        g4 = 8046.33 * x[2] + 2.098 / t - 16696.71
        g5 = 7883.39 * x[2] + 2.138 / t - 10705.04
        g6 = 1721.26 * x[2] + 0.417 * t - 2136.54
        g7 = 631.13 * x[2] + 0.164 / t - 604.48
        return np.array([g1, g2, g3, g4, g5, g6, g7])


class BulkCarriersProblem(Engineer):
    """Minimize transport cost per tonne, lightship mass and negative annual cargo.

    The candidate gives length, beam, depth and draft in metres, speed
    in knots and block coefficient. Voyage accounting and the draft ratio
    follow Augusto et al., Appendix A, https://doi.org/10.1590/S0101-74382012005000014.
    For the separate CEC 2021 scoring conventions see RCM17.
    """

    name = "Bulk carriers design problem"

    def __init__(self, f_penalty=None):
        super().__init__()
        self._n_dims = 6
        self._n_objs = 3
        self._n_cons = 9
        self._bounds = [(150, 274.32), (20, 32.31), (13, 25), (10, 11.71), (14., 18.), (0.63, 0.75)]
        self.check_penalty_func(f_penalty)

    @staticmethod
    def _ship(x):
        """Return the common load and power terms for cost and feasibility."""
        L, B, D, T, Vk, CB = x
        Ws = 0.034 * L ** 1.7 * B ** 0.7 * D ** 0.4 * CB ** 0.5
        Wo = L ** 0.8 * B ** 0.6 * D ** 0.3 * CB ** 0.1
        a = 4456.51 - 8105.61 * CB + 4977.06 * CB ** 2
        b = -6960.32 + 12817 * CB - 10847.2 * CB ** 2
        Fn = 0.5144 * Vk / (9.8065 * L) ** 0.5
        P = (1.025 * L * B * T * CB) ** (2. / 3) * Vk ** 3 / (a + b * Fn)
        Wm = 0.17 * P ** 0.9
        Wls = Ws + Wo + Wm
        Dwt = 1.025 * L * B * T * CB - Wls
        return Ws, Wo, P, Wls, Dwt, Fn

    def get_objs(self, x):
        Ws, Wo, P, Wls, Dwt, _ = self._ship(x)
        # A knot is one nautical mile per hour on the 5000-mile round trip.
        Sd = 5000 / (24 * x[4])
        Dc = 0.19 * 24 * P / 1000 + 0.2
        Dcwt = Dwt - Dc * (Sd + 5) - 2 * Dwt ** 0.5
        Rtpa = 350 / (Sd + 2 * Dcwt / 8000 + 2 * 0.5)
        Ca = Dcwt * Rtpa
        Cv = Rtpa * (105 * Dc * Sd + 6.3 * Dwt ** 0.8)
        Cr = 40000 * Dwt ** 0.3
        # Annual capital cost is 20 percent of the ship cost.
        Cc = 0.2 * 1.3 * (2000 * Ws ** 0.85 + 3500 * Wo + 2400 * P ** 0.8)
        f1 = (Cc + Cr + Cv) / Ca
        f2 = Wls
        f3 = -Ca
        return np.array([f1, f2, f3])

    def get_ineq_cons(self, x):
        L, B, D, T, _, CB = x
        *_, Dwt, Fn = self._ship(x)
        g1 = -L / B + 6
        g2 = L / D - 15
        g3 = L / T - 19
        g4 = T - 0.45 * Dwt ** 0.31
        g5 = T - 0.7 * D - 0.7
        g6 = Fn - 0.32
        g7 = -0.53 * T - ((0.085 * CB - 0.002) * B ** 2) / (T * CB) + (1 + 0.52 * D) + 0.07 * B
        g8 = -Dwt + 3000
        g9 = Dwt - 500000
        return np.array([g1, g2, g3, g4, g5, g6, g7, g8, g9])


class MultiProductBatchPlantProblem(Engineer):
    """Minimize capital cost, operating cost and production time.

    Specify three equipment counts, three stage volumes, two cycle times
    and two batch sizes. The ten constraints use the RC14 joint capacities.
    """

    name = "Multi-product batch plant problem"
    _integer_indices = (0, 1, 2)

    def __init__(self, f_penalty=None):
        super().__init__()
        self._n_dims = 10
        self._n_objs = 3
        self.N = 2
        self.M = 3
        self._n_cons = 1 + self.M + self.N * self.M
        self.alpha = np.array([250, 250, 250])
        self.beta = np.array([0.6, 0.6, 0.6])
        self.H = 6000
        self.Q = np.array([40000, 20000])
        self.S = np.array([[2, 3, 4], [4, 6, 3]])
        self.t = np.array([[8, 20, 8], [16, 4, 4]])
        self._bounds = [(1, 3.99)] * self.M + [(250, 2500)] * self.M + [(6, 20), (4, 16), (40, 700), (10, 450)]
        self.check_penalty_func(f_penalty)

    def _production_time(self, x):
        return self.Q[0] * x[6] / x[8] + self.Q[1] * x[7] / x[9]

    def get_objs(self, x):
        f1 = np.sum(self.alpha * x[:self.M] * np.power(x[self.M:2 * self.M], self.beta))
        f2 = 65 * (self.Q[0] / x[8] + self.Q[1] / x[9]) + 0.08 * self.Q[0] + 0.1 * self.Q[1]
        return np.array([f1, f2, self._production_time(x)])

    def get_ineq_cons(self, x):
        # Keep each stage and product separate so slack cannot cancel a violation.
        horizon = self._production_time(x) - self.H
        capacity = self.S.T @ x[8:10] - x[3:6]
        timing = self.t - np.outer(x[6:8], x[:3])
        return np.concatenate(([horizon], capacity, timing.ravel()))


SRP = SpeedReducerProblem
SP = SpringProblem
HTBP = HydrostaticThrustBearingProblem
VPP = VibratingPlatformProblem
CSP = CarSideImpactProblem
WRMP = WaterResourceManagementProblem
BCP = BulkCarriersProblem
MPBPP = MultiProductBatchPlantProblem
