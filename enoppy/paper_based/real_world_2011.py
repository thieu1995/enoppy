"""Signal, materials, process control and power system benchmarks from CEC 2011.

The CEC report and executable differ on some cases. See the engineering
guide for the numerical conventions and the objective directions used here.

Report and evaluator https://github.com/P-N-Suganthan/CEC-2011--Real_World_Problems
"""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm
from scipy.spatial.distance import pdist, squareform

from enoppy.paper_based._base import _FixedProblem
from enoppy.paper_based.data import _table


class FMSoundProblem(_FixedProblem):
    """F1. Estimate three nested FM amplitudes and frequencies from 101 samples."""

    name = "FM sound parameter estimation"
    _limits = ((-6.4, 6.35),) * 6

    @staticmethod
    def waveform(x):
        """Synthesize the samples, including both endpoints of the observation interval."""
        a, b, c, d, e, f = x
        t = 2 * np.pi * np.arange(101) / 100
        return a * np.sin(b * t + c * np.sin(d * t + e * np.sin(f * t)))

    def get_objs(self, x):
        error = self.waveform(x) - self.waveform([1, 5, -1.5, 4.8, 2, 4.9])
        return np.array([error @ error])


def _cluster_bounds():
    widths = 4 + np.arange(27) // 3 / 4
    return ((0, 4), (0, 4), (0, np.pi)) + tuple((-w, w) for w in widths)


class LennardJonesProblem(_FixedProblem):
    """F2. Ten-atom cluster energy with one Cartesian triplet per atom."""

    name = "Lennard-Jones cluster"
    _limits = _cluster_bounds()

    def get_objs(self, x):
        distances = pdist(x.reshape(-1, 3))
        if distances.min() == 0:
            return np.array([np.inf])
        inverse = distances**-6
        return np.array([inverse @ (inverse - 2)])


class CatalystBlendProblem(_FixedProblem):
    """F3. Maximize outlet benzene by minimizing its negative scaled concentration."""

    name = "Bifunctional catalyst blend"
    _limits = ((0.6, 0.9),)
    _coefficients = np.array([
        [0.002918487, -0.008045787, 0.006749947, -0.001416647],
        [9.509977, -35.00994, 42.83329, -17.33333],
        [26.82093, -95.56079, 113.0398, -44.29997],
        [208.7241, -719.8052, 827.7466, -316.6655],
        [1.350005, -6.850027, 12.16671, -6.666689],
        [0.01921995, -0.07945320, 0.1105660, -0.05033333],
        [0.1323596, -0.4692550, 0.5539323, -0.2166664],
        [7.339981, -25.27328, 29.93329, -11.99999],
        [-0.3950534, 1.679353, -1.777829, 0.4974987],
        [-0.00002504665, 0.01005854, -0.01986696, 0.009833470],
    ])

    def outlet(self, x):
        """Return all seven mass fractions for a constant catalyst blend."""
        rates = self._coefficients @ (x[0] ** np.arange(4))
        # Each first-order reaction transfers mass between two species.
        matrix = np.zeros((7, 7))
        edges = [(0, 1), (1, 2), (1, 4), (4, 1), (4, 3), (3, 4), (5, 4), (4, 5), (4, 6), (6, 4)]
        for rate, (source, target) in zip(rates, edges):
            matrix[source, source] -= rate
            matrix[target, source] += rate
        # Terminal point from the report, equation (15).
        return expm(2000 * matrix)[:, 0]

    def get_objs(self, x):
        return np.array([-1000 * self.outlet(x)[-1]])


class StirredTankProblem(_FixedProblem):
    """F4. Integrated tracking error and coolant cost for constant reactor control."""

    name = "Nonlinear stirred tank reactor"
    _limits = ((0, 5),)

    def get_objs(self, x):
        control = x[0]

        def derivative(t, state):
            temperature, concentration, _ = state
            reaction = (concentration + 0.5) * np.exp(25 * temperature / (temperature + 2))
            return [reaction - (2 + control) * (temperature + 0.25), 0.5 - concentration - reaction,
                    temperature**2 + concentration**2 + 0.1 * control**2]

        # The integrator probes the smallest representable step at t = 0.
        with np.errstate(under="ignore"):
            solution = solve_ivp(derivative, (0, 0.72), [0.09, 0.09, 0], rtol=1e-9, atol=1e-11)
        return np.array([solution.y[2, -1] if solution.success else np.inf])


class SiliconClusterProblem(_FixedProblem):
    """F5 and F6. CEC Tersoff silicon cluster model B or C, ten Cartesian triplets."""

    name = "Silicon cluster"
    _limits = _cluster_bounds()
    _models = {
        "B": (3, 0.2, 3264.7, 95.373, 3.2394, 1.3258, 4.8381, 2.0417, 22.956, 0.33675, 0),
        "C": (2.85, 0.15, 1830.8, 471.18, 2.4799, 1.7322, 1.0039e5, 16.218, 0.78734, 1.0999e-6, -0.59826),
    }

    def __init__(self, model="B", f_penalty=None):
        if model not in self._models:
            raise ValueError("model must be 'B' or 'C'")
        self.model = model
        super().__init__(f_penalty)
        self.paras["model"] = model

    def get_objs(self, x):
        radius, width, repulsion, attraction, alpha, beta, c, d, n, gamma, h = self._models[self.model]
        distances = pdist(x.reshape(-1, 3))
        if distances.min() == 0:
            return np.array([np.inf])
        distance = squareform(distances)
        cutoff = 0.5 - 0.5 * np.sin(np.pi / 2 * np.clip((distance - radius) / width, -1, 1))
        np.fill_diagonal(cutoff, 0)
        i, j = np.nonzero(cutoff)
        rij = distance[i, j]
        # Only triples of distinct atoms with both bonds inside the cutoff contribute.
        pairs, k = np.nonzero((cutoff[i] > 0) & (np.arange(len(distance)) != j[:, None]))
        rik = distance[i[pairs], k]
        rjk = distance[j[pairs], k]
        bond = rij[pairs]
        # The CEC software cubes r_jk in this term.
        angular = (rik**2 + bond**2 - rjk**3) / (2 * rik * bond)
        weight = 1 + (c / d)**2 - c**2 / (d**2 + (h - angular)**2)
        environment = np.zeros_like(rij)
        np.add.at(environment, pairs, cutoff[i[pairs], k] * weight * np.exp((beta * (bond - rik))**3))
        # Compute the bond order in log space to avoid overflow for model B.
        with np.errstate(divide="ignore", under="ignore"):
            order = np.exp(-0.5 / n * np.logaddexp(0, n * np.log(gamma * environment)))
        energy = repulsion * np.exp(-alpha * rij) - order * attraction * np.exp(-beta * rij)
        return np.array([cutoff[i, j] @ energy / 2])


class PolyphaseRadarProblem(_FixedProblem):
    """F7. Minimize peak autocorrelation of a 20-phase spread-spectrum radar code."""

    name = "Polyphase radar code"
    differentiable = False
    _limits = ((0, 2 * np.pi),) * 20

    def get_objs(self, x):
        prefix = np.r_[0, np.cumsum(x)]
        lag = np.arange(1, 2 * len(x) + 1)[:, None]
        end = np.arange(1, len(x) + 1)
        start = abs(lag - end)
        active = 2 * end > lag
        phases = prefix[end] - prefix[np.where(active, start, 0)]
        correlations = (np.cos(phases) * active).sum(axis=1)
        correlations[1::2] += 0.5
        return np.array([correlations.max()])


class TransmissionExpansionProblem(_FixedProblem):
    """F8. Select seven new circuits in the Garver six-bus transmission network."""

    name = "Transmission network expansion"
    differentiable = False
    _limits = ((0, 15),) * 7
    _inequalities = 14 + 15
    # From bus, to bus, reactance, capacity, construction cost.
    _lines = np.array([
        [1, 2, 0.4, 1, 40], [1, 3, 0.38, 1, 38], [1, 4, 0.6, 0.8, 60], [1, 5, 0.2, 1, 20], [1, 6, 0.68, 0.7, 68],
        [2, 3, 0.2, 1, 20], [2, 4, 0.4, 1, 40], [2, 5, 0.31, 1, 31], [6, 2, 0.3, 1, 30], [3, 4, 0.69, 0.82, 59],
        [3, 5, 0.2, 1, 20], [6, 3, 0.48, 1, 48], [4, 5, 0.63, 0.75, 63], [4, 6, 0.30, 1, 30], [5, 6, 0.61, 0.78, 61],
    ])
    _existing = (1, 3, 4, 6, 7, 11, 9)
    _injections = np.array([-0.3, -2.4, 1.25, -1.6, -2.4, 5.45])

    def amend_position(self, x, lb=None, ub=None):
        return np.maximum(1, np.ceil(x))

    def get_objs(self, x):
        return np.array([30 + self._lines[x.astype(int) - 1, 4].sum()])

    def get_ineq_cons(self, x):
        selected = x.astype(int) - 1
        lines = self._lines[np.r_[np.array(self._existing) - 1, selected]]
        start, end = lines[:, :2].astype(int).T - 1
        # The first bus is the voltage angle reference.
        basis = np.eye(6)[:, 1:]
        incidence = basis[start] - basis[end]
        flow_matrix = incidence / lines[:, 2, None]
        angles = np.linalg.solve(incidence.T @ flow_matrix, self._injections[1:])
        overload = abs(flow_matrix @ angles) - lines[:, 3]
        return np.r_[overload, np.bincount(selected, minlength=15) - 3]


class TransmissionPricingProblem(_FixedProblem):
    """F9. Minimize tariff errors for six generators and 21 loads on IEEE 30 buses.

    The 126 variables give transfers in per unit on a 100 MW base, with one
    consecutive block of 21 load shares per generator. Fixed bilateral trades
    are already included in the bounds, flows and energy balances.
    """

    name = "Electricity transmission pricing"
    _equalities = 27
    _generator_tariffs = np.array([32.7290, 32.1122, 30.3532, 33.6474, 64.1156, 66.8729])
    _load_tariffs = np.array([7.5449, 10.7964, 10.9944, 11.0402, 11.7990, 15.3803, 42.6800, 41.4551, 73.1939, 57.0430, 45.5920,
                              43.6553, 61.8002, 59.6409, 57.0279, 51.0749, 67.1070, 60.6623, 198.6744, 178.9956, 199.9483])

    def __init__(self, f_penalty=None):
        supply, demand = _table("pricing_buses").T / 100
        generators = np.flatnonzero(supply)
        loads = np.flatnonzero(demand)
        trades = np.zeros((6, 21))
        trades[0, 3:6] = [5, 10, 5]
        trades[1, 2] = 5
        trades[2:4, 20] = 2.5
        trades[3, 15] = 15
        trades[4, 11] = trades[5, 7] = 2.5
        trades /= 100
        self._supply = supply[generators] - trades.sum(axis=1)
        self._demand = demand[loads] - trades.sum(axis=0)
        maximum = np.minimum(supply[generators, None], demand[loads]) - trades
        self._limits = np.column_stack((np.zeros(maximum.size), maximum.ravel()))
        super().__init__(f_penalty)

        # Bus 1 fixes the reference angle. The reduced DC system gives all
        # branch responses to unit bus injections in one linear solve.
        start, end, reactance = _table("pricing_lines").T
        basis = np.eye(len(supply))[:, 1:]
        incidence = basis[start.astype(int) - 1] - basis[end.astype(int) - 1]
        flow = incidence / reactance[:, None]
        response = flow @ np.linalg.solve(incidence.T @ flow, basis.T)
        factors = response[:, generators, None] - response[:, None, loads]
        self._usage = abs(factors.reshape(len(start), -1))
        # A transfer entirely on one side of a radial branch has zero
        # sensitivity there, up to round-off in the reduced system.
        self._usage[self._usage < 1e-13] = 0
        self._committed = self._usage @ trades.ravel()
        self._fixed_cost = 100 * reactance / reactance.sum()

    def tariffs(self, x):
        """Return generator and load rates after allocating line costs by absolute usage."""
        x = np.asarray(x, dtype=float)
        line_flows = self._usage @ abs(x) + self._committed
        # Unused lines allocate no cost to the candidate transfers.
        rates = np.divide(self._fixed_cost, line_flows, out=np.zeros_like(line_flows), where=line_flows > 0)
        cost = (x * (rates @ self._usage)).reshape(6, 21)
        return cost.sum(axis=1) / self._supply, cost.sum(axis=0) / self._demand

    def get_objs(self, x):
        generators, loads = self.tariffs(x)
        error = np.r_[generators - self._generator_tariffs, loads - self._load_tariffs]
        return np.array([error @ error])

    def get_eq_cons(self, x):
        transfers = x.reshape(6, 21)
        return np.r_[transfers.sum(axis=1) - self._supply, transfers.sum(axis=0) - self._demand]


class CircularAntennaProblem(_FixedProblem):
    """F10. Six amplitude and six phase settings for a twelve-element circular array."""

    name = "Circular antenna array"
    differentiable = False
    _limits = ((0.2, 1),) * 6 + ((-180, 180),) * 6

    @staticmethod
    def gain(x, angles):
        """Evaluate the array factor magnitude at a vector of azimuths in radians."""
        positions = np.arange(6) * np.pi / 6
        offset = 6 * (np.cos(np.asarray(angles)[:, None] - positions) - np.cos(np.pi - positions))
        # Opposite elements have conjugate phase, so the imaginary part cancels.
        return 2 * abs(np.cos(offset + np.deg2rad(x[6:])) @ x[:6])

    def get_objs(self, x):
        # The 300-point grid includes the same direction at both endpoints.
        degrees = np.linspace(0, 360, 300)[:-1]
        pattern = self.gain(x, np.deg2rad(degrees))
        peak = np.argmax(pattern)
        left, right = np.roll(pattern, 1), np.roll(pattern, -1)
        maxima = pattern[(pattern >= left) & (pattern > right)]
        if len(maxima) < 2:
            return np.array([np.inf])
        side = 20 * np.log10(np.partition(maxima, -2)[-2] / pattern[peak])
        minima = degrees[(pattern <= left) & (pattern < right)] - degrees[peak]
        width = min((minima % 360).min(), 180) + min((-minima % 360).min(), 180)
        mismatch = abs(degrees[peak] - 180)
        nulls = self.gain(x, [50, 120]).sum() / pattern[peak]
        return np.array([side + max(width - 80, 0) + nulls + (mismatch if mismatch >= 5 else 0)])
