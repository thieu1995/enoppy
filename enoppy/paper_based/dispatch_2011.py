"""Economic load dispatch and hydrothermal scheduling from CEC 2011, problem 11.

Power is measured in MW. The classes expose costs and residuals separately
so solvers can use their own constraint handling. See the dispatch guide for
the ramp ordering, loss precision and differences from the reference scores.

Generator and reservoir data https://github.com/P-N-Suganthan/CEC-2011--Real_World_Problems
"""

import numpy as np

from enoppy.paper_based import _dispatch_data as data
from enoppy.paper_based._base import _FixedProblem


def _cost(power, generators):
    minimum, _, quadratic, linear, fixed, amplitude, frequency = generators.T
    fuel = (quadratic * power + linear) * power + fixed
    valve = abs(amplitude * np.sin(frequency * (minimum - power)))
    return np.array([np.sum(fuel + valve)])


def _round_losses(loss):
    # MATLAB rounds half away from zero.
    return np.copysign(np.floor(abs(loss) * 1e4 + 0.5) / 1e4, loss)


class EconomicDispatchProblem(_FixedProblem):
    """F11.3–7. Static dispatch with 6, 13, 15, 40 or 140 thermal generators."""

    name = "Economic load dispatch"
    differentiable = False
    _equalities = 1
    _systems = {
        6: (1263, data.UNITS_6, data.RAMPS_6, data.ZONES_6),
        13: (1800, data.UNITS_13, (), ()),
        15: (2630, data.UNITS_15, data.RAMPS_15, data.ZONES_15),
        40: (10500, data.UNITS_40, (), ()),
        140: (49342, data.UNITS_140, data.RAMPS_140, data.ZONES_140),
    }

    def __init__(self, units=6, f_penalty=None):
        if units not in self._systems:
            raise ValueError(f"units must be one of {tuple(self._systems)}")
        self.demand, generators, ramps, self._zones = self._systems[units]
        self._generators = np.array(generators)
        self._limits = self._generators[:, :2].copy()
        self._ramps = np.array(ramps)
        self._inequalities = 2 * len(ramps) + len(self._zones)
        super().__init__(f_penalty)
        self.paras["units"] = units

    def transmission_loss(self, x):
        """Return the rounded network loss in MW for the current system."""
        if self.n_dims == 6:
            quadratic, linear, constant = data.LOSS_6, data.LINEAR_6, 0.0056
        elif self.n_dims == 15:
            quadratic, linear, constant = data.LOSS_15, data.LINEAR_15, 0.0055
        else:
            return 0.0
        return _round_losses(1e-5 * (x @ quadratic @ x + x @ linear) + constant * 1e-2)

    def get_objs(self, x):
        return _cost(x, self._generators)

    def get_eq_cons(self, x):
        return np.array([self.demand + self.transmission_loss(x) - x.sum()])

    def get_ineq_cons(self, x):
        if not self._ramps.size:
            return np.empty(0)
        initial, up, down = self._ramps.T
        change = x - initial
        zones = [min(x[i] - lower, upper - x[i]) for i, lower, upper in self._zones]
        return np.concatenate([change - up, -change - down, zones])


class DynamicDispatchProblem(_FixedProblem):
    """F11.1–2. Hourly dispatch over one day for five or ten thermal generators."""

    name = "Dynamic economic dispatch"
    differentiable = False
    _equalities = 24
    _systems = {
        5: (data.UNITS_5, data.RAMPS_5, data.DEMAND_5),
        10: (data.UNITS_10, data.RAMPS_10, data.DEMAND_10),
    }

    def __init__(self, units=5, f_penalty=None):
        if units not in self._systems:
            raise ValueError(f"units must be one of {tuple(self._systems)}")
        generators, ramps, demand = self._systems[units]
        self.demand = np.array(demand)
        self._generators = np.array(generators)
        self._variable = self._generators[:, 0] != self._generators[:, 1]
        self._limits = np.tile(self._generators[self._variable, :2], (24, 1))
        self._up, self._down = np.array(ramps)[self._variable].T
        self._inequalities = 2 * 23 * len(self._up)
        super().__init__(f_penalty)
        self.paras["units"] = units

    def schedule(self, x):
        """Expand hourly blocks into a 24 by units array, restoring any fixed unit."""
        power = np.tile(self._generators[:, 0], (24, 1))
        power[:, self._variable] = np.reshape(x, (24, -1))
        return power

    def get_objs(self, x):
        return _cost(self.schedule(x), self._generators)

    def get_eq_cons(self, x):
        power = self.schedule(x)
        balance = self.demand - power.sum(axis=1)
        if power.shape[1] == 5:
            balance += _round_losses(np.sum((power @ data.LOSS_5) * power, axis=1))
        return balance

    def get_ineq_cons(self, x):
        change = np.diff(x.reshape(24, -1), axis=0)
        return np.concatenate([(change - self._up).ravel(), (-change - self._down).ravel()])


class HydrothermalProblem(_FixedProblem):
    """F11.8–10. Daily scheduling of four reservoirs and a balancing thermal plant.

    Set prohibited_zones for case 2. Setting valve_points enables both
    prohibited discharges and the thermal valve ripple for case 3.
    """

    name = "Hydrothermal scheduling"
    differentiable = False
    _equalities = 4
    _limits = ((5, 15), (6, 15), (10, 30), (13, 25)) * 24
    _demand = np.array([1370, 1390, 1360, 1290, 1290, 1410, 1650, 2000, 2240, 2320, 2230, 2310,
                        2230, 2200, 2130, 2070, 2130, 2140, 2240, 2280, 2240, 2120, 1850, 1590])
    _inflows = np.array([
        [10, 9, 8, 7, 6, 7, 8, 9, 10, 11, 12, 10, 11, 12, 11, 10, 9, 8, 7, 6, 7, 8, 9, 10],
        [8, 8, 9, 9, 8, 7, 6, 7, 8, 9, 9, 8, 8, 9, 9, 8, 7, 6, 7, 8, 9, 9, 8, 8],
        [8.1, 8.2, 4, 2, 3, 4, 3, 2, 1, 1, 1, 2, 4, 3, 3, 2, 2, 2, 1, 1, 2, 2, 1, 0],
        [2.8, 2.4, 1.6] + [0] * 21,
    ]).T
    _production = np.array([[-0.0042, -0.42, 0.030, 0.90, 10, -50], [-0.0040, -0.30, 0.015, 1.14, 9.5, -70],
                            [-0.0016, -0.30, 0.014, 0.55, 5.5, -40], [-0.0030, -0.31, 0.027, 1.44, 14, -90]])

    def __init__(self, prohibited_zones=False, f_penalty=None, *, valve_points=False):
        self.valve_points = valve_points
        self.prohibited_zones = prohibited_zones or valve_points
        self._inequalities = 24 * (18 if self.prohibited_zones else 14)
        super().__init__(f_penalty)
        self.paras.update(prohibited_zones=self.prohibited_zones, valve_points=valve_points)

    def storage(self, x):
        """Return end-of-hour volumes after delayed upstream releases, with zero spillage."""
        discharge = np.reshape(x, (24, 4))
        net = self._inflows - discharge
        net[2:, 2] += discharge[:-2, 0]
        net[3:, 2] += discharge[:-3, 1]
        net[4:, 3] += discharge[:-4, 2]
        return np.cumsum(net, axis=0) + [100, 80, 170, 120]

    def _generation(self, volume, discharge):
        a, b, c, d, e, f = self._production.T
        hydro = (a * volume + d) * volume + (b * discharge + e + c * volume) * discharge + f
        hydro = np.maximum(0, hydro)
        return hydro, self._demand - hydro.sum(axis=1)

    def get_objs(self, x):
        _, thermal = self._generation(self.storage(x), x.reshape(24, 4))
        cost = 5000 + 19.2 * thermal + 0.002 * thermal**2
        if self.valve_points:
            cost += abs(700 * np.sin(0.085 * (500 - thermal)))
        return np.array([cost.sum()])

    def get_eq_cons(self, x):
        return self.storage(x)[-1] - [120, 70, 170, 140]

    def get_ineq_cons(self, x):
        discharge = x.reshape(24, 4)
        storage = self.storage(x)
        hydro, thermal = self._generation(storage, discharge)
        limits = [[80, 60, 100, 70] - storage, storage - [150, 120, 240, 160],
                  hydro - 500, 500 - thermal, thermal - 2500]
        if self.prohibited_zones:
            limits.append(np.minimum(discharge - [8, 7, 22, 16], [9, 8, 27, 18] - discharge))
        return np.concatenate([item.ravel() for item in limits])
