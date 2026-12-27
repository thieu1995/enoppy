"""AC power systems and dispatch in CEC 2020 RC34–43 and CEC 2021 RCM36–50.

Tables are packaged in enoppy.paper_based.data. The two suites use different
networks and different residuals. Currents and complex powers are in per unit.
See the CEC guide for the ordering of each design and objective vector.

CEC 2020 network tables https://github.com/P-N-Suganthan/2020-RW-Constrained-Optimisation
CEC 2021 embedded networks https://github.com/P-N-Suganthan/2021-RW-MOP
"""

from abc import abstractmethod
from functools import lru_cache

import numpy as np

from enoppy.paper_based._base import _FixedProblem
from enoppy.paper_based.data import _table


_PHASES = np.exp(2j * np.pi * np.array([0, 2, 1]) / 3)
_SIGNED = ((-1, 1),)
_POSITIVE = ((0, 1),)


@lru_cache(maxsize=None)
def _admittance(name):
    """Expand a fixed sparse bus admittance table once per network."""
    start, end, conductance, susceptance = _table(name + "_y").T
    size = int(start.max())
    matrix = np.zeros((size, size), dtype=complex)
    matrix[start.astype(int) - 1, end.astype(int) - 1] = conductance + 1j * susceptance
    matrix.setflags(write=False)
    return matrix


def _complex_pair(values):
    real, imag = np.split(values, 2)
    return real + 1j * imag


def _components(values):
    return np.concatenate((values.real, values.imag))


def _demand(name, voltage):
    data = _table(name + "_loads")
    if data.shape[1] == 2:
        return data[:, 0] + 1j * data[:, 1]
    active, reactive, p_exp, q_exp = data.T
    magnitude = abs(voltage)
    return active * magnitude**p_exp + 1j * reactive * magnitude**q_exp


def _current_errors(voltage, current, power):
    # A zero voltage makes the specified current undefined. Mark only the
    # affected buses infeasible and keep the raw power objectives available.
    valid = voltage != 0
    errors = np.full(len(voltage), complex(np.inf, np.inf))
    errors[valid] = current[valid] - np.conj(power[valid] / voltage[valid])
    return _components(errors)


def _imbalance(current):
    return abs(current[:3].sum()) + abs(_PHASES @ current[:3])


def _fuel(output):
    linear = np.array([2, 1.75, 1, 3.25, 3, 3])[:len(output)]
    quadratic = np.array([0.02, 0.0175, 0.0625, 0.00834, 0.025, 0.0025])[:len(output)]
    return (linear + quadratic * output) @ output


def _island(x, buses, generators, fixed=False):
    """Islanded current and droop-controlled injections, with frequency-dependent lines."""
    index = 2 * (buses - 1)
    frequency, reference = x[index:index + 2]
    voltage = np.r_[reference + 1e-5, _complex_pair(x[:index])]
    start, end, resistance, reactance = _table(f"island{buses}_lines").T
    start, end = start.astype(int) - 1, end.astype(int) - 1
    # The supplied networks have unit tap ratios and no shunts. Sum branch
    # currents at both endpoints instead of forming a new matrix every call.
    branch = (voltage[start] - voltage[end]) / (resistance + 1j * frequency * reactance)
    current = np.zeros(buses, dtype=complex)
    np.add.at(current, start, branch)
    np.add.at(current, end, -branch)

    if fixed:
        active = 1 / np.array([5.102e-3, 1.502e-3, 4.506e-3, 2.253e-3, 2.253e-3])
        reactive = 1 / np.array([0.05, 0.03, 0.05, 0.01, 0.1])
    else:
        active, reactive = np.split(x[index + 2:], 2)
    power = -_demand("feeder38" if buses == 38 else "island6", voltage)
    power[-generators:] += active * (1 - frequency) + 1j * reactive * (1 - abs(voltage[-generators:]))
    return voltage, current, power


class _NetworkProblem(_FixedProblem):
    """Expose the objective vector and signed balance equations for one network."""

    def _select(self, case, choices):
        if case not in choices:
            raise ValueError(f"case must be one of {tuple(choices)}")
        self.case = case

    def __init__(self, f_penalty=None):
        super().__init__(f_penalty)
        self.paras["case"] = self.case

    @abstractmethod
    def _balances(self, x):
        """Return objectives and equalities."""

    def get_objs(self, x):
        return np.asarray(self._balances(x)[0], dtype=float)

    def get_eq_cons(self, x):
        return self._balances(x)[1]


class PhaseBalancingProblem(_NetworkProblem):
    """RC34. Balance the transformer currents of a 30-phase distribution network."""

    name = "Single-phase distributed generation"
    case = 34
    _limits = _SIGNED * 118
    _equalities = 108

    def _balances(self, x):
        voltage = np.r_[_PHASES, _complex_pair(x[:54])]
        current = _admittance("phase30") @ voltage
        power = _complex_pair(x[54:108])
        # These loads are tabulated as signed injections.
        target = _demand("phase30", voltage)
        target[[8, 15, 20, 23, 29]] += _complex_pair(x[108:])
        error = _current_errors(voltage[3:], current[3:], power)
        return [_imbalance(current)], np.r_[error, _components(power - target[3:])]


class DistributionSizingProblem(_NetworkProblem):
    """RC35–36. Size five generators on a 38-bus feeder, optionally with capacitors."""

    name = "Distributed generator and capacitor sizing"
    _equalities = 148

    def __init__(self, case=35, f_penalty=None):
        self._select(case, (35, 36))
        self._limits = _SIGNED * (153 if case == 35 else 158)
        super().__init__(f_penalty)

    def _balances(self, x):
        voltage = np.r_[1, _complex_pair(x[:74])]
        current = _admittance("feeder38") @ voltage
        power = _complex_pair(x[74:148])
        target = -_demand("feeder38", voltage)
        target[-5:] += x[148:] if self.case == 35 else _complex_pair(x[148:])
        loss = np.conj(current[0]) + power.sum()
        objective = loss.real if self.case == 35 else (loss.real + loss.imag) / 2
        error = _current_errors(voltage[1:], current[1:], power)
        return [objective], np.r_[error, _components(power - target[1:])]


class OptimalPowerFlowProblem(_NetworkProblem):
    """RC37–39. Active losses, fuel cost or their combination on a 30-bus system."""

    name = "Optimal power flow on 30 buses"
    _limits = _SIGNED * 116 + _POSITIVE * 10
    _equalities = 116

    def __init__(self, case=37, f_penalty=None):
        self._select(case, (37, 38, 39))
        super().__init__(f_penalty)

    def _balances(self, x):
        voltage = np.r_[1, _complex_pair(x[:58])]
        current = _admittance("opf30") @ voltage
        power = _complex_pair(x[58:116])
        demand = _demand("opf30", voltage)
        target = -demand
        target[[1, 12, 21, 22, 26]] += _complex_pair(x[116:])
        output = np.r_[current[0].real, x[116:121]]
        if self.case == 37:
            objective = output[0] + power.real.sum()
        elif self.case == 38:
            objective = _fuel(output)
        else:
            objective = _fuel(output) + 0.75 * (output.sum() - demand.real.sum())
        error = _current_errors(voltage[1:], current[1:], power)
        return [objective], np.r_[error, _components(power - target[1:])]


class MicrogridProblem(_NetworkProblem):
    """RC40–43. Fixed or adjustable droop control and grid-connected operation."""

    name = "Microgrid power flow on 38 buses"

    def __init__(self, case=40, f_penalty=None):
        self._select(case, (40, 41, 42, 43))
        self._limits = _SIGNED * 74
        self._equalities = 74 if case == 41 else 76
        if case != 41:
            self._limits += ((0, 2),) * 2
        if case in (42, 43):
            self._limits += ((0, 500),) * 10
        super().__init__(f_penalty)

    def _balances(self, x):
        if self.case == 41:
            voltage = np.r_[1, _complex_pair(x)]
            current = _admittance("feeder38") @ voltage
            power = -_demand("feeder38", voltage)
            power[-5:] += 0.2 + 0.18j
            voltage, current, power = voltage[1:], current[1:], power[1:]
        else:
            voltage, current, power = _island(x, 38, 5, fixed=self.case == 40)
        if self.case in (40, 41):
            mismatch = power - voltage * np.conj(current)
            objective = np.vdot(mismatch, mismatch).real
        elif self.case == 42:
            objective = power.real.sum()
        else:
            objective = (power.real.sum() + power.imag.sum()) / 2
        return [objective], _current_errors(voltage, current, power)


class PhasePlanningProblem(_NetworkProblem):
    """RCM36–39. Phase imbalance and active or reactive losses on 15 phases."""

    name = "Multi-objective phase balancing"
    _limits = _SIGNED * 24 + _POSITIVE * 4
    _equalities = 24
    _indices = {36: (0, 1), 37: (0, 2), 38: (2, 1), 39: (0, 1, 2)}

    def __init__(self, case=36, f_penalty=None):
        self._select(case, self._indices)
        self._objectives = len(self._indices[case])
        super().__init__(f_penalty)

    def _balances(self, x):
        voltage = np.r_[_PHASES, _complex_pair(x[:24])]
        current = _admittance("phase15") @ voltage
        power = voltage * np.conj(current)
        target = _demand("phase15", voltage)
        target[[6, 14]] += _complex_pair(x[24:])
        metrics = (_imbalance(current), power.real.sum(), power.imag.sum())
        return [metrics[i] for i in self._indices[self.case]], _components((power - target)[3:])


class MultiObjectivePowerFlowProblem(_NetworkProblem):
    """RCM40–46. IEEE 14-bus losses, voltage deviation and generator fuel cost."""

    name = "Multi-objective power flow on 14 buses"
    _limits = _SIGNED * 26 + _POSITIVE * 8
    _equalities = 26
    _indices = {40: (1, 2), 41: (1, 2, 3), 42: (1, 3), 43: (0, 1), 44: (0, 1, 2), 45: (0, 1, 3), 46: (0, 1, 2, 3)}

    def __init__(self, case=40, f_penalty=None):
        self._select(case, self._indices)
        self._objectives = len(self._indices[case])
        super().__init__(f_penalty)

    def _balances(self, x):
        voltage = np.r_[1, _complex_pair(x[:26])]
        current = _admittance("opf14") @ voltage
        power = voltage * np.conj(current)
        target = -_demand("opf14", voltage)
        target[[1, 2, 5, 7]] += _complex_pair(x[26:])
        # CEC uses bus 2 current in the reactive reference term of cases
        # 40 and 41 only. Its fuel calculation fixes the slack output at zero.
        reference = current[1] if self.case in (40, 41) else current[0]
        reactive = power[1:].imag.sum() - reference.imag
        voltage_error = np.sum((1 - abs(voltage[1:]))**2)
        metrics = (_fuel(np.r_[0, x[26:30]]), power.real.sum(), reactive, voltage_error)
        return [metrics[i] for i in self._indices[self.case]], _components((power - target)[1:])


class DroopPlanningProblem(_NetworkProblem):
    """RCM47–49. Three droop-controlled sources in a six-bus islanded microgrid."""

    name = "Multi-objective droop control"
    _limits = _SIGNED * 10 + ((0, 2),) * 2 + ((0, 500),) * 6
    _equalities = 12

    def __init__(self, case=47, f_penalty=None):
        self._select(case, (47, 48, 49))
        self._objectives = 3 if case == 49 else 2
        super().__init__(f_penalty)

    def _balances(self, x):
        voltage, current, power = _island(x, 6, 3)
        objectives = [power.real.sum()]
        if self.case != 48:
            objectives.append(power.imag.sum())
        if self.case != 47:
            objectives.append(np.sum((1 - abs(voltage))**2))
        return objectives, _current_errors(voltage, current, power)


class EnvironmentalDispatchProblem(_FixedProblem):
    """RCM50. Minimize six-unit fuel cost and emissions while supplying 1200 MW."""

    name = "Economic and environmental power distribution"
    _limits = ((10, 125), (10, 150), (35, 210), (35, 225), (125, 315), (130, 325))
    _objectives = 2
    _equalities = 1
    _loss = 1e-6 * np.array([[140, 17, 15, 19, 26, 22], [17, 60, 13, 16, 15, 20], [15, 13, 65, 17, 24, 19],
                            [19, 16, 17, 71, 30, 25], [26, 15, 24, 30, 69, 32], [22, 20, 19, 25, 32, 85]])
    _constant = np.array([[756.7988, 451.3251, 1243.5311, 1049.9977, 1356.6592, 1658.5696],
                          [13.8593, 13.8593, 40.2669, 40.2669, 42.8955, 42.8955]])
    _linear = np.array([[38.5390, 46.1591, 38.3055, 40.3965, 38.2704, 36.3278],
                        [0.32767, 0.32767, -0.54551, -0.54551, -0.51116, -0.51116]])
    _quadratic = np.array([[0.15247, 0.10587, 0.03546, 0.02803, 0.01799, 0.02111],
                           [0.00419, 0.00419, 0.00683, 0.00683, 0.00461, 0.00461]])

    def get_objs(self, x):
        return np.sum(self._constant + (self._linear + self._quadratic * x) * x, axis=1)

    def get_eq_cons(self, x):
        return np.array([x.sum() - 1200 - x @ self._loss @ x])
