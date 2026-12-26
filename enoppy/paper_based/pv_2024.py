"""Photovoltaic parameter estimation on measured current-voltage curves.

The default objective follows Abdel-Basset et al. (2024), Table 2 and
equation 9, https://doi.org/10.1016/j.eswa.2024.124777. The guide gives
the conventions, measurement sources and related studies.
"""

from abc import abstractmethod

import numpy as np

from enoppy.engineer import Engineer
from enoppy.paper_based._pv_data import MEASUREMENTS


class _DiodeProblem(Engineer):
    """Fit one or more diodes using per-cell resistances and ideality factors."""

    convex = False

    @property
    @abstractmethod
    def n_diodes(self):
        """Number of parallel diode terms."""

    def __init__(self, f_penalty=None, *, device="RTC", metric="current"):
        super().__init__()
        if device not in MEASUREMENTS:
            raise ValueError(f"Unknown device {device!r}. Choose from {tuple(MEASUREMENTS)}.")
        if metric not in ("current", "residual"):
            raise ValueError("metric must be 'current' or 'residual'.")
        self.device = device
        self.metric = metric
        self.n_cells, self.temperature, isc, volts, amps = MEASUREMENTS[device]
        self.voltage = np.array(volts, dtype=float)
        self.current = np.array(amps, dtype=float)
        self._thermal_voltage = 1.3806503e-23 * (self.temperature + 273.15) / 1.60217646e-19
        count = self.n_diodes
        self._bounds = ([(0.9 * isc, 1.1 * isc)] + [(1e-9, 1e-5)] * count
                        + [(0, 0.5), (0, 500)] + [(1, 2), (1.2, 2), (1.4, 2)][:count])
        self._n_dims = len(self._bounds)
        self.paras = {"device": device, "metric": metric}
        self.check_penalty_func(f_penalty)

    def _parameters(self, x):
        count = self.n_diodes
        saturation = np.asarray(x[1:count + 1])
        series, shunt = x[count + 1:count + 3]
        scales = self._thermal_voltage * np.asarray(x[-count:])
        return x[0], saturation, series, shunt, scales

    def predict_current(self, x):
        """Solve the implicit I-V equation at all measured voltages, in amperes.

        Return positive infinity for a singular shunt or an unconverged fit.
        This calculation does not use measured currents as predictors.
        """
        photo, saturation, series, shunt, scales = self._parameters(x)
        v = self.voltage / self.n_cells
        if shunt <= 0:
            return np.full_like(v, np.inf)
        if series == 0:
            return photo - v / shunt - np.expm1(v[:, None] / scales) @ saturation

        # Scale the residual so the linear current term has unit slope.
        # The resulting function is strictly increasing and convex. Newton
        # steps from an upper bound approach the unique root from above.
        factor = shunt / (series + shunt)
        linear = (shunt * photo - v) / (series + shunt)
        amps = linear + factor * saturation.sum()
        # Each diode alone bounds the positive junction voltage. This avoids
        # starting hundreds of thermal voltages above the root at high Rs.
        if series > 1e-6:
            available = np.maximum(0, photo + v / series)
            limit = np.min(scales * np.log1p(available[:, None] / saturation), axis=1)
            amps = np.minimum(amps, (limit - v) / series)

        for _ in range(32):
            junction = v + series * amps
            terms = np.expm1(junction[:, None] / scales)
            error = amps - linear + factor * (terms @ saturation)
            slope = 1 + factor * series * ((terms + 1) @ (saturation / scales))
            step = error / slope
            amps -= step
            if np.all(np.abs(step) <= 1e-12 * (1 + np.abs(amps))):
                return amps
        return np.full_like(v, np.inf)

    def get_objs(self, x):
        """Return the RMS current error or the RMS equation residual, in amperes."""
        if self.metric == "current":
            errors = self.predict_current(x) - self.current
        else:
            photo, saturation, series, shunt, scales = self._parameters(x)
            if shunt <= 0:
                return np.array([np.inf])
            junction = self.voltage / self.n_cells + series * self.current
            diodes = np.expm1(junction[:, None] / scales) @ saturation
            errors = photo - diodes - junction / shunt - self.current
        return np.array([np.sqrt(np.mean(errors**2))])


class SingleDiodeProblem(_DiodeProblem):
    """Fit the single-diode vector [Iph, Is1, Rs, Rsh, n1]."""

    name = "Photovoltaic single-diode model"
    n_diodes = 1


class DoubleDiodeProblem(_DiodeProblem):
    """Fit the double-diode vector [Iph, Is1, Is2, Rs, Rsh, n1, n2]."""

    name = "Photovoltaic double-diode model"
    n_diodes = 2


class TripleDiodeProblem(_DiodeProblem):
    """Fit the triple-diode vector [Iph, Is1, Is2, Is3, Rs, Rsh, n1, n2, n3]."""

    name = "Photovoltaic triple-diode model"
    n_diodes = 3


SDM = SingleDiodeProblem
DDM = DoubleDiodeProblem
TDM = TripleDiodeProblem
