"""Cross-check the vectorized fit against separate scalar circuit solves.

Data https://doi.org/10.3389/fenrg.2022.1028816.s001
Model https://doi.org/10.1016/j.eswa.2024.124777
"""

from math import expm1

import numpy as np
import pytest
from scipy.optimize import brentq

from enoppy.paper_based import pv_2024 as pv


DEVICES = [
    ("RTC", 26, 1, 33, 0.7605, -0.2057, -0.21),
    ("PWP", 25, 36, 45, 1.0317, 0.1248, -0.303),
    ("STM", 20, 36, 51, 1.663, 0, 0),
    ("STP", 24, 36, 55, 7.48, 0, 0),
    ("KC200GT", 15, 54, 25, 8.21, 0, 0),
]


@pytest.mark.parametrize("model,count", [(pv.SDM, 1), (pv.DDM, 2), (pv.TDM, 3)])
@pytest.mark.parametrize("device,size,cells,temp,isc,start,end", DEVICES)
def test_models_and_measurements(model, count, device, size, cells, temp, isc, start, end):
    p = model(device=device)
    residual = model(device=device, metric="residual")
    assert p.n_dims == 3 + 2 * count
    assert (p.n_cons, p.n_objs) == (0, 1)
    assert p.current.shape == p.voltage.shape == (size,)
    assert p.voltage[0] == start and p.current[-1] == end
    assert np.all(np.diff(p.voltage) > 0)
    np.testing.assert_allclose(p.lb, [0.9 * isc] + [1e-9] * count + [0, 0] + [1, 1.2, 1.4][:count])
    np.testing.assert_allclose(p.ub, [1.1 * isc] + [1e-5] * count + [0.5, 500] + [2] * count)

    thermal = 1.3806503e-23 * (273.15 + temp) / 1.60217646e-19
    saturation = [2.4e-7, 8e-7, 1e-8][:count]
    factors = [1.35, 1.8, 1.65][:count]
    x = [isc] + saturation + [0.03, 80] + factors

    def balance(i, voltage):
        junction = voltage / cells + 0.03 * i
        loss = sum(s * expm1(junction / (n * thermal)) for s, n in zip(saturation, factors))
        return isc - loss - junction / 80 - i

    predicted = [brentq(balance, -30, 12, args=(v,)) for v in p.voltage]
    equation_errors = [balance(i, v) for i, v in zip(p.current, p.voltage)]
    np.testing.assert_allclose(p.predict_current(x), predicted, atol=1e-11)
    np.testing.assert_allclose(p.evaluate(x), [np.linalg.norm(predicted - p.current) / np.sqrt(size)], rtol=1e-10)
    np.testing.assert_allclose(residual.evaluate(x), [np.linalg.norm(equation_errors) / np.sqrt(size)], rtol=1e-10)
    assert p.n_fe == 1


def test_rtc_sdm_fitted_error_matches_eswa_table_4():
    # Independently fitted parameters, given to higher precision than the paper.
    x = [0.760787966, 3.10684373e-7, 0.036546949, 52.8897872, 1.477267714]
    np.testing.assert_allclose(pv.SingleDiodeProblem().evaluate(x), [7.730063e-4], rtol=1e-7)


@pytest.mark.parametrize("model", [pv.SDM, pv.DDM, pv.TDM])
def test_series_and_shunt_limits(model):
    p = model(device="KC200GT")
    residual = model(device="KC200GT", metric="residual")
    assert np.isposinf(p.evaluate(p.lb)).all()
    assert np.isposinf(residual.evaluate(p.lb)).all()
    x = p.ub
    x[1 + p.n_diodes] = 0
    np.testing.assert_allclose(p.evaluate(x), residual.evaluate(x))
    x[1 + p.n_diodes] = 1e-10
    assert np.isfinite(p.evaluate(x)).all()
    assert np.isfinite(p.evaluate(p.ub)).all()


def test_failed_current_fit_rejects_the_whole_curve():
    # If even one voltage has no solution, do not report the last Newton
    # iterate as a fit or silently exclude the point from the RMS error.
    p = pv.SDM()
    p.voltage[0] = np.nan
    x = (p.lb + p.ub) / 2
    assert np.isposinf(p.evaluate(x)[0])
    assert np.isfinite(pv.SDM().evaluate(x)[0])


def test_unknown_device_or_metric():
    with pytest.raises(ValueError, match="device"):
        pv.SDM(device="other")
    with pytest.raises(ValueError, match="metric"):
        pv.TDM(metric="unknown")
