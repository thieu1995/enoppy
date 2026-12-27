"""Run with python -m examples.example_photovoltaic from the repository root.

Model https://doi.org/10.1016/j.eswa.2024.124777
Measurements https://doi.org/10.3389/fenrg.2022.1028816.s001
"""

import numpy as np
from scipy.optimize import least_squares

from enoppy.paper_based import pv_2024 as pv


def fit_single_diode(device="RTC"):
    """Fit five parameters. Work in microamperes for the small saturation current."""
    problem = pv.SingleDiodeProblem(device=device)
    scale = np.array([1, 1e-6, 1, 1, 1])
    start = np.array([problem.lb[0] / 0.9, 0.3, 0.03, 50, 1.5])

    def residuals(parameters):
        return problem.predict_current(parameters * scale) - problem.current

    result = least_squares(residuals, start, bounds=(problem.lb / scale, problem.ub / scale),
                           x_scale="jac", max_nfev=2000, ftol=1e-12, gtol=1e-12, xtol=1e-12)
    if not result.success:
        raise RuntimeError(result.message)
    return problem, result.x * scale


if __name__ == "__main__":
    for device in ("RTC", "PWP", "STM", "KC200GT", "STP"):
        problem, fitted = fit_single_diode(device)
        print(device, "fitted SDM", fitted, "current RMSE (A)", problem.evaluate(fitted)[0])
        predicted = problem.predict_current(fitted)
        print("First sample (V, measured A, predicted A)", problem.voltage[0], problem.current[0], predicted[0])
        assert np.all(np.isfinite(predicted))
        if device == "RTC":
            np.testing.assert_allclose(problem.evaluate(fitted), [7.730063e-4], rtol=1e-5)

        # Split the fitted saturation current across diodes for trial candidates.
        # These are starting points, not re-optimized DDM or TDM parameters.
        photo, saturation, series, shunt, n1 = fitted
        for model in (pv.DDM, pv.TDM):
            count = model.n_diodes
            currents = [max(1e-9, saturation / count)] * count
            factors = [n1, max(n1, 1.2), max(n1, 1.4)][:count]
            candidate = [photo, *currents, series, shunt, *factors]
            for metric in ("current", "residual"):
                trial = model(device=device, metric=metric)
                score = trial.evaluate(candidate)[0]
                print("  ", trial.name, metric, "RMSE (A)", score)
                assert np.isfinite(score)
