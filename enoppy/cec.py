"""Look up engineering benchmarks by CEC year and case identifier."""

from functools import partial

from enoppy.paper_based import design_2020, dispatch_2011, real_world_2011, rwcmop_2021, trajectory_2011


def _numbered(module, prefix, count):
    codes = (f"{prefix}{n:02d}" for n in range(1, count + 1))
    return {code: getattr(module, code) for code in codes}


_SUITES = {
    2011: {
        "F1": real_world_2011.FMSoundProblem,
        "F2": real_world_2011.LennardJonesProblem,
        "F3": real_world_2011.CatalystBlendProblem,
        "F4": real_world_2011.StirredTankProblem,
        "F5": partial(real_world_2011.SiliconClusterProblem, model="B"),
        "F6": partial(real_world_2011.SiliconClusterProblem, model="C"),
        "F7": real_world_2011.PolyphaseRadarProblem,
        "F8": real_world_2011.TransmissionExpansionProblem,
        "F9": real_world_2011.TransmissionPricingProblem,
        "F10": real_world_2011.CircularAntennaProblem,
        "F11.1": partial(dispatch_2011.DynamicDispatchProblem, units=5),
        "F11.2": partial(dispatch_2011.DynamicDispatchProblem, units=10),
        "F11.3": partial(dispatch_2011.EconomicDispatchProblem, units=6),
        "F11.4": partial(dispatch_2011.EconomicDispatchProblem, units=13),
        "F11.5": partial(dispatch_2011.EconomicDispatchProblem, units=15),
        "F11.6": partial(dispatch_2011.EconomicDispatchProblem, units=40),
        "F11.7": partial(dispatch_2011.EconomicDispatchProblem, units=140),
        "F11.8": dispatch_2011.HydrothermalProblem,
        "F11.9": partial(dispatch_2011.HydrothermalProblem, prohibited_zones=True),
        "F11.10": partial(dispatch_2011.HydrothermalProblem, valve_points=True),
        "F12": trajectory_2011.MessengerFullProblem,
        "F13": trajectory_2011.Cassini2Problem,
    },
    2020: _numbered(design_2020, "RC", 57),
    2021: _numbered(rwcmop_2021, "RCM", 50),
}


def _suite(year):
    if year not in _SUITES:
        raise ValueError(f"Unknown CEC year {year!r}. Choose from {tuple(_SUITES)}.")
    return _SUITES[year]


def problem_ids(year):
    """List the case codes for 2011, 2020 or 2021 in competition order."""
    return tuple(_suite(year))


def get_problem(year, code, f_penalty=None):
    """Create a fresh problem by year and string code, e.g. (2011, 'F11.10').

    Use :func:`problem_ids` to enumerate valid codes. The optional penalty
    callback receives the objective vector and the combined residuals.
    """
    suite = _suite(year)
    if code not in suite:
        raise ValueError(f"Unknown CEC {year} case {code!r}. See problem_ids({year}).")
    return suite[code](f_penalty=f_penalty)
