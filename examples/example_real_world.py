"""Use CEC 2011 signal and process models and compare generation schedules.

CEC 2011 F1–F11 definitions and reference software https://github.com/P-N-Suganthan/CEC-2011--Real_World_Problems
"""

import numpy as np
from scipy.optimize import minimize_scalar

from enoppy.paper_based import dispatch_2011 as power
from enoppy.paper_based import real_world_2011 as rw


def optimize_catalyst():
    problem = rw.CatalystBlendProblem()
    # Scan first because the response has several local maxima.
    grid = np.linspace(problem.lb[0], problem.ub[0], 101)
    best = np.argmin([problem.evaluate([u])[0] for u in grid])
    interval = grid[max(0, best - 1)], grid[min(best + 1, len(grid) - 1)]
    result = minimize_scalar(lambda u: problem.evaluate([u])[0], bounds=interval, method="bounded")
    assert result.success
    fraction = min([grid[best], result.x], key=lambda u: problem.evaluate([u])[0])
    print("Catalyst fraction", fraction, "outlet benzene", problem.outlet([fraction])[-1])


def generation_plans():
    for units in (6, 13, 15, 40, 140):
        problem = power.EconomicDispatchProblem(units=units)
        # Distribute demand across the available capacity. Losses, zones and ramps
        # can make this initial plan infeasible even when total output equals demand.
        capacity = problem.ub - problem.lb
        x = problem.lb + capacity * (problem.demand - problem.lb.sum()) / capacity.sum()
        print(units, "units, fuel cost", problem.get_objs(x)[0], "balance in MW", problem.get_eq_cons(x)[0],
              "feasible", np.all(problem.get_cons(x) <= 0))

    for units in (5, 10):
        problem = power.DynamicDispatchProblem(units=units)
        x = (problem.lb + problem.ub) / 2
        daily = problem.schedule(x)
        assert daily.shape == (24, units)
        print("First hour MW", daily[0], "daily cost", problem.get_objs(x)[0], "maximum imbalance", abs(problem.get_eq_cons(x)).max())

    for zones in (False, True):
        problem = power.HydrothermalProblem(prohibited_zones=zones)
        x = np.tile([9, 8, 18, 19], 24)
        print("Restricted discharges", zones, "final storage", problem.storage(x)[-1],
              "target errors", problem.get_eq_cons(x), "infeasible limits", np.count_nonzero(problem.get_cons(x) > 0))


if __name__ == "__main__":
    fm = rw.FMSoundProblem()
    assert fm.evaluate([1, 5, -1.5, 4.8, 2, 4.9])[0] == 0
    optimize_catalyst()
    rng = np.random.default_rng(42)
    for model in (rw.LennardJonesProblem(), rw.StirredTankProblem(), rw.SiliconClusterProblem("B"), rw.SiliconClusterProblem("C"),
                  rw.PolyphaseRadarProblem(), rw.TransmissionExpansionProblem(), rw.CircularAntennaProblem()):
        candidate = rng.uniform(model.lb, model.ub)
        print(model.name, model.paras, "score", model.evaluate(candidate))
    generation_plans()
