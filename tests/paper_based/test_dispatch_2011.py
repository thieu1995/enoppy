"""Engineering data checks for the CEC 2011 F11 dispatch systems.

Reference https://github.com/P-N-Suganthan/CEC-2011--Real_World_Problems
"""

import numpy as np
import pytest

from enoppy.paper_based import dispatch_2011 as dispatch


@pytest.mark.parametrize("units,demand,minimum_cost,loss,midpoint_cost,constraints", [
    (6, 1263, 5037.6, 1.1489, 11040.025, 25),
    (13, 1800, 7626.654, 0, 18890.18613698, 1),
    (15, 2630, 15476.25705, 5.0365, 28941.30413325, 42),
    (40, 10500, 65111.82816, 0, 119193.34006185, 1),
    (140, 49342, 1196028.439898, 0, 1808848.49282860, 292),
])
def test_static_dispatch_data(units, demand, minimum_cost, loss, midpoint_cost, constraints):
    p = dispatch.EconomicDispatchProblem(units)
    assert p.n_dims == units and p.n_cons == constraints
    assert (p.ub > p.lb).all()
    assert p.transmission_loss(p.lb) == pytest.approx(loss)
    assert p.get_eq_cons(p.lb)[0] == pytest.approx(demand + loss - p.lb.sum())
    # The 13- and 40-unit tables only specify the power balance.
    assert p.get_ineq_cons(p.lb).shape == (constraints - 1,)
    # At minimum generation the valve ripple vanishes on every unit.
    assert p.get_objs(p.lb)[0] == pytest.approx(minimum_cost, rel=1e-10)
    assert p.get_objs((p.lb + p.ub) / 2)[0] == pytest.approx(midpoint_cost, rel=1e-10)


def test_open_zones_ramps_and_exact_balance():
    p = dispatch.EconomicDispatchProblem(6)
    x = p.lb
    x[0] = 220
    limits = p.get_ineq_cons(x)
    assert limits[0] == 220 - 440 - 80
    assert limits[6] == 440 - 220 - 120
    assert limits[12] == 10
    for end in (210, 240):
        x[0] = end
        assert p.get_ineq_cons(x)[12] == 0
    p = dispatch.EconomicDispatchProblem(13)
    x = p.lb + (p.demand - p.lb.sum()) / (p.ub - p.lb).sum() * (p.ub - p.lb)
    np.testing.assert_allclose(p.evaluate(x), p.get_objs(x))


@pytest.mark.parametrize("units,dimensions,cost,first", [(5, 120, 15418.32, 260.4593), (10, 216, 516508.35264, 346)])
def test_daily_schedule(units, dimensions, cost, first):
    p = dispatch.DynamicDispatchProblem(units)
    assert p.n_dims == dimensions
    assert p.n_eq_cons == 24 and p.n_ineq_cons == 46 * (dimensions // 24)
    assert p.get_objs(p.lb)[0] == pytest.approx(cost)
    assert p.schedule(p.lb).shape == (24, units)
    if units == 10:
        np.testing.assert_array_equal(p.schedule(p.ub)[:, -1], np.full(24, 55))
    np.testing.assert_allclose(p.get_eq_cons(p.lb), first + p.demand - p.demand[0])
    x = p.lb
    x[dimensions // 24] = p.ub[0]
    change = p.ub[0] - p.lb[0]
    up, down = p.get_ineq_cons(x).reshape(2, 23, -1)
    assert up[0, 0] == down[1, 0] == change - (30 if units == 5 else 80)
    assert (up[1:] < 0).all()


def test_reservoir_delays_and_terminal_balance():
    p = dispatch.HydrothermalProblem()
    v = p.storage(p.lb)
    np.testing.assert_allclose(v[:2], [[105, 82, 168.1, 109.8], [109, 84, 166.3, 99.2]])
    changed = p.lb
    changed[:4] += 1
    # Extra discharge in hour one reaches downstream reservoirs after 2, 3 and 4 hours.
    np.testing.assert_allclose((p.storage(changed) - v)[:5, 2:], [[-1, -1], [-1, -1], [0, -1], [1, -1], [1, 0]], atol=1e-12)
    np.testing.assert_allclose(p.get_eq_cons(p.lb), v[-1] - [120, 70, 170, 140])
    q = dispatch.HydrothermalProblem(prohibited_zones=True)
    x = np.tile([8.5, 7.5, 23, 16], 24)
    np.testing.assert_allclose(q.get_ineq_cons(x)[-4:], [0.5, 0.5, 1, 0])
    np.testing.assert_allclose(q.get_objs(x), p.get_objs(x))
    assert q.n_cons == p.n_cons + 96
    assert p.get_objs((p.lb + p.ub) / 2)[0] == pytest.approx(968991.882332)


@pytest.mark.parametrize("problem", [dispatch.EconomicDispatchProblem, dispatch.DynamicDispatchProblem])
def test_invalid_generator_count(problem):
    with pytest.raises(ValueError, match="units"):
        problem(units=12)
