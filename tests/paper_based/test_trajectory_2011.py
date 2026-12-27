"""GTOP reference solutions and independent two-body invariants."""

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from enoppy.paper_based import trajectory_2011 as orbit


# ESA GTOP solution tables, distances in km and times in days.
# https://www.esa.int/gsp/ACT/projects/gtop/messenger_full/
MESSENGER = [
    2037.7358116960818, 4.036904766842642, 0.555556999357183, 0.636428972195638,
    451.4843821657904, 224.69426323862962, 221.85663171746745, 265.9333414440538,
    357.9769956448244, 534.1065761783717, 0.532515156187294, 0.706442511540274,
    0.718411658825252, 0.759622141750054, 0.828618506885608, 0.90285148564047,
    1.424762657242012, 1.10000000685063, 1.050585900931688, 1.05,
    1.05, 2.820002913100699, 1.513622824139136, 2.593053687091726,
    1.754040819378354, 1.568520102392375,
]
# https://www.esa.int/gsp/ACT/projects/gtop/cassini2/
CASSINI = [
    -775.073192377, 3.34939840763, 0.519859871615, 0.377648835192,
    164.514496917, 420.857826262, 54.7953357438, 587.550012334,
    2172.83783929, 0.666969680984, 0.437098773474, 0.0143681690338,
    0.0151496118993, 0.0852702838402, 1.54714942102, 1.18980793974,
    1.25955058062, 71.3030467945, -1.62797088705, -1.98297404025,
    -1.53976626419, -1.51425029677,
]


@pytest.mark.parametrize("cls, x, published", [
    (orbit.MessengerFullProblem, MESSENGER, 1.972),
    (orbit.Cassini2Problem, CASSINI, 8.530),
])
def test_esa_solution(cls, x, published):
    problem = cls()
    assert np.all((problem.lb <= x) & (x <= problem.ub))
    costs = problem.delta_v(x)
    assert costs.shape == (7,) and np.all(costs >= 0)
    if cls is orbit.Cassini2Problem:
        assert costs[0] == x[1]
    assert costs.sum() == pytest.approx(published, abs=0.0005)
    np.testing.assert_allclose(problem.evaluate(x), [costs.sum()])


@pytest.mark.parametrize("cls", [orbit.MessengerFullProblem, orbit.Cassini2Problem])
def test_trajectory_search_box(cls):
    p = cls()
    samples = np.random.default_rng(42).uniform(p.lb, p.ub, (20, p.n_dims))
    for x in [p.lb, p.ub, *samples]:
        assert 0 < p.evaluate(x)[0] < np.inf


def test_radial_launch_has_no_orbital_plane(monkeypatch):
    # A collinear state cannot define the launch frame. The diagnostic
    # method explains the failure and the optimizer gets a rejected design.
    monkeypatch.setattr(orbit, "_planet_state", lambda planet, epoch: (np.array([1.5e8, 0, 0]), np.array([30., 0, 0])))
    p = orbit.Cassini2Problem()
    with pytest.raises(ValueError, match="Undefined direction"):
        p.delta_v(p.lb)
    assert np.isposinf(p.evaluate(p.lb)[0])


def test_messenger_legs_against_numerical_integration(monkeypatch):
    # This ESA row is labelled 1.983 km/s. Independently integrate the
    # coasts and check that all six Lambert arcs reach the intended planet.
    candidate = [
        2037.7936501399943, 4.035829738138824, 0.555436051620218, 0.636393238132614,
        451.4477503556057, 224.6942088673417, 221.88017709145203, 265.15167064870457,
        358.2884006017179, 534.2128416884613, 0.538362042300023, 0.753339114855577,
        0.719294670714628, 0.750352217362636, 0.830544140272688, 0.902346174479331,
        1.424520437366302, 1.100327418086428, 1.050586612441532, 1.164323431714812,
        1.072024806423244, 2.820081320974608, 1.515793529485625, 2.58829268511721,
        1.756804428126312, 1.530086523658156,
    ]
    propagate, lambert = orbit._propagate, orbit._lambert

    def rhs(t, state):
        radius = state[:3]
        return np.r_[state[3:], -orbit._SUN * radius / np.linalg.norm(radius)**3]

    def check_arc(position, velocity, seconds, expected_position, expected_velocity):
        result = solve_ivp(rhs, (0, seconds), np.r_[position, velocity], method="DOP853", rtol=1e-12, atol=1e-13)
        assert result.success
        np.testing.assert_allclose(result.y[:3, -1], expected_position, atol=0.1, rtol=0)
        np.testing.assert_allclose(result.y[3:, -1], expected_velocity, atol=1e-7, rtol=0)

    def coast(start, velocity, seconds):
        end, last = propagate(start, velocity, seconds)
        check_arc(start, velocity, seconds, end, last)
        return end, last

    def transfer(start, end, seconds):
        first, last = lambert(start, end, seconds)
        check_arc(start, first, seconds, end, last)
        return first, last

    monkeypatch.setattr(orbit, "_propagate", coast)
    monkeypatch.setattr(orbit, "_lambert", transfer)
    assert orbit.MessengerFullProblem().evaluate(candidate)[0] == pytest.approx(1.98588449, abs=1e-6)


def test_circular_coast_after_one_and_a_quarter_turns():
    speed = np.sqrt(orbit._SUN / orbit._AU)
    period = 2 * np.pi * orbit._AU / speed
    r, v = orbit._propagate(np.array([orbit._AU, 0, 0]), np.array([0, speed, 0]), 1.25 * period)
    np.testing.assert_allclose(r / orbit._AU, [0, 1, 0], atol=1e-12)
    np.testing.assert_allclose(v / speed, [-1, 0, 0], atol=1e-12)


@pytest.mark.parametrize("factor", [0.8, np.sqrt(2), 1.8])
def test_energy_and_angular_momentum(factor):
    r = np.array([orbit._AU, 0, 0])
    v = np.array([0, factor * np.sqrt(orbit._SUN / orbit._AU), 0])
    end, arrival = orbit._propagate(r, v, 80 * orbit._DAY)
    np.testing.assert_allclose(np.cross(r, v), np.cross(end, arrival), rtol=1e-11)
    energy = v @ v / 2 - orbit._SUN / np.linalg.norm(r)
    assert arrival @ arrival / 2 - orbit._SUN / np.linalg.norm(end) == pytest.approx(energy, abs=1e-9)


@pytest.mark.parametrize("direction, days", [(1, 5), (1, 90), (-1, 280)])
def test_transfer_reaches_endpoint(direction, days):
    start = orbit._AU * np.array([1.0, 0, 0])
    target = orbit._AU * np.array([0, direction * 0.9, 0.1])
    seconds = days * orbit._DAY
    first, last = orbit._lambert(start, target, seconds)
    assert np.cross(start, first)[2] > 0
    position, velocity = orbit._propagate(start, first, seconds)
    np.testing.assert_allclose(position / orbit._AU, target / orbit._AU, atol=1e-10)
    np.testing.assert_allclose(velocity, last, atol=1e-9)


def test_flyby_conserves_relative_speed():
    velocity = np.array([0., 35., 0.])
    incoming = np.array([4., 33.5, 0.8])
    outgoing = orbit._flyby("Venus", incoming, velocity, 1.3, 0.2)
    assert np.linalg.norm(outgoing - velocity) == pytest.approx(np.linalg.norm(incoming - velocity))
    assert not np.allclose(outgoing, incoming)
    with pytest.raises(ValueError):
        orbit._unit(np.zeros(3))
