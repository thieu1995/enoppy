"""Interplanetary trajectory optimization, CEC 2011 F12 and F13.

Models follow ESA's GTOP Messenger Full and Cassini 2 problems and the
planetary constants in the competition archive. All states are heliocentric
in km and km/s. The propagator uses universal variables and the zero-revolution
Lambert solution follows Izzo (https://arxiv.org/abs/1403.2705).

Reference missions and input bounds https://github.com/P-N-Suganthan/CEC-2011--Real_World_Problems
"""

from abc import abstractmethod
from math import acos, asin, asinh, cos, cosh, pi, sin, sinh, sqrt

import numpy as np
from scipy.optimize import brentq
from scipy.special import hyp2f1

from enoppy.paper_based._base import _FixedProblem
from enoppy.paper_based.data import _table


_SUN = 1.32712428e11
_AU = 149597870.691
_DAY = 86400
# Row group in the ephemeris, gravitational parameter (km³/s²), radius (km).
_PLANETS = {
    "Mercury": (0, 22321, 2440),
    "Venus": (1, 324860, 6052),
    "Earth": (2, 398601.19, 6378),
    "Jupiter": (3, 126.7e6, 71492),
    "Saturn": (4, 37939519.70883, 60330),
}


def _unit(vector):
    length = np.linalg.norm(vector)
    if length == 0:
        raise ValueError("Undefined direction in trajectory geometry")
    return vector / length


def _planet_state(planet, epoch):
    """Compute position and velocity at a date in MJD2000 days."""
    index = _PLANETS[planet][0]
    centuries = (epoch + 36525) / 36525
    coefficients = _table("ephemeris").reshape(5, 6, 4)[index]
    elements = coefficients @ np.array([1, centuries, centuries**2, centuries**3])
    a, e = elements[0] * _AU, elements[1]
    inclination, node, periapsis, mean = np.deg2rad(elements[2:])
    mean %= 2 * pi
    anomaly = brentq(lambda value: value - e * sin(value) - mean, 0, 2 * pi, xtol=1e-14)
    # Rotate the two orthogonal orbital axes into the ecliptic frame.
    ascending = np.array([cos(node), sin(node), 0])
    transverse = np.array([-sin(node) * cos(inclination), cos(node) * cos(inclination), sin(inclination)])
    p = cos(periapsis) * ascending + sin(periapsis) * transverse
    q = (-sin(periapsis) * ascending + cos(periapsis) * transverse) * sqrt(1 - e**2)
    position = a * ((cos(anomaly) - e) * p + sin(anomaly) * q)
    velocity = sqrt(_SUN / a) * (cos(anomaly) * q - sin(anomaly) * p) / (1 - e * cos(anomaly))
    return position, velocity


def _universal_terms(chi, alpha):
    """Return chi² C(z) and chi³ S(z) for z = alpha chi², including parabolic motion."""
    z = alpha * chi**2
    if abs(z) < 1e-3:
        return (chi**2 * (1 / 2 - z / 24 + z**2 / 720 - z**3 / 40320),
                chi**3 * (1 / 6 - z / 120 + z**2 / 5040 - z**3 / 362880))
    if z > 0:
        u = sqrt(z)
        return (1 - cos(u)) / alpha, (u - sin(u)) / alpha**1.5
    u = sqrt(-z)
    return (cosh(u) - 1) / -alpha, (sinh(u) - u) / (-alpha)**1.5


def _propagate(position, velocity, seconds):
    """Coast for a positive time by solving Kepler's equation in scaled units."""
    radius = np.linalg.norm(position)
    speed = sqrt(_SUN / radius)
    r, v = position / radius, velocity / speed
    time = seconds * speed / radius
    radial = r @ v
    alpha = 2 - v @ v
    if alpha > 0:
        time %= 2 * pi / alpha**1.5

    def residual(chi):
        c, s = _universal_terms(chi, alpha)
        return chi + radial * c + (1 - alpha) * s - time

    upper = 1 / max(1, sqrt(abs(alpha)))
    while residual(upper) < 0:
        upper *= 2
    chi = brentq(residual, 0, upper, xtol=1e-14)
    c, s = _universal_terms(chi, alpha)
    # Lagrange f and g coefficients and their time derivatives.
    final = (1 - c) * r + (time - s) * v
    distance = np.linalg.norm(final)
    derivative = ((alpha * s - chi) * r + (distance - c) * v) / distance
    return radius * final, speed * derivative


def _flight_time(x, lam):
    """Dimensionless time of flight on the single-arc Lambert branch."""
    y = sqrt(1 - lam**2 * (1 - x**2))
    if 0.8 < x < 1.2:
        # Battin's hypergeometric form avoids cancellation at x = 1.
        eta = y - lam * x
        argument = (1 - lam - x * eta) / 2
        return eta * (lam + 2 * eta**2 * hyp2f1(3, 1, 2.5, argument) / 3)
    if x < 1:
        angle = acos(max(-1, min(1, x * y + lam * (1 - x**2))))
    else:
        angle = asinh((y - lam * x) * sqrt(x**2 - 1))
    return (angle / sqrt(abs(1 - x**2)) - x + lam * y) / (1 - x**2)


def _lambert(start, end, seconds):
    """Velocities for the prograde transfer between two prescribed positions."""
    r1, r2 = np.linalg.norm(start), np.linalg.norm(end)
    chord = np.linalg.norm(end - start)
    semiperimeter = (r1 + r2 + chord) / 2
    normal = _unit(np.cross(start, end))
    lam = sqrt(max(0, 1 - chord / semiperimeter))
    if normal[2] <= 0:
        normal, lam = -normal, -lam
    time = seconds * sqrt(2 * _SUN / semiperimeter**3)
    upper = 1.0
    while _flight_time(upper, lam) > time:
        upper *= 2
    x = brentq(lambda value: _flight_time(value, lam) - time, -1 + 1e-12, upper, xtol=1e-14)
    y = sqrt(1 - lam**2 * (1 - x**2))
    rho = (r1 - r2) / chord
    gamma = sqrt(_SUN * semiperimeter / 2)
    radial = lam * y - x
    offset = rho * (lam * y + x)
    transverse = sqrt(max(0, 1 - rho**2)) * (y + lam * x)
    a, b = start / r1, end / r2
    first = gamma / r1 * ((radial - offset) * a + transverse * np.cross(normal, a))
    last = gamma / r2 * (-(radial + offset) * b + transverse * np.cross(normal, b))
    return first, last


def _flyby(planet, incoming, velocity, radius_factor, angle):
    """Rotate the relative velocity in the encounter plane without a powered burn."""
    _, mu, radius = _PLANETS[planet]
    relative = incoming - velocity
    speed = np.linalg.norm(relative)
    turn = 2 * asin(1 / (1 + radius_factor * radius * speed**2 / mu))
    along = _unit(relative)
    normal = _unit(np.cross(along, velocity))
    perpendicular = cos(angle) * normal + sin(angle) * np.cross(along, normal)
    return velocity + speed * (cos(turn) * along + sin(turn) * perpendicular)


def _launch(position, velocity, speed, u, v):
    along = _unit(velocity)
    pole = _unit(np.cross(position, velocity))
    plane = cos(2 * pi * u) * along + sin(2 * pi * u) * np.cross(pole, along)
    vertical = 1 - 2 * v
    return velocity + speed * (sqrt(1 - vertical**2) * plane + vertical * pole)


class _TrajectoryProblem(_FixedProblem):
    """One deep-space maneuver per interplanetary leg with unpowered flybys."""

    differentiable = False
    _count_launch = False

    @abstractmethod
    def _arrival(self, relative_speed):
        """Return the terminal maneuver in km/s."""

    def delta_v(self, x):
        """Return individual maneuver costs in km/s, including only charged burns."""
        x = np.asarray(x, dtype=float)
        legs = len(self.sequence) - 1
        epoch, excess, u, v = x[:4]
        times, fractions, radii, angles = np.split(x[4:], [legs, 2 * legs, 3 * legs - 1])
        position, velocity = _planet_state(self.sequence[0], epoch)
        outgoing = _launch(position, velocity, excess, u, v)
        costs = [excess] if self._count_launch else []
        for i, days in enumerate(times):
            planet = self.sequence[i + 1]
            epoch += days
            burn, before = _propagate(position, outgoing, days * fractions[i] * _DAY)
            position, velocity = _planet_state(planet, epoch)
            after, incoming = _lambert(burn, position, days * (1 - fractions[i]) * _DAY)
            costs.append(np.linalg.norm(after - before))
            if i + 1 < legs:
                outgoing = _flyby(planet, incoming, velocity, radii[i], angles[i])
        costs.append(self._arrival(np.linalg.norm(incoming - velocity)))
        return np.array(costs)

    def get_objs(self, x):
        try:
            return np.array([self.delta_v(x).sum()])
        except (ArithmeticError, ValueError):
            # A collinear transfer or undefined encounter has no usable score.
            return np.array([np.inf])


class MessengerFullProblem(_TrajectoryProblem):
    """F12. Minimize onboard delta-v for Mercury orbit insertion with five flybys."""

    name = "Messenger Full"
    sequence = ("Earth", "Venus", "Venus", "Mercury", "Mercury", "Mercury", "Mercury")
    _limits = (((1900, 2300), (2.5, 4.05), (0, 1), (0, 1)) + ((100, 500),) * 5 + ((100, 600),)
               + ((0.01, 0.99),) * 6 + ((1.1, 6),) * 2 + ((1.05, 6),) * 3 + ((-pi, pi),) * 5)

    def _arrival(self, relative_speed):
        mu_over_radius = _PLANETS["Mercury"][1] / 2640
        return abs(sqrt(relative_speed**2 + 2 * mu_over_radius) - sqrt(1.704 * mu_over_radius))


class Cassini2Problem(_TrajectoryProblem):
    """F13. Minimize launch excess, five deep-space burns and Saturn rendezvous cost."""

    name = "Cassini 2"
    sequence = ("Earth", "Venus", "Venus", "Earth", "Jupiter", "Saturn")
    _count_launch = True
    _limits = (((-1000, 0), (3, 5), (0, 1), (0, 1), (100, 400), (100, 500), (30, 300), (400, 1600), (800, 2200))
               + ((0.01, 0.9),) * 5 + ((1.05, 6), (1.05, 6), (1.15, 6.5), (1.7, 291)) + ((-pi, pi),) * 4)

    def _arrival(self, relative_speed):
        return relative_speed
