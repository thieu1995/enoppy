CEC engineering suites
======================

Use ``enoppy.cec`` to run one case or enumerate all 129 configurations. Each
call to ``get_problem`` creates an independent instance with its own evaluation
counter. The case identifier is a string. In particular, ``F11.1`` and
``F11.10`` select different dispatch models.

.. code-block:: python

   import numpy as np
   from enoppy import cec

   for year in (2011, 2020, 2021):
       print(year, cec.problem_ids(year))

   p = cec.get_problem(2021, "RCM50")
   x = (p.lb + p.ub) / 2
   print(p.n_dims, p.n_objs, p.n_ineq_cons, p.n_eq_cons)  # 6 2 0 1
   print(p.get_objs(x))      # raw fuel cost and emissions
   print(p.get_eq_cons(x))   # signed power balance
   print(p.evaluate(x))      # penalized objective vector

   # A constrained optimizer can consume both arrays directly.
   p = cec.get_problem(2020, "RC36", f_penalty=lambda f, c: (f, c))
   x = np.zeros(p.n_dims)
   x[:37] = 0.98
   objectives, residuals = p.evaluate(x)

Use minimization for the CEC scores. RC28 retains the positive load rating
of the evaluator. See :doc:`paper_models` for an example of maximizing
physical capacity. D, M, G and H below count variables, objectives,
inequalities and equalities. Bounds are separate. Check ``p.lb`` and ``p.ub``
before evaluating a candidate. For mixed variables, call ``p.amend_position(x)``
before passing the design to ``get_objs``, ``get_ineq_cons`` or ``get_eq_cons``.
Pass the original candidate to ``evaluate``, which handles decoding itself.

For the cases introduced here, the combined residuals start with
``abs(h) - 1e-4`` followed by ``g``. Feasibility requires every residual to be
nonpositive. The default score adds ``1e8`` times the sum of positive
residuals to every objective. Use the raw objectives and signed equations
when comparing with solvers that use other penalties or tolerances.

Case index
----------

.. csv-table::
   :header: "Suite", "Identifiers", "Cases", "Details"
   :widths: 12 32 10 46

   2011, "F1–F10, F11.1–F11.10, F12–F13", 22, "Signals, materials, process control, electricity and spaceflight"
   2020, RC01–RC57, 57, "Single-objective process, mechanical, electrical and agricultural designs"
   2021, RCM01–RCM50, 50, "Multi-objective mechanical, process and electrical designs"

For F1–8, F10, F11.1–9, RC25–33, RC44–50 and RCM01–35 see
:doc:`engineering` and :doc:`fsm_cmo`. Direct constructors such as
``design_2020.RC36()`` and ``rwcmop_2021.RCM49()`` are also available
in ``enoppy.paper_based``. The following sections describe the remaining
models and how they relate to earlier paper identifiers.

CEC 2011
--------

Transmission pricing
~~~~~~~~~~~~~~~~~~~~

``F9`` uses ``real_world_2011.TransmissionPricingProblem`` (D=126, M=1,
G=0, H=27). Reshape the vector into six rows of 21 load allocations in
generator order. A value of 1 represents 100 MW. Fixed bilateral trades
are already accounted for. The first six equalities are row sums minus
uncommitted supply. The last 21 are column sums minus uncommitted demand.
One equation is redundant because total supply equals total demand.

The reduced DC equations use bus 1 as the reference. Each of the 41 line
costs is proportional to reactance. Shares depend on absolute branch
usage by all candidate and committed trades. A line with zero usage
allocates zero cost. ``tariffs(x)`` returns the six generator and 21 load
rates. The objective sums their squared errors relative to the CEC targets.
The original ``cost_fn.m`` adds ``500000 * sum(abs(h))`` to the raw cost.
ENOPPY exposes ``h`` separately and applies the standard penalty by default.

.. code-block:: python

   import numpy as np
   from enoppy import cec

   p = cec.get_problem(2011, "F9")
   supply, demand = np.split(-p.get_eq_cons(p.lb), [6])
   x = (np.outer(supply, demand) / supply.sum()).ravel()
   assert np.all(p.get_cons(x) <= 0)
   np.testing.assert_allclose(p.evaluate(x), [78.02144231])

Hydrothermal case 3
~~~~~~~~~~~~~~~~~~~

``F11.10`` is ``dispatch_2011.HydrothermalProblem(valve_points=True)``
(D=96, M=1, G=432, H=4). Use 24 consecutive blocks of four hourly
discharges as in F11.8. The equations retain the prohibited intervals
of F11.9 and add ``abs(700 * sin(0.085 * (500 - P)))`` to the hourly
thermal cost for output P in MW. The case 3 MATLAB file describes both
features but comments out the valve term and disables the zone penalty.
ENOPPY implements the stated case with both features enabled. For the
smooth cost use F11.8 or F11.9.

Spacecraft trajectories
~~~~~~~~~~~~~~~~~~~~~~~

.. csv-table::
   :header: "Case", "Class in trajectory_2011", "D", "Encounter sequence"

   F12, MessengerFullProblem, 26, Earth → Venus → Venus → Mercury → Mercury → Mercury → Mercury
   F13, Cassini2Problem, 22, Earth → Venus → Venus → Earth → Jupiter → Saturn

Both cases have one objective and only box bounds. For L transfer legs,
concatenate the following groups in order.

#. Departure epoch in MJD2000 days, launch excess speed in km/s and two
   direction parameters ``u, v`` between 0 and 1.
#. L flight times in days and L fractional times to the deep-space maneuver.
#. L − 1 flyby periapsis radii in units of the encountered planet's radius
   and L − 1 flyby plane angles in radians.

The model uses polynomial planetary elements, two-body Kepler propagation,
a prograde zero-revolution Lambert transfer and an unpowered flyby between
successive legs. ``delta_v(x)`` returns seven costs in km/s. F12 charges
six maneuvers and Mercury insertion at a periapsis radius of 2640 km and
eccentricity 0.704. F13 charges launch excess, five maneuvers and Saturn
rendezvous. The objective is their sum. Undefined transfer geometry
receives positive infinity.

The tests reproduce the 1.972 km/s and 8.530 km/s solutions in ESA's
`Messenger Full <https://www.esa.int/gsp/ACT/projects/gtop/messenger_full/>`_
and `Cassini 2 <https://www.esa.int/gsp/ACT/projects/gtop/cassini2/>`_
tables to the reported precision. The trajectory example evaluates two
other published designs. The transfer solver uses
`Izzo's time-of-flight formulation <https://arxiv.org/abs/1403.2705>`_.

When comparing with the ESA tables, record the actual candidate vector.
Two identical vectors are listed at 2.113 and 2.104 km/s for Messenger,
and another pair at 8.385 and 8.383 km/s for Cassini. For the Messenger
vector starting at epoch 2037.79365014, ENOPPY obtains 1.98588449 km/s
while the table lists 1.983 km/s. The trajectory tests check each coast
and transfer for this vector by integrating the two-body equations with
SciPy. The cause of the difference from the table remains unresolved.

CEC 2020
--------

Earlier process and mechanical designs
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use ``design_2020.RC01`` through ``RC24`` or the year-based lookup for CEC
numbering. The existing ``rwco_2020.p1`` through ``p24`` follow the earlier
paper. They remain available with their original search spaces.

.. csv-table::
   :header: "CEC code", "Earlier alias", "Design or difference"

   RC01–02, p1–2, Heat exchanger networks
   RC03, p6, Alkylation
   RC04, p7, Reactor network
   RC05, p3, Haverly pooling
   RC06, p4, Blending and separation
   RC07, p5, Tighter flow bounds and reordered balance equations
   RC08–10, p8–10, Process synthesis and flowsheet design
   RC11, p11, "Seven variables with total feed and two binary selections. The paper has eight variables."
   RC12–13, p12–13, Process synthesis and design
   RC14, p14, Ten constraints with joint stage capacity for both products. The paper has thirteen.
   RC15–24, p15–24, Mechanical designs from speed reducer through robot gripper

The lookup uses ENOPPY's existing paper implementations for the shared
designs. In particular RC08–10, RC12–13, RC18 and RC21–22 retain the
paper's integer encodings. Inspect their bounds when importing saved
population vectors. RC17 and RC21 expose all four and eight inequalities
respectively as evaluated in the MATLAB functions. The report's summary
table lists three and seven. See the project corrections log for additional
formulation notes.

Power systems
~~~~~~~~~~~~~

All ten models have M=1 and G=0. The classes in ``power_systems`` take
the case number as ``case`` except for ``PhaseBalancingProblem``.
Power and voltage use per-unit values. Each complex block stores all
real parts followed by all imaginary parts. For a power block these are
the active and reactive powers. Bus numbers below start at one.

.. csv-table::
   :header: "Code", "Class", "D", "H", "Objective"
   :widths: 11 30 7 7 45

   RC34, PhaseBalancingProblem, 118, 108, Transformer current imbalance
   RC35, DistributionSizingProblem, 153, 148, Active loss
   RC36, DistributionSizingProblem, 158, 148, Mean of active and reactive losses
   RC37, OptimalPowerFlowProblem, 126, 116, Active loss
   RC38, OptimalPowerFlowProblem, 126, 116, Fuel cost
   RC39, OptimalPowerFlowProblem, 126, 116, Fuel cost plus 0.75 times generation minus demand
   RC40, MicrogridProblem, 76, 76, Squared power mismatch in islanded operation
   RC41, MicrogridProblem, 74, 74, Squared power mismatch with grid connection
   RC42, MicrogridProblem, 86, 76, Net active injection
   RC43, MicrogridProblem, 86, 76, Mean net active and reactive injections

* **RC34** uses 27 complex voltages, 27 complex power injections and five
  complex generator outputs at positions 9, 16, 21, 24 and 30. The first
  three phases have fixed unit magnitudes and angles 0, 240 and 120 degrees.
* **RC35–36** use 37 complex voltages and 37 complex injections followed
  by five active outputs at buses 34–38. RC36 appends five reactive outputs.
  Loads depend on voltage magnitude.
* **RC37–39** use 29 complex voltages, 29 complex injections and five
  complex generator outputs at buses 2, 13, 22, 23 and 27. The reference
  generator's active output follows from its current.
* **RC40–43** start with 37 complex voltages. RC41 fixes the reference
  voltage at 1 and the five injections at ``0.2 + 0.18j``. The others
  append frequency and reference voltage, with ``1e-5`` added to the
  latter. RC40 has fixed droop coefficients. RC42–43 append five active
  then five reactive droop coefficients at buses 34–38.

For RC34–39, equations are grouped by real and imaginary current errors,
then active and reactive power errors, omitting reference positions.
RC40–43 use only current errors and include the reference bus except in
RC41. The specified current is the conjugate of power divided by voltage.
A zero voltage makes that residual infinite. Start with nonzero voltages
when evaluating a search algorithm.

Livestock feed rations
~~~~~~~~~~~~~~~~~~~~~~

All seven models minimize the total price of an ingredient vector. Each
amount ranges from 0 to 10. The CSV row order matches the ingredient
columns of the CEC data.

.. csv-table::
   :header: "Case", "Class in design_2020", "D", "G", "H", "Configuration"

   RC51–54, BeefRationProblem, 59, 14, 1, "case=1–4 with dry matter targets 6.9, 9.8, 8.7 and 5.6"
   RC55–57, DairyRationProblem, 64, 0, 6, "case=1–3 with six different nutrient targets per case"

For beef, each lower residual precedes its upper residual. The seven
quantities are protein, digestible nutrients, calcium, phosphorus, share
of ingredients 1–17, moisture fraction and total of ingredients 34–59.
An empty ration has undefined fractions and receives an infinite score.

.. important::

   RC51 has no feasible mix at the standard tolerance. If T is the total
   amount, at least 29.5% must come from ingredients 1–17, and at least
   9.2 units from ingredients 34–59. Hence ``T >= 9.2 / 0.705``. Dry matter
   plus moisture is at least one per unit in the data. The moisture cap
   implies at least ``0.5288 * T >= 6.90065248`` dry matter, above the allowed
   6.9001. The original targets are preserved. Compare constraint violations
   alongside objective values for this case.

Dairy residuals use the nutrient coefficients in source rows 12, 2, 3,
13, 14 and the sum of rows 2–11. The six target intervals have half-width
``p.epsilon``. Enforcing exact equality instead can change feasibility.
The ration example solves the three linear programs with SciPy, leaving
a small numerical margin. The tests reproduce the reference costs
6696.4145128 for RC55 and 3213.2917019 for RC57 at the full tolerance.

CEC 2021
--------

Power networks and dispatch
~~~~~~~~~~~~~~~~~~~~~~~~~~~

G=0 for all of these cases. The following table gives the returned objective
order. I is transformer current imbalance, P active loss, Q reactive loss,
C fuel cost and Dv the sum of squared voltage magnitude deviations from
one. The decision variables and residuals use the same complex block
convention as CEC 2020.

.. csv-table::
   :header: "Code", "Class in power_systems", "D", "M", "H", "Objectives"

   RCM36, PhasePlanningProblem, 28, 2, 24, "I, P"
   RCM37, PhasePlanningProblem, 28, 2, 24, "I, Q"
   RCM38, PhasePlanningProblem, 28, 2, 24, "Q, P"
   RCM39, PhasePlanningProblem, 28, 3, 24, "I, P, Q"
   RCM40, MultiObjectivePowerFlowProblem, 34, 2, 26, "P, Q*"
   RCM41, MultiObjectivePowerFlowProblem, 34, 3, 26, "P, Q*, Dv"
   RCM42, MultiObjectivePowerFlowProblem, 34, 2, 26, "P, Dv"
   RCM43, MultiObjectivePowerFlowProblem, 34, 2, 26, "C, P"
   RCM44, MultiObjectivePowerFlowProblem, 34, 3, 26, "C, P, Q"
   RCM45, MultiObjectivePowerFlowProblem, 34, 3, 26, "C, P, Dv"
   RCM46, MultiObjectivePowerFlowProblem, 34, 4, 26, "C, P, Q, Dv"
   RCM47, DroopPlanningProblem, 18, 2, 12, "P, Q"
   RCM48, DroopPlanningProblem, 18, 2, 12, "P, Dv"
   RCM49, DroopPlanningProblem, 18, 3, 12, "P, Q, Dv"
   RCM50, EnvironmentalDispatchProblem, 6, 2, 1, "C, emissions"

* **RCM36–39** use 12 complex voltages after the three fixed phases
  and two complex generator outputs at positions 7 and 15. The first
  12 equations balance active power and the last 12 balance reactive power.
* **RCM40–46** use 13 complex voltages and four complex generator outputs
  at buses 2, 3, 6 and 8. Equations balance active then reactive power at
  buses 2–14. Dv excludes bus 1. In RCM40–41, Q* uses bus 2 current in the
  bus 1 reactive term, matching the competition evaluator. RCM44 and RCM46
  use bus 1 current. The cost function keeps reference generation at zero.
* **RCM47–49** use five complex voltages, frequency, reference voltage
  increased internally by ``1e-5``, three active and three reactive droop
  coefficients at buses 4–6. P and Q sum specified net injections. Dv
  includes the reference voltage. The 12 equations give real then imaginary
  current errors on all six buses. The summary table lists two objectives
  for RCM49. Both the executable function and its parameter file specify
  three and ENOPPY returns all three.
* **RCM50** takes six generator outputs in MW. The single equality is
  ``sum(x) - 1200 - x @ B @ x``, where B is the loss coefficient matrix.
  Both cost and emissions sum quadratic functions of the individual outputs.

Examples and data sources
-------------------------

Run these modules from a checkout after installing ENOPPY. They require
only NumPy and SciPy and work without downloading data.

.. code-block:: console

   python -m examples.example_cec
   python -m examples.example_trajectories
   python -m examples.example_power_systems
   python -m examples.example_rations

The first example evaluates every case and compares hydrothermal costs.
The second prints each charged maneuver. The third constructs balanced
transfers, inspects AC residuals and solves the RCM50 balance with a scalar
root finder. The fourth checks a beef mix and optimizes dairy rations.

The input tables in ``enoppy.paper_based.data`` are read-only after loading.
Each CSV header identifies its source and columns. Sparse matrix indices
and bus identifiers are one-based.

* The `2011 competition archive <https://github.com/P-N-Suganthan/CEC-2011--Real_World_Problems>`_
  provides the IEEE bus and line data, hydrothermal case files, orbit
  parameters and ephemeris coefficients.
* The `2020 competition archive <https://github.com/P-N-Suganthan/2020-RW-Constrained-Optimisation>`_
  provides the report, ``FunctionPS1``, ``FunctionPS2``, ``FunctionPS11``,
  ``FunctionPS14``, ``FunctionRM_feed`` and ``FunctionRM_dairy``.
* The `2021 competition archive <https://github.com/P-N-Suganthan/2021-RW-MOP>`_
  provides the problem definitions, ``Cal_par.m`` and the embedded
  electrical tables in ``CEC2021_func.m``.
