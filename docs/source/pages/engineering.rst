Engineering benchmarks in studies since 2022
============================================

Select a study
--------------

Recent experiments often revisit the same underlying engineering model.
The years in the CEC module names identify the original suites. The
experiments below motivate 42 additional concrete classes with 60 settings.
This includes formulations of existing designs with different objectives,
bounds, decoding or constraints. Aliases, the 14 existing FSM-CMO classes
and the optional legacy wind spacing rule add no cases.

.. list-table::
   :header-rows: 1
   :widths: 23 35 42

   * - Module
     - Recent experiments
     - Coverage in this extension
   * - ``design_2020``
     - `Adaptive initialization LSHADE <https://doi.org/10.1016/j.knosys.2022.108696>`_
       (*Knowledge-Based Systems*, 2022) and
       `adaptive gradient-based repair <https://doi.org/10.1016/j.asoc.2023.111202>`_
       (*Applied Soft Computing*, 2024) evaluate 57 real-world problems.
     - 11 classes, 16 settings. RC25–33 and RC44–50 complement the
       24 designs in ``rwco_2020``.
   * - ``rwcmop_2021``
     - `MOGSK, Table 7 <https://www.mdpi.com/2227-7390/11/14/3092>`_
       (*Mathematics*, 2023) covers 50 problems.
       `The multi-objective carnivorous plant study <https://pmc.ncbi.nlm.nih.gov/articles/PMC10123755/>`_
       (*Biomimetics*, 2023) reports results through RWMOP35.
     - 16 new classes, 21 settings. Together with :doc:`fsm_cmo`
       these cover RCM01–35. RWMOP and RCM use the same numbering here.
   * - ``real_world_2011`` and ``dispatch_2011``
     - `iDE-APAMS <https://doi.org/10.1016/j.eswa.2024.125130>`_
       (*Expert Systems with Applications*, 2024) and the
       `L-SHADE and SHADE experimental survey <https://doi.org/10.1016/j.swevo.2026.102286>`_
       (*Swarm and Evolutionary Computation*, 2026) include 22 CEC 2011 cases.
     - 8 engineering classes with 9 settings and 3 dispatch classes
       with 9 settings. These cover F1–8, F10 and F11.1–9.
   * - ``truss``
     - `AdaBoost-assisted differential evolution, Figs. 9–12 <https://doi.org/10.32604/cmes.2022.020819>`_
       (*Computer Modeling in Engineering & Sciences*, 2023 issue, published
       online in 2022). Related families appear in
       `hybrid snake optimization, Sections 4.1–4.3 <https://doi.org/10.1080/0305215X.2025.2469664>`_
       (*Engineering Optimization*, online 2025).
     - 4 classes, 5 settings. Four continuous sizing tasks and a second load
       case for the planar ten-bar design. Other studies may use discrete sizes.

This page describes the original selection from the journal experiments.
See :doc:`cec` for the full index and the remaining 36 cases including
transmission pricing, hydrothermal valve effects, spaceflight, power
networks and ration design.
For solver settings, budgets and statistical comparisons consult the linked articles.

Use a benchmark
---------------

Use minimization for these benchmark scores. RC28 returns positive capacity
as explained below. Stay inside ``lb`` and ``ub``. For a solver that
handles constraints directly, decode the candidate once and inspect the raw
objectives and residuals. Pass the original candidate to ``evaluate`` to get
a penalized score. A positive residual is a violation. Equality residuals
come first, transformed to ``abs(h) - epsilon``, followed by inequalities.

.. code-block:: python

   import numpy as np
   from enoppy.paper_based import design_2020, rwcmop_2021

   spring = rwcmop_2021.RCM15()
   candidate = [10.4, 1.5, 37.6]
   x = spring.amend_position(candidate)
   np.testing.assert_allclose(x, [10, 1.5, 38])
   volume, stress = spring.get_objs(x)
   feasible = np.all(spring.get_cons(x) <= 0)
   score = spring.evaluate(candidate)

   # Keep raw objectives and constraints separate in an optimizer callback.
   problem = design_2020.RC29(f_penalty=lambda f, g: (f, g))
   objectives, residuals = problem.evaluate([25, 2, 27, 3])

The following examples run offline from a checkout with ENOPPY installed.
They exercise every new configuration, including all six inverter levels.

.. code-block:: console

   python -m examples.example_engineering_designs
   python -m examples.example_real_world
   python -m examples.example_truss

Single-objective engineering designs
------------------------------------

The `CEC 2020 report and evaluator <https://github.com/P-N-Suganthan/2020-RW-Constrained-Optimisation>`_
supply the bounds, data and equations. Use the identifiers below as constructors
in ``enoppy.paper_based.design_2020``. D is the number of variables. G and H
count inequality and equality residuals, excluding variable bounds.

.. csv-table::
   :header: "Case", "Class", "D", "G", "H", "Candidate order and objective"
   :widths: 10 24 6 6 6 48

   RC25, HydrostaticBearingProblem, 4, 7, 0, "Outer and recess radii, viscosity, flow. Minimize power loss."
   RC26, FourStageGearboxProblem, 22, 86, 0, "Four pinion/gear tooth pairs, four width codes, five horizontal and five vertical shaft indices. Minimize volume."
   RC27, TenBarFrequencyProblem, 10, 3, 0, "Member areas in m². Minimize mass in kg with minimum frequencies of 7, 15 and 20 Hz."
   RC28, RollingBearingProblem, 10, 9, 0, "Pitch and ball diameters, ball count, inner and outer curvature, two diameter ratios, clearance, offset and width factor. CEC load score."
   RC29, GasCompressorProblem, 4, 1, 0, "Four continuous compressor parameters in report order. Minimize cost."
   RC30, CatalogueSpringProblem, 3, 8, 0, "Active coils, spring diameter and wire catalogue index. Minimize volume."
   RC31, GearRatioProblem, 4, 0, 0, "Four continuous tooth counts. Minimize squared error of the first pair product divided by the last pair product against 1/6.931."
   RC32, HimmelblauProcessProblem, 5, 6, 0, "Five process settings in report order. Minimize cost under three two-sided limits."
   RC33, TopologyProblem, 30, 30, 0, "Three consecutive columns of ten relative densities. Minimize compliance."
   RC44, WindFarmProblem, 30, 105, 0, "Fifteen alternating east and north coordinates in metres. Minimize negative expected power."
   RC45–47, InverterProblem, 25, 24, 1, "Switching angles at 3, 5 and 7 levels. Minimize normalized harmonic distortion."
   RC48–50, InverterProblem, 30, 29, 1, "Switching angles at 9, 11 and 13 levels. Same objective."

* RC25 and RCM20 retain the reference offsets in gap, load and pressure.
  Equal radii give a singular flow ratio and an infinite default score.
* RC26 uses nearest integers. One-based widths select 3.175, 5.715, 8.255
  or 12.7. Shaft offsets use a 12.7 grid. Pitch tests 79 and 80 use their
  own stage's pinion count, correcting cross-stage indices in the MATLAB file.
  Coincident centres receive a stress residual of one million.
* RC28 retains the positive CEC load score and rounded ball count. For a
  physical *maximization* of load capacity, negate the raw objective in your
  solver. The packing inequality differs from ``ihaoavoa_2022``.
* RC30 and RCM15 round the coil count and the one-based wire index.
  The CEC table has 42 entries, including 0.0105 at index 25. The seventh
  residual cancels algebraically. RC31 drops the two constant zero placeholders.
* RC33 uses cubic stiffness interpolation, a clamped left edge and a corner
  load of 10,000. The evaluator reports the filtered sensitivities as G.
  A fully dense grid has compliance 2.639346497. There is no volume budget.
* RC44 uses 24 wind sectors and a 200 m minimum spacing. All 105 pairs
  are checked by default. ``WindFarmProblem(all_pairs=False)`` reproduces
  the report's 91 comparisons by omitting the last turbine from the spacing
  test. All 15 turbines still contribute to wakes and power.

Multi-objective engineering designs
-----------------------------------

The `CEC 2021 suite <https://github.com/P-N-Suganthan/2021-RW-MOP>`_
provides the reference equations. Select ``enoppy.paper_based.rwcmop_2021``.
M counts objectives. For RCM02–07, 09, 11, 14, 17–18, 25–26 and 28 see
:doc:`fsm_cmo`. Those identifiers refer to the same classes in both modules.

.. csv-table::
   :header: "Case", "Class", "D", "M", "G", "H", "Variables and outputs"
   :widths: 10 24 5 5 5 5 46

   RCM01, PressureVesselProblem, 4, 2, 2, 0, "Shell and head codes, radius and length. Cost and negative volume."
   RCM08, CarSideImpactProblem, 7, 3, 9, 0, "Seven thickness settings. Mass response, force and mean velocity."
   RCM10, TwoBarPlaneTrussProblem, 2, 2, 2, 0, "Geometry ratio and area. Weight and displacement."
   RCM12, SimplySupportedBeamProblem, 4, 2, 1, 0, "Height, width, web and flange thickness. Area and deflection."
   RCM13, ThreeObjectiveReducerProblem, 7, 3, 11, 0, "RCM06 variables. Mass and both shaft stresses."
   RCM15, SpringProblem, 3, 2, 8, 0, "RC30 variables. Volume and shear stress."
   RCM16, RoundCantileverProblem, 2, 2, 2, 0, "Diameter and length in metres. Mass and tip deflection."
   RCM19, BatchPlantProblem, 10, 3, 10, 0, "Three unit counts, three vessel volumes, two cycle times and two batch sizes. Capital, operating cost and time."
   RCM20, ThrustBearingProblem, 4, 2, 7, 0, "RC25 variables. Power loss and flow ratio."
   RCM21, TrainCrashProblem, 6, 2, 4, 0, "Six train design settings in response-surface order. Two crash responses."
   RCM22, PoolingProblem, 9, 2, 2, 4, "Haverly flows and quality in RC05 order. Two cost terms."
   RCM23, ReactorNetworkProblem, 6, 2, 1, 4, "Four concentrations and two reactor settings. Negative yield and combined size."
   RCM24, HeatExchangerProblem, 9, 3, 0, 6, "RC01 variables. Network cost and two signed heat balances."
   RCM27, ProcessFlowsheetProblem, 3, 2, 3, 0, "Two continuous variables and a switch. Operating cost and setting minus switch."
   RCM29, ProcessSynthesisProblem, 7, 2, 9, 0, "Three continuous and four binary settings. Discrete and continuous costs."
   RCM30–32, InverterProblem, 25, 2, 24, 0, "Angles for 3, 5 and 7 levels. Distortion and squared modulation error."
   RCM33–35, InverterProblem, 30, 2, 29, 0, "Angles for 9, 11 and 13 levels. Same two objectives."

The reference executable determines the following details. RCM01 uses four
variables and the rounded head code in the second cost term. RCM08 multiplies
the first two mass terms and uses nine inequalities. RCM10 uses a load of
104. RCM13 uses an output shaft limit of 1100. RCM19 has nearest-integer
bins instead of the truncation in ``moeosma_2023``. RCM24 returns three
objectives and six equalities. RCM27 and RCM29 round binary switches at 0.5.

Inverter settings
-----------------

Both suites use switching angles in degrees from 0 to 90 with a minimum
gap of 0.000001 degrees. Sorting the input is the optimizer's responsibility.
The signed switching patterns and 31 harmonics come from the CEC evaluators.

.. csv-table::
   :header: "Levels", "Single", "Multi", "Angles", "Modulation m"

   3, RC45, RCM30, 25, 0.32
   5, RC46, RCM31, 25, 0.32
   7, RC47, RCM32, 25, 0.36
   9, RC48, RCM33, 30, 0.32
   11, RC49, RCM34, 30, 0.3333
   13, RC50, RCM35, 30, 0.32

Let ``s = (levels - 1) / 2``. The single-objective model divides the
harmonic norm by ``s`` and requires the signed fundamental to equal ``s*m``.
The multi-objective model minimizes the unscaled norm and squared error
against ``m``. This changes both the scale and the feasible set.

.. code-block:: python

   import numpy as np
   from enoppy.paper_based import design_2020 as rw, rwcmop_2021 as mo

   angles = np.linspace(1, 89, 30)
   single = rw.InverterProblem(levels=11)  # equivalent to rw.RC49()
   multi = mo.RCM34()
   np.testing.assert_allclose(single.get_eq_cons(angles), [0.99367402])
   np.testing.assert_allclose(multi.evaluate(angles), [2.80306903, 5.4143427])

Signal, material and process models
-----------------------------------

The `CEC 2011 report and MATLAB package <https://github.com/P-N-Suganthan/CEC-2011--Real_World_Problems>`_
provide the equations and data for this section and the dispatch models.
Import the following classes from ``enoppy.paper_based.real_world_2011``.
Each has one objective. F8 and F9 have explicit constraints beyond the search box.

.. csv-table::
   :header: "Case", "Constructor", "D", "Candidate order and objective"
   :widths: 9 32 6 53

   F1, FMSoundProblem(), 6, "Three amplitude/frequency pairs. Sum of squared errors across 101 sound samples."
   F2, LennardJonesProblem(), 30, "Ten Cartesian triplets. Pairwise cluster energy."
   F3, CatalystBlendProblem(), 1, "Catalyst fraction. Negative scaled outlet benzene concentration."
   F4, StirredTankProblem(), 1, "Cooling flow. Integral of temperature and concentration deviations plus control cost."
   F5–6, "SiliconClusterProblem(model='B' or 'C')", 30, "Ten Cartesian triplets. Silicon bond energy."
   F7, PolyphaseRadarProblem(), 20, "Phases in radians. Maximum code correlation."
   F8, TransmissionExpansionProblem(), 7, "One-based circuit choices. Construction cost for a six-bus network."
   F9, TransmissionPricingProblem(), 126, "Six rows of 21 load allocations. Squared generator and load rate errors."
   F10, CircularAntennaProblem(), 12, "Six amplitudes then six phase shifts in degrees. Sidelobes, beam width, pointing and null response."

.. code-block:: python

   from enoppy.paper_based import real_world_2011 as rw

   fm = rw.FMSoundProblem()
   assert fm.evaluate([1, 5, -1.5, 4.8, 2, 4.9])[0] == 0
   catalyst = rw.CatalystBlendProblem()
   fractions = catalyst.outlet([0.7])
   print(fractions.sum(), catalyst.evaluate([0.7]))  # about 1 and -8.188

* F2, F5 and F6 follow Table 1's 30 coordinates. Coincident atoms yield
  infinity. F5–6 preserve the executable's cubed neighbour distance in the
  angular term. These are benchmark potentials for comparing optimizers.
* F3 uses the report's terminal point 2000 and maximizes yield by changing
  the objective sign. For constant control the seven-species equations
  are linear, so a matrix exponential gives the outlet state. F4 uses the
  integral to 0.72 in equation 18 with relative tolerance 1e-9. Its search
  box [0, 5] is the recommended initialization interval. The legacy scripts
  instead stop at 0.78 and F4 sums values at adaptive solver steps.
* F8 rounds choices up and maps zero to circuit 1. DC balance is enforced by
  solving for five angles relative to bus 1. The 29 residuals check 14 line
  capacities then at most three copies of each of the 15 candidate circuits.
* F10 evaluates the reference grid with periodic neighbours, counting
  0 and 360 degrees once. The two null arguments are 50 and 120 radians
  as given in the report. An undefined sidelobe score returns infinity.

Power dispatch and hydrothermal scheduling
------------------------------------------

Import ``enoppy.paper_based.dispatch_2011``. Minimize total fuel cost.
The data are bundled in ``_dispatch_data.py`` from the CEC generator tables.
Variable bounds enforce generator or discharge limits. ENOPPY exposes
the physical residuals separately and uses its standard penalty. Published
penalized scores can differ when a solver weights each violation differently.

.. csv-table::
   :header: "Case", "Constructor", "D", "G", "H", "Features"

   F11.1, DynamicDispatchProblem(5), 120, 230, 24, "Losses, ramps and valve effects"
   F11.2, DynamicDispatchProblem(10), 216, 414, 24, "Ramps, valve effects and one fixed unit"
   F11.3, EconomicDispatchProblem(6), 6, 24, 1, "1263 MW, losses, ramps and prohibited zones"
   F11.4, EconomicDispatchProblem(13), 13, 0, 1, "1800 MW and valve effects"
   F11.5, EconomicDispatchProblem(15), 15, 41, 1, "2630 MW, losses, ramps and prohibited zones"
   F11.6, EconomicDispatchProblem(40), 40, 0, 1, "10500 MW and valve effects"
   F11.7, EconomicDispatchProblem(140), 140, 291, 1, "49342 MW, ramps, prohibited zones and valve effects"
   F11.8, HydrothermalProblem(), 96, 336, 4, Four reservoirs and one thermal plant
   F11.9, HydrothermalProblem(prohibited_zones=True), 96, 432, 4, Additional prohibited discharge zones
   F11.10, HydrothermalProblem(valve_points=True), 96, 432, 4, Prohibited zones and thermal valve effects

Static candidates give outputs in MW in generator order. For dynamic
dispatch, concatenate 24 hourly blocks in time order. Power balances use
demand plus losses minus generation, with losses rounded to four decimals.
Inequalities list upward changes, downward changes and then any prohibited
zones. Static ramps start at the tabulated initial outputs. Dynamic ramps
compare consecutive hours. An open zone permits both endpoints.

.. code-block:: python

   from enoppy.paper_based import dispatch_2011 as power

   daily = power.DynamicDispatchProblem(units=10)
   x = (daily.lb + daily.ub) / 2
   assert x.shape == (216,)
   generation = daily.schedule(x)  # shape (24, 10)
   assert (generation[:, 9] == 55).all()
   assert daily.get_eq_cons(x)[:2].tolist() == [-488., -414.]

Hydrothermal candidates contain four discharges per hour. Reservoirs 1
and 2 feed reservoir 3 after two and three hours. Reservoir 3 feeds
reservoir 4 after four hours. ``storage(x)`` returns end-of-hour volumes.
Equalities enforce the four terminal volumes. Inequalities check storage
bounds, hydro output caps, both thermal limits and optional prohibited
discharges. Hydro power is floored at zero. The thermal plant meets the
remaining demand. The original penalty repeats the hydro limit term and
omits the thermal term. This implementation checks both.

Static truss sizing
-------------------

Use ``enoppy.paper_based.truss`` for linear elastic, pin-jointed structures.
The four area ranges and material constants follow the
`CMES study <https://www.techscience.com/CMES/v134n1/49440/html>`_.
For the second ten-bar loading and independent verification of the other
layouts see `CNNT-PSO, Tables 2, 3, 7 and 9 <https://doi.org/10.3390/math8071087>`_.
The older study uses slightly different area bounds. The checked section
vectors lie inside both sets of bounds.

.. csv-table::
   :header: "Constructor", "Areas", "Range (in²)", "G", "Loading"

   TenBarTrussProblem(case=1), 10, "0.1–33.5", 18, Two 100 kip downward loads
   TenBarTrussProblem(case=2), 10, "0.1–35", 18, Two 150 kip downward and two 50 kip upward loads
   SeventeenBarTrussProblem(), 17, "0.1–33.5", 31, 100 kip downward tip load
   TwentyFiveBarTrussProblem(), 8, "0.01–3.5", 86, Two loading conditions on a spatial tower
   SeventyTwoBarTrussProblem(), 16, "0.01–4", 160, Two loading conditions on four stories

Supply cross sections in member order for planar designs. In the 25-bar
tower the eight consecutive groups have sizes 1, 4, 4, 2, 2, 4, 4 and 4.
In the 72-bar tower use four areas per story from bottom to top for posts,
side braces, horizontal edges and floor diagonals. The monitored translations
are those of all free nodes except on the 72-bar structure, which uses
horizontal translations at the four top nodes.

``responses(x)`` returns stress in ksi and translations in inches, one row
per load case. The objective is weight in pounds. For each load case the
residuals list the more restrictive stress margin for each bar, then the
absolute translation minus its limit for each monitored coordinate.
The frequency problem RC27 uses different units, loads and mass data.

.. code-block:: python

   import numpy as np
   from enoppy.paper_based import truss

   tower = truss.TwentyFiveBarTrussProblem()
   x = np.array([0.01, 1.9870, 2.9935, 0.01, 0.01, 0.6839, 1.6769, 2.6622])
   print(tower.get_objs(x))         # about 545.161 lb
   print(tower.get_cons(x).max())   # about 1.78e-6 from rounded sections
   stress, movement = tower.responses(x)
   assert np.all(tower.get_cons(x * 1.0001) <= 0)

The printed areas have limited precision. Compare the raw weight before
applying a penalty. A small positive violation can dominate the score.
