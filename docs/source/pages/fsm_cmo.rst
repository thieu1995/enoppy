Multi-objective engineering designs
===================================

Li, Liu and Su, `A multi-stage evolutionary algorithm based on finite state
machine theory for constrained multi-objective optimization problem
<https://doi.org/10.1016/j.swevo.2025.102222>`_ (*Swarm and Evolutionary
Computation* 100, 2026), compared algorithms on 14 designs in Tables 19–20.
ENOPPY implements the benchmark problems. Use the original paper for
the FSM-CMO optimization algorithm and its hypervolume experiments.

Select a problem
----------------

Use the short RCM identifiers from the
`Kumar et al. RWCMOP suite <https://github.com/P-N-Suganthan/2021-RW-MOP>`_
or their equivalent class names. Each row gives the candidate vector in
order. M is the number of objectives. G and H count inequality and equality
constraints. Minimize every component, including negative objectives.

.. list-table::
   :header-rows: 1
   :widths: 10 30 39 7 7 7

   * - ID
     - Class
     - Variables in order
     - M
     - G
     - H
   * - RCM02
     - VibratingPlatformProblem
     - d1, d2, d3, width, length
     - 2
     - 5
     - 0
   * - RCM03
     - TwoBarTrussProblem
     - Left area, right area, height
     - 2
     - 3
     - 0
   * - RCM04
     - WeldedBeamProblem
     - Weld thickness, weld length, beam depth, beam width
     - 2
     - 4
     - 0
   * - RCM05
     - DiscBrakeProblem
     - Inner radius, outer radius, force, friction surfaces
     - 2
     - 4
     - 0
   * - RCM06
     - SpeedReducerProblem
     - Width, module, teeth, two lengths, two diameters
     - 2
     - 11
     - 0
   * - RCM07
     - GearTrainProblem
     - Four gear tooth counts
     - 2
     - 1
     - 0
   * - RCM09
     - FourBarPlaneTrussProblem
     - Four cross-sectional areas
     - 2
     - 0
     - 0
   * - RCM11
     - WaterResourceManagementProblem
     - Three treatment variables x1, x2, x3
     - 5
     - 7
     - 0
   * - RCM14
     - MultipleDiskClutchBrakeProblem
     - Inner radius, outer radius, thickness, force, friction surfaces
     - 2
     - 8
     - 0
   * - RCM17
     - BulkCarrierProblem
     - Length, beam, depth, draft, speed, block coefficient
     - 3
     - 9
     - 0
   * - RCM18
     - FrontRailProblem
     - Height, width, thickness
     - 2
     - 3
     - 0
   * - RCM25
     - ProcessSynthesisProblem
     - Flow, binary switch
     - 2
     - 2
     - 0
   * - RCM26
     - ProcessSynthesisAndDesignProblem
     - Two continuous variables, binary switch
     - 2
     - 1
     - 1
   * - RCM28
     - TwoReactorProblem
     - Two feeds, two volumes, two switches, total feed
     - 2
     - 4
     - 4

Check a candidate
-----------------

``problem.bounds`` supplies search intervals in the same order as the table.
``evaluate`` decodes once and applies the penalty. For a solver that handles
constraints directly, decode the vector with ``amend_position`` and give the
solver the raw objectives and residuals. Use ``get_eq_cons`` for signed
equalities. In ``get_cons``, equality residuals become ``abs(h) - 1e-4``
and precede inequalities. A feasible candidate has no positive residuals.

.. code-block:: python

   import numpy as np
   from enoppy.paper_based import fsm_cmo_2026 as fsm

   brake = fsm.RCM05()
   candidate = [60, 90, 1500, 12]
   design = brake.amend_position(candidate)
   print(brake.bounds)
   assert np.all(brake.get_cons(design) <= 0)
   mass, time = brake.get_objs(design)
   np.testing.assert_allclose([mass, time], [2.4255, 4.78557505])
   np.testing.assert_allclose(brake.evaluate(candidate), [mass, time])

   reactor = fsm.TwoReactorProblem()
   feed = 10 / (0.9 * (1 - np.exp(-2)))
   x = [feed, 0, 4, 0, 0.9, 0.1, feed]
   physical = reactor.amend_position(x)
   assert physical[4:6].tolist() == [1, 0]
   assert np.all(reactor.get_cons(physical) <= 0)
   print(reactor.evaluate(x))  # cost and total feed

Reproducibility and overlap
---------------------------

The numerical definitions follow ``Cal_par.m`` and ``CEC2021_func.m`` in the
`RWCMOP archive <https://github.com/P-N-Suganthan/2021-RW-MOP/blob/main/CEC2021-RWCMOP.zip>`_.
Table 19 identifies the cases and dimensions. For the numerical objectives,
use the reference equations and variable order above. For example, RCM14
minimizes stopping time alongside mass. The following details matter when
comparing results across implementations.

* RCM03, RCM05, RCM09 and RCM18 add two distinct trusses, a disc brake
  and a front rail. RCM09 has only box bounds. RCM05 rejects an outer
  radius at or below the inner radius with positive infinity. RCM18
  searches widths from 56 to 68 but the feasible interval is 58 to 66.
* RCM04, RCM07, RCM14, RCM25, RCM26 and RCM28 add second objectives to
  families with single-objective versions in ``pdo_2022`` or ``rwco_2020``.
  RCM04 uses the executable's sum under the buckling radical. RCM14 uses
  continuous variables. RCM28 uses the seven-variable executable with four
  balances, including total feed, and a 1e-6 allowance in its first inequality.
* Use ``amend_position`` for RCM06, RCM07, RCM25, RCM26 and RCM28.
  The half-unit search bins round to the nearest integer, with ties rounded
  up. RCM07 follows the report's integer domain of 12 to 60 teeth. The
  unmodified MATLAB objective also accepts fractional tooth counts.
* RCM02, RCM06, RCM11 and RCM17 have counterparts in ``moeosma_2023``.
  RCM02 uses the executable's material order, linear final rigidity term
  and frequency scale. RCM06 uses the shaft stress limit 1300. RCM11
  uses 305700 in objective three and +4051.02 in constraint three.
  RCM17 uses the executable's speed-independent Froude expression,
  beam exponent 0.6 and sea days proportional to speed. The MOEOSMA
  ship in :doc:`paper_models` divides by speed and uses a beam exponent
  of 0.7. Both use a capital cost multiplier of 0.26.

.. warning::

   These are numerical benchmarks. In particular, RCM17's published
   software can produce negative annual cargo even when all nine
   constraints pass. A positive third objective indicates this condition.
   The example preserves this result for reproducibility. Check additional
   physical requirements before interpreting these scores as designs.

We also checked the engineering experiments in
`Liang and Wang (2024) <https://doi.org/10.1016/j.eswa.2024.123958>`_
(*Expert Systems with Applications*). The pressure vessel, three-bar truss,
spring and welded beam already have single-objective implementations in
``pdo_2022``. Compare coefficients and bounds before reproducing a specific
study. These four families were excluded from the count of new classes.

Run the full example
--------------------

From a checkout, run ``python -m examples.example_fsm_cmo``. It evaluates
a feasible candidate for each row and finds the non-dominated mass/time
pairs among 500 sampled brake designs. The reported front describes that
sample only.

.. literalinclude:: ../../../examples/example_fsm_cmo.py
   :language: python
