Runnable examples
=================

Use a repository checkout or the unpacked source distribution. From its
root run ``python -m pip install .``. The examples directory ships in the
source archive. In a wheel-only installation, use the inline examples in
the guides or download the matching source archive.

The first eleven scripts need only the core dependencies. All datasets
are local. For the last script install ``python -m pip install ".[examples]"``.
Run each script as a module, for example ``python -m examples.example_cec``.
Importing an example leaves the optimizer idle.

.. list-table::
   :header-rows: 1
   :widths: 37 63

   * - Module under ``examples``
     - What to check
   * - ``example_engineering_paper``
     - Compare two reducer designs, decode tooth counts and calculate annual cargo.
   * - ``example_with_scipy``
     - Minimize spring weight with SLSQP and check the signs of four inequalities.
   * - ``example_cec``
     - Visit all 129 identifiers and compare one discharge schedule under three hydrothermal models.
   * - ``example_engineering_designs``
     - Decode mixed variables, compare beam trade-offs and evaluate inverter angles.
   * - ``example_real_world``
     - Optimize the catalyst fraction and inspect dispatch and reservoir schedules.
   * - ``example_trajectories``
     - Reproduce two ESA solutions and inspect the cost of each maneuver.
   * - ``example_power_systems``
     - Balance transfers, inspect current mismatches and solve a nonlinear power balance.
   * - ``example_rations``
     - Check paired feed limits and solve three dairy linear programs.
   * - ``example_fsm_cmo``
     - Evaluate 14 feasible candidates and select non-dominated brake designs.
   * - ``example_photovoltaic``
     - Fit a single diode to five curves and compare three circuit models.
   * - ``example_truss``
     - Compare uniform sections to a published tower design and check rounding errors.
   * - ``example_with_mealpy``
     - Run a seeded slime mould optimizer and verify its weighted score.

SciPy with explicit constraints
-------------------------------

`SciPy's minimize interface <https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.minimize.html>`_
expects nonnegative inequality residuals. Pass ``-p.get_ineq_cons(design)``.
For an exact equality use ``p.get_eq_cons(design)`` directly. A solver
working with the benchmark's tolerance band can instead use ``-p.get_cons(design)``
as inequalities. Supplying the raw objective avoids applying a second penalty.

.. literalinclude:: ../../../examples/example_with_scipy.py
   :language: python

The spring starts at weight 0.018. A typical optimized value is 0.01266523.
The residuals can differ from zero by a few units of numerical precision.
The example checks them separately from the reported raw weight.

MEALPY with a weighted score
----------------------------

`MEALPY's objective weights <https://mealpy.readthedocs.io/en/latest/pages/general/advance_guide.html>`_
combine the two scores returned by ``evaluate``. The default penalty enters
the weighted score once because the weights sum to one. The example uses
equal weights on the original scales. For a sample of non-dominated designs
see :doc:`fsm_cmo`. Record the random seed and dependency versions alongside
any reported score.

.. literalinclude:: ../../../examples/example_with_mealpy.py
   :language: python
