Quick start
===========

Installation
------------

ENOPPY requires Python 3.8 or later, NumPy and SciPy. Install the published
version with ``python -m pip install enoppy``. To use the code on a development
branch before it is released, run ``python -m pip install .`` from its root.
For an editable installation with test and build tools use
``python -m pip install -r requirements.txt``. See :doc:`examples` for
the optional MEALPY installation.

.. code-block:: python

   import enoppy
   from enoppy import cec

   print(enoppy.__version__)
   assert [len(cec.problem_ids(year)) for year in (2011, 2020, 2021)] == [22, 57, 50]

Evaluate a design
-----------------

Select the module explicitly because similar problems from different
papers can use different objective functions, constraints or bounds.
See :doc:`paper_models` for paper aliases, :doc:`cec` for competition codes,
:doc:`fsm_cmo` for multi-objective designs and :doc:`photovoltaic` for
parameter estimation from measured data.

.. code-block:: python

   import numpy as np
   from enoppy.paper_based.moeosma_2023 import SpeedReducerProblem

   problem = SpeedReducerProblem()
   rng = np.random.default_rng(42)
   candidate = rng.uniform(problem.lb, problem.ub)
   design = problem.amend_position(candidate)
   objectives = problem.get_objs(design)
   residuals = problem.get_cons(design)
   score = problem.evaluate(candidate)
   np.testing.assert_allclose(score, objectives + problem.w * np.maximum(0, residuals).sum())
   assert problem.n_fe == 1

The bounds describe the optimizer's candidate vector. The decoded design
may use integer counts or actual values from a table. Pass the original
candidate to ``evaluate``, which performs its own decoding. For example,
the first variable of ``SpringProblem`` is a wire diameter index. Passing
the decoded diameter back to ``evaluate`` would interpret it as another index.
The evaluator checks shape, real values and finiteness. It does not repair
out-of-bounds inputs. Pass ``problem.bounds`` to the optimizer. Use
``problem.create_solution()`` to sample with NumPy's global generator, or a
local generator as above to isolate the seed.

Constraints and penalties
-------------------------

``get_cons`` returns the equality residuals ``abs(h) - epsilon`` followed by
the inequality residuals ``g``. All residuals must be nonpositive for a
feasible design. The default score adds ``w`` times the sum of the positive
residuals to every objective. It returns an array even for a single objective.
A nonfinite objective or constraint yields positive infinity.

A custom penalty receives the raw arrays and can return a scalar. Handle
nonfinite inputs if the problem has singular points.

.. code-block:: python

   import numpy as np
   from enoppy.paper_based.moeosma_2023 import HTBP

   def penalty(objectives, constraints):
       if not (np.isfinite(objectives).all() and np.isfinite(constraints).all()):
           return np.inf
       violations = np.maximum(0, constraints)
       return objectives.sum() + 1e5 * (violations ** 2).sum()

   problem = HTBP(f_penalty=penalty)
   x = np.array([7, 6, 6e-6, 5])
   assert np.all(problem.get_cons(x) <= 0)
   np.testing.assert_allclose(problem.evaluate(x), problem.get_objs(x).sum())
   assert np.isposinf(problem.evaluate([7, 7, 6e-6, 5]))  # equal radii

Moving from 0.1.1 to 1.0.0
--------------------------

* Remove any extra decoding step **before** calling ``evaluate``. Direct
  calls to ``get_objs`` and ``get_cons`` still take a decoded design.
* Use ``n_eq_cons`` and ``n_ineq_cons`` to allocate residual arrays. A
  missing constraint type has count zero and returns an empty vector.
  The MOEOSMA batch plant now exposes ten individual inequalities.
* Rerun comparisons that depend on the corrected models, including
  MOEOSMA bulk carriers. The CEC 2021 RCM17 variant keeps its original
  scoring conventions. Cite the chosen formulation as described in :doc:`support`.

Adding a benchmark
------------------

Derive the class from ``enoppy.engineer.Engineer`` in the relevant module
under ``enoppy/paper_based``. Define its bounds, dimensions and objective
and constraint counts. Implement ``get_objs``, ``get_eq_cons`` and
``get_ineq_cons`` for the quantities present. Each returns a 1D NumPy array.
Use ``_integer_indices`` for truncating discrete counts or override
``amend_position`` for other encodings. The FSM-CMO cases use nearest-integer
bins. Register the optional penalty with ``check_penalty_func``.

The catalogue test discovers new problem classes automatically. Add a
numerical regression test from the relevant paper and record any differences
between its equations and reference implementation in ``CORRECTIONS.md``.
