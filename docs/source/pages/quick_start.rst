Quick start
===========

Installation
------------

Install the current PyPI release with ``python -m pip install enoppy``.
For a development checkout, run ``python -m pip install -r requirements.txt``
in the repository root. The MEALPY example requires the optional
``python -m pip install ".[examples]"`` extra.

Evaluate a design
-----------------

Select the module explicitly because similar problems from different
papers can use different objective functions, constraints or bounds.
See :doc:`fsm_cmo` for multi-objective designs and :doc:`photovoltaic`
for parameter estimation from measured data.

.. code-block:: python

   from enoppy.paper_based.moeosma_2023 import SpeedReducerProblem

   problem = SpeedReducerProblem()
   candidate = problem.create_solution()
   design = problem.amend_position(candidate)
   print(problem.get_objs(design))
   print(problem.get_cons(design))
   print(problem.evaluate(candidate))

The bounds describe the optimizer's candidate vector. The decoded design
may use integer counts or actual values from a table. Pass the original
candidate to ``evaluate``, which performs its own decoding. For example,
the first variable of ``SpringProblem`` is a wire diameter index. Passing
the decoded diameter back to ``evaluate`` would interpret it as another index.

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
   print(problem.evaluate([7, 6, 6e-6, 5]))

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
