ENOPPY
======

Engineering Optimization Problems in Python provides 124 benchmark classes
for comparing optimizers on engineering designs. The CEC catalogue has 129
configurations across three competitions. A single class can represent
several configurations.

**Version** |release| · **Python** 3.8 and later · **Dependencies** NumPy and SciPy

.. code-block:: python

   from enoppy import cec

   p = cec.get_problem(2021, "RCM50")
   x = (p.lb + p.ub) / 2
   print(p.get_objs(x))      # cost and emissions
   print(p.get_eq_cons(x))   # signed power imbalance in MW

* Start with :doc:`pages/quick_start` to install the library and evaluate a design.
* Select a :doc:`competition case <pages/cec>` or
  :doc:`paper-specific formulation <pages/paper_models>` before comparing results.
* See :doc:`pages/examples` for runnable optimization and validation scripts.
* Use :doc:`pages/support` for source references, citation and issue reporting.

.. toctree::
   :maxdepth: 2
   :caption: Getting started

   pages/quick_start
   pages/examples

.. toctree::
   :maxdepth: 2
   :caption: Benchmark guides

   pages/cec
   pages/paper_models
   pages/engineering
   pages/fsm_cmo
   pages/photovoltaic

.. toctree::
   :maxdepth: 2
   :caption: Reference

   pages/enoppy
   pages/support

Indices
-------

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
