Paper-specific benchmarks
=========================

These four modules contain 49 designs. Import the module as well as the
alias when recording an experiment. For example, ``pdo_2022.CSP`` models a
spring while ``moeosma_2023.CSP`` models side impact. In each table, D is
the length of the encoded candidate, M the objective count, G the number of
inequalities and H the number of equalities. Variable bounds are separate.

Prairie dog optimization
------------------------

The 12 ``pdo_2022`` designs follow
`Ezugwu et al. (2022) <https://doi.org/10.1007/s00521-022-07530-9>`_.
Each minimizes one objective with no equalities.

.. csv-table::
   :header: "Alias", "D", "G", "Design and candidate order"
   :widths: 12 6 6 76

   WBP, 4, 7, "Welded beam. Weld thickness and length, beam height and thickness."
   PVP, 4, 4, "Pressure vessel. Shell and head thickness, inner radius and section length."
   CSP, 3, 4, "Spring. Wire diameter, coil diameter and continuous coil count."
   SRD, 7, 11, "Reducer. Width, module, integer teeth, two shaft lengths and two diameters."
   TBTD, 2, 3, "Three-bar truss. Area of the outer pair and area of the middle bar."
   GTD, 4, 0, "Gear train. Four tooth counts truncated to integers."
   CBD, 5, 1, "Cantilever. Five successive section dimensions."
   IBD, 4, 2, "I-beam. Width, height, web thickness and flange thickness."
   TCD, 2, 6, "Tubular column. Diameter and wall thickness."
   PLD, 4, 4, "Piston lever. H, B, D and X in the paper's order."
   CBHD, 4, 6, "Corrugated bulkhead. Width, depth, length and thickness."
   RCB, 3, 2, "Reinforced concrete beam. Steel area index, integer dimension and continuous dimension."

For ``RCB`` the first variable is a zero-based catalogue index. The names
``ReinforcedConcreteBeamProblem``, ``ReinforcedConcreateBeamProblem``
and ``RCB`` resolve to the same class. The second spelling is retained
for compatibility. The tubular column's thickness residuals use the
same limits as its bounds, 0.2 and 0.8.

.. code-block:: python

   import numpy as np
   from enoppy.paper_based import pdo_2022

   beam = pdo_2022.RCB()
   candidate = [1.7, 32.9, 8.5]
   design = beam.amend_position(candidate)
   np.testing.assert_allclose(design, [6.16, 32, 8.5])
   print(beam.get_objs(design), beam.get_cons(design))
   print(beam.evaluate(candidate))

IHAOAVOA
--------

The five ``ihaoavoa_2022`` designs follow
`Xiao et al. (2022), sections 5.1–5.5 <https://doi.org/10.3934/mbe.2022512>`_.
Each has one objective and no equalities. Select the formulation before
comparing scores for similarly named designs.

.. csv-table::
   :header: "Alias", "D", "G", "Convention"

   TCSP, 3, 4, "Continuous spring. The stress residual subtracts the unit limit."
   WBP, 4, 7, "Welded beam. Stress and deflection both use E in the denominator on page 11004."
   CBP, 5, 1, "Cantilever. Weight coefficient 0.6224 and second load coefficient 27. PDO uses 0.0624 and 37."
   SRP, 7, 11, "Reducer. Fractional teeth are allowed. The second shaft length starts at 7.8."
   REBP, 10, 9, "Rolling bearing. Positive capacity is maximized. The ball count is truncated."

``REBP`` returns the positive load rating from section 5.5. To maximize
capacity with a minimizer, negate the raw capacity **before** adding a
penalty. Negating the penalized score would reward violations. The
competition case ``RC28`` uses a different first inequality and rounds
the number of balls.

.. code-block:: python

   import numpy as np
   from enoppy.paper_based import ihaoavoa_2022

   def capacity_loss(f, c):
       if not (np.isfinite(f).all() and np.isfinite(c).all()):
           return np.inf
       return -f[0] + 1e8 * np.maximum(c, 0).sum()

   p = ihaoavoa_2022.REBP(f_penalty=capacity_loss)
   x = [125, 21, 16, 0.53, 0.53, 0.45, 0.65, 0.3, 0.06, 0.7]
   assert np.all(p.get_cons(p.amend_position(x)) <= 0)
   np.testing.assert_allclose(p.evaluate(x), -77132.90026429)

MOEOSMA
-------

The ``moeosma_2023`` designs follow
`Luo et al. (2023) <https://doi.org/10.1007/s00158-023-03568-y>`_.
All eight return vectors for minimization and have no equalities.

.. csv-table::
   :header: "Alias", "D", "M", "G", "Objective order"

   SRP, 7, 2, 11, "Speed reducer weight and first-shaft stress"
   SP, 3, 2, 8, "Spring wire volume and stress"
   HTBP, 4, 2, 7, "Hydrostatic bearing power loss and flow ratio"
   VPP, 5, 2, 5, "Negative fundamental frequency and platform cost"
   CSP, 7, 3, 10, "Car side impact mass, force and mean velocity"
   WRMP, 3, 5, 7, "Five water management objectives in paper order"
   BCP, 6, 3, 9, "Transport cost per tonne, lightship mass and negative annual cargo"
   MPBPP, 10, 3, 10, "Batch plant capital cost, operating cost and production time"

``SP`` indexes a sorted wire catalogue from zero. The order and encoding
differ from ``RC30`` and ``RCM15``. Decode exactly once.

.. code-block:: python

   import numpy as np
   from enoppy.paper_based import moeosma_2023

   p = moeosma_2023.SP()
   candidate = [32.7, 1.5, 20.8]
   design = p.amend_position(candidate)
   np.testing.assert_allclose(design, [0.225, 1.5, 20])
   print(p.get_objs(design), p.get_cons(design))

For ``BCP``, the voyage and capital costs and the length-to-draft limit
use `Augusto et al. (2012), Appendix A <https://doi.org/10.1590/S0101-74382012005000014>`_.
A 5000 nautical mile trip at 14 knots takes 14.881 days. Capital cost
is 20% of the ship cost. Length divided by draft must be at most 19.
The candidate ``[190, 30, 16, 10.5, 14, 0.7]`` carries about 484687 tonnes
per year and costs 9.059 per tonne. The separate ``RCM17`` evaluator
retains the competition software's conventions. See :doc:`fsm_cmo`.

RWCO
----

Use ``rwco_2020`` for the numbering in
`Kumar et al. (2020) <https://doi.org/10.1016/j.swevo.2020.100693>`_.
These single-objective designs have short names and numbered aliases.
The last column identifies the corresponding competition model. See
:doc:`cec` for differences in bounds, variable order and equations.

.. csv-table::
   :header: "Paper", "Alias", "D", "G", "H", "Design", "CEC"

   p1, HENDC1P, 9, 0, 8, Heat exchanger 1, RC01
   p2, HENDC2P, 11, 0, 9, Heat exchanger 2, RC02
   p3, HPP, 9, 2, 4, Haverly pooling, RC05
   p4, BPSP, 38, 0, 32, Blending and separation, RC06
   p5, PINBNSP, 48, 0, 38, Nonsharp separation, RC07
   p6, OOAUP, 7, 14, 0, Alkylation, RC03
   p7, RNDP, 6, 1, 4, Reactor network, RC04
   p8, PS01P, 2, 2, 0, Process synthesis 1, RC08
   p9, PSADP, 3, 1, 1, Synthesis and design, RC09
   p10, PFSP, 3, 3, 0, Process flowsheet, RC10
   p11, TRP, 8, 4, 5, Two reactors, RC11
   p12, PS02P, 7, 9, 0, Process synthesis 2, RC12
   p13, PDP, 5, 3, 0, Process design, RC13
   p14, MPBP, 10, 13, 0, Batch plant, RC14
   p15, WMSRP, 7, 11, 0, Speed reducer, RC15
   p16, ODIRSP, 14, 15, 0, Refrigeration, RC16
   p17, CCSDP, 3, 4, 0, Spring, RC17
   p18, PVDP, 4, 4, 0, Pressure vessel, RC18
   p19, WBDP, 4, 5, 0, Welded beam, RC19
   p20, TBTDP, 2, 3, 0, Three-bar truss, RC20
   p21, MDCBDP, 5, 8, 0, Clutch brake, RC21
   p22, PGTDOP, 9, 10, 1, Planetary gear train, RC22
   p23, SCPP, 5, 8, 3, Step-cone pulley, RC23
   p24, RGP, 7, 7, 0, Robot gripper, RC24

.. code-block:: python

   from enoppy import cec
   from enoppy.paper_based import rwco_2020

   assert rwco_2020.HPP is rwco_2020.p3
   assert isinstance(cec.get_problem(2020, "RC05"), rwco_2020.HPP)
   assert rwco_2020.p11().n_dims == 8
   assert cec.get_problem(2020, "RC11").n_dims == 7
