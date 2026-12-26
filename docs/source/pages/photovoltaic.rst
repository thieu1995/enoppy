Photovoltaic parameter estimation
=================================

Fit a photovoltaic cell or module by minimizing current error in amperes.
ENOPPY includes 110 voltage/current pairs across five devices. The data
ship with the package and require no network access.

.. code-block:: python

   import numpy as np
   from enoppy.paper_based import pv_2024 as pv

   cell = pv.SingleDiodeProblem(device="RTC")
   x = [0.760787966, 3.10684373e-7, 0.036546949, 52.8897872, 1.477267714]
   print(cell.bounds)
   rmse = cell.evaluate(x)[0]
   np.testing.assert_allclose(rmse, 7.730063e-4, rtol=1e-7)
   predicted = cell.predict_current(x)
   print(np.column_stack((cell.voltage, cell.current, predicted))[:3])

   module = pv.DDM(device="PWP", metric="residual")
   print(module.evaluate([1.03, 1e-6, 2e-6, 0.035, 20, 1.3, 1.7]))

Choose a model and a device
---------------------------

Each class accepts an optional ``f_penalty`` callback and the keyword
arguments ``device`` (default ``"RTC"``) and ``metric`` (default ``"current"``).
Each has one objective and box bounds only. The three vectors use this order.

* ``SingleDiodeProblem`` or ``SDM`` takes ``[Iph, Is1, Rs, Rsh, n1]``.
* ``DoubleDiodeProblem`` or ``DDM`` takes ``[Iph, Is1, Is2, Rs, Rsh, n1, n2]``.
* ``TripleDiodeProblem`` or ``TDM`` takes
  ``[Iph, Is1, Is2, Is3, Rs, Rsh, n1, n2, n3]``.

Photocurrent ``Iph`` lies between 90% and 110% of nominal short-circuit
current ``Isc``. Saturation currents ``Is`` range from 1e-9 to 1e-5 A.
Per-cell series and shunt resistances ``Rs`` and ``Rsh`` range from 0 to
0.5 and 0 to 500 ohms respectively. Ideality factors ``n1``, ``n2`` and
``n3`` start at 1, 1.2 and 1.4 and have an upper bound of 2. A zero shunt
resistance is a singular endpoint and receives positive infinity.

.. csv-table::
   :header: "Device key", "Device", "Cells in series", "Temperature (°C)", "Isc (A)", "Samples"

   RTC, RTC France, 1, 33, 0.7605, 26
   PWP, Photowatt PWP201, 36, 45, 1.0317, 25
   STM, Schutten STM6-40/36, 36, 51, 1.663, 20
   STP, Schutten STP6-120/36, 36, 55, 7.48, 24
   KC200GT, Kyocera KC200GT, 54, 25, 8.21, 15

Choose an error metric
----------------------

With measured module voltage :math:`V`, series cell count :math:`N_s`
and thermal voltage :math:`V_T=kT/q` at absolute temperature :math:`T`,
the per-cell junction voltage and current balance are

.. math::

   u(I) &= V/N_s + I R_s, \\
   F(I) &= I_{ph} - I - u(I)/R_{sh}
           - \sum_j I_{sj} \left(\exp\left(\frac{u(I)}{n_j V_T}\right)-1\right).

* ``metric="current"`` solves :math:`F(I)=0` at each measured voltage
  and returns the RMS difference between predicted and measured current.
  ``predict_current(x)`` returns the predictions in measurement order.
  The Newton solver uses the analytic derivative, a relative step tolerance
  of 1e-12 with a unit offset and a 32-step limit. Failure returns positive
  infinity. For zero series resistance the equation is explicit.
* ``metric="residual"`` substitutes measured current into :math:`F` and
  returns its RMS value. This faster criterion can rank designs differently.
  Report the metric when comparing algorithms.

Papers and measurement provenance
---------------------------------

* `Abdel-Basset et al. (2024) <https://doi.org/10.1016/j.eswa.2024.124777>`_,
  *Expert Systems with Applications* 255, 124777, Sections 2–4.
  The default metric follows equation 9. Table 2 supplies the box bounds.
  The study evaluates SDM, DDM and TDM on RTC, PWP, STM and KC200GT.
* `Ren, Song and Meng (2024) <https://doi.org/10.1016/j.swevo.2024.101689>`_,
  *Swarm and Evolutionary Computation*, 101689. The DIODE experiments
  include three RTC models and the PWP, STP and STM modules.
* `Ramos-Frutos et al. (2025) <https://doi.org/10.1016/j.knosys.2024.112949>`_,
  *Knowledge-Based Systems* 310, 112949. The R-EDA experiments also
  include all three diode families. ENOPPY shares these classes across
  papers and uses the ESWA bounds throughout. The 15 possible combinations
  include additional cases beyond those evaluated by any single study.

The voltage and current arrays were selected and reformatted from
`Supplementary Table S1 <https://doi.org/10.3389/fenrg.2022.1028816.s001>`_,
Hossam Hassan Ali, Ahmed Fathy, Mujahed Al-Dhaifallah, Almoataz Y. Abdelaziz
and Mohamed Ebeed (2022), *An efficient capuchin search algorithm for
extracting the parameters of different PV cells/modules*.
The measurements retain their `CC BY 4.0 <https://creativecommons.org/licenses/by/4.0/>`_
license. Temperatures and series counts refer to the measurement conditions.

Reproduce an example fit
------------------------

Run ``python -m examples.example_photovoltaic`` from a checkout. The script
fits the single-diode model using SciPy and evaluates trial double- and
triple-diode parameters. It scales the saturation current in microamperes
during fitting and converts back to amperes before calling ENOPPY.

.. csv-table:: Single-diode RMSE in amperes
   :header: "Device", "Example least-squares fit", "ESWA Tables 4–7, SWO best"

   RTC, 0.0007730063, 0.0007730063
   PWP, 0.002052961, 0.002039992
   STM, 0.001889272, 0.001721922
   KC200GT, 0.000450145, 0.02821069
   STP, 0.01425106, Outside this study

The RTC fit reproduces the reported value to the displayed precision.
The other rows use independently sourced samples and a different optimizer.
Their errors differ from those in the paper. These comparisons cannot
establish an algorithm ranking. For all five devices the tests also check
predicted currents against scalar root finding at each measured voltage.

.. literalinclude:: ../../../examples/example_photovoltaic.py
   :language: python
