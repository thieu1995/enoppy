References and support
======================

Citing an experiment
--------------------

Cite `ENOPPY on Zenodo <https://doi.org/10.5281/zenodo.7953206>`_ and the
originating benchmark. Include the package version or commit, case identifier,
variant settings, raw objectives, constraint tolerance and penalty. For measured
curves, include the device and error metric. Cite the optimizer separately
when you use one, for example
`MEALPY <https://doi.org/10.1016/j.sysarc.2023.102871>`_.

.. code-block:: bibtex

   @software{enoppy,
     author = {Nguyen Van Thieu},
     title = {ENOPPY: A Python Library for Engineering Optimization Problems},
     year = {2023},
     publisher = {Zenodo},
     doi = {10.5281/zenodo.7953206},
     url = {https://github.com/thieu1995/enoppy}
   }

Benchmark sources
-----------------

* **CEC 2011** — `real-world optimization archive <https://github.com/P-N-Suganthan/CEC-2011--Real_World_Problems>`_.
  The :doc:`cec` guide also links the ESA trajectory tables.
* **CEC 2020 and RWCO** — `Kumar et al. (2020) <https://doi.org/10.1016/j.swevo.2020.100693>`_
  and the `competition report and evaluator <https://github.com/P-N-Suganthan/2020-RW-Constrained-Optimisation>`_.
* **CEC 2021 and RWCMOP** — `Kumar et al. (2021) <https://doi.org/10.1016/j.swevo.2021.100961>`_
  and the `competition archive <https://github.com/P-N-Suganthan/2021-RW-MOP>`_.
* **PDO, IHAOAVOA and MOEOSMA** — `Ezugwu et al. (2022) <https://doi.org/10.1007/s00521-022-07530-9>`_,
  `Xiao et al. (2022) <https://doi.org/10.3934/mbe.2022512>`_ and
  `Luo et al. (2023) <https://doi.org/10.1007/s00158-023-03568-y>`_.
  See :doc:`paper_models` for case names and conventions.
* **Static trusses** — `CMES truss sizing study <https://doi.org/10.32604/cmes.2022.020819>`_
  and `CNNT-PSO reference sections <https://doi.org/10.3390/math8071087>`_.
  See :doc:`engineering` for loads and units.
* **FSM-CMO** — `Li et al. (2026), Table 19 <https://doi.org/10.1016/j.swevo.2025.102222>`_.
  See :doc:`fsm_cmo` for the crosswalk to the competition models.
* **Photovoltaics** — `Abdel-Basset et al. (2024) <https://doi.org/10.1016/j.eswa.2024.124777>`_
  and `Ali et al., Supplementary Table S1 <https://doi.org/10.3389/fenrg.2022.1028816.s001>`_.
  The 110 measurement pairs are adapted under
  `CC BY 4.0 <https://creativecommons.org/licenses/by/4.0/>`_. See :doc:`photovoltaic`.

Reporting a discrepancy
-----------------------

Open a `GitHub issue <https://github.com/thieu1995/enoppy/issues>`_ with a
minimal example. Include the encoded input, the decoded design, the
observed raw objectives and residuals, the expected numbers and the
relevant equation or source table. For research questions contact
nguyenthieu2102@gmail.com or join the
`Telegram community <https://t.me/+fRVCJGuGJg1mNDg1>`_.

* `Source code <https://github.com/thieu1995/enoppy>`_
* `Published versions <https://pypi.org/project/enoppy/>`_
* `Release notes <https://github.com/thieu1995/enoppy/blob/main/ChangeLog.md>`_
* `Benchmark corrections <https://github.com/thieu1995/enoppy/blob/main/CORRECTIONS.md>`_
* `GNU General Public License version 3 <https://www.gnu.org/licenses/gpl-3.0.html>`_
