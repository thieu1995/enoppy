<p align="center"><img src="https://raw.githubusercontent.com/thieu1995/enoppy/main/.github/img/logo.png" alt="ENOPPY" title="ENOPPY"/></p>

---

[![GitHub release](https://img.shields.io/github/v/release/thieu1995/enoppy.svg)](https://github.com/thieu1995/enoppy/releases)
![PyPI - Python Version](https://img.shields.io/pypi/pyversions/enoppy.svg)
[![Tests & Publishes to PyPI](https://github.com/thieu1995/enoppy/actions/workflows/publish-package.yaml/badge.svg)](https://github.com/thieu1995/enoppy/actions/workflows/publish-package.yaml)
[![Documentation Status](https://readthedocs.org/projects/enoppy/badge/?version=latest)](https://enoppy.readthedocs.io/en/latest/?badge=latest)
[![Chat](https://img.shields.io/badge/Chat-on%20Telegram-blue)](https://t.me/+fRVCJGuGJg1mNDg1)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.7953206.svg)](https://doi.org/10.5281/zenodo.7953206)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)

# ENOPPY

ENOPPY (Engineering Optimization Problems in Python) provides 124 benchmark
classes for comparing optimization algorithms. Related papers sometimes use
different formulations of the same design. Start with the [quick start and
migration guide](docs/source/pages/quick_start.rst), the
[CEC case index](docs/source/pages/cec.rst) or the
[paper-specific catalogue](docs/source/pages/paper_models.rst).

| Module in `enoppy.paper_based` | Classes | Examples |
| --- | ---: | --- |
| `truss` | 4 | Static 10-, 17-, 25- and 72-bar sizing |
| `real_world_2011` | 9 | Radar, antennas, silicon clusters, reactor control, transmission pricing |
| `dispatch_2011` | 3 | Economic dispatch, daily generation and reservoir scheduling |
| `trajectory_2011` | 2 | Messenger Full and Cassini 2 interplanetary trajectories |
| `design_2020` | 16 | Process design, gearbox, structural topology, wind farm, inverters, cattle feed |
| `power_systems` | 8 | Phase balancing, generators, AC power flow, microgrids, environmental dispatch |
| `rwcmop_2021` | 16 | Train crash, process design, beam trade-offs and inverters |
| `fsm_cmo_2026` | 14 | Two-bar truss, disc brake, front rail, two reactors |
| `pv_2024` | 3 | Single-, double- and triple-diode models on five measured curves |
| `ihaoavoa_2022` | 5 | Cantilever beam, speed reducer, rolling bearing |
| `moeosma_2023` | 8 | Multi-objective spring, bulk carrier, batch plant |
| `pdo_2022` | 12 | Welded beam, pressure vessel, gear train |
| `rwco_2020` | 24 | Heat exchanger, planetary gear, robot gripper |

ENOPPY is licensed under GPLv3 and requires Python 3.8 or later, NumPy and SciPy.

## Installation

Install the [published release](https://pypi.org/project/enoppy/) with
`python -m pip install enoppy`. For a checkout of this branch, run
`python -m pip install .` from the repository root. The examples on this branch use the 1.0.0 API.
Use the checkout installation until that version is published.

## Evaluate a candidate

```python
import numpy as np
from enoppy.paper_based.moeosma_2023 import SpeedReducerProblem

problem = SpeedReducerProblem()
candidate = np.random.default_rng(42).uniform(problem.lb, problem.ub)
design = problem.amend_position(candidate)
print("Design", design)
print("Objectives", problem.get_objs(design))
print("Constraint residuals", problem.get_cons(design))
print("Penalized objectives", problem.evaluate(candidate))
```

`create_solution()` samples within the bounds. For a discrete problem,
`amend_position()` converts the candidate to physical variables. For example,
the spring class maps an index to a wire diameter. Pass the original candidate
to `evaluate()` so it decodes exactly once.

`get_cons()` places equality residuals `abs(h) - epsilon` before inequality
residuals `g`. A feasible design has no positive residuals. The default score
adds `w * sum(max(0, residual))` to each objective and returns a NumPy array.
Undefined objectives or constraints give a score of positive infinity.
The input must be a finite, real vector. Keep it within the encoded bounds.
To maximize the IHAOAVOA bearing capacity, negate the raw capacity before
adding a penalty. The [bearing example](docs/source/pages/paper_models.rst)
shows how to implement this callback.

## CEC engineering suites

The [CEC guide](docs/source/pages/cec.rst) covers **129 cases** across
[2011](https://github.com/P-N-Suganthan/CEC-2011--Real_World_Problems) (22),
[2020](https://github.com/P-N-Suganthan/2020-RW-Constrained-Optimisation) (57)
and [2021](https://github.com/P-N-Suganthan/2021-RW-MOP) (50). A class can
represent several cases. The package includes all input tables for offline use.

```python
from enoppy import cec

print(cec.problem_ids(2011))  # F11.1 and F11.10 are distinct strings
mission = cec.get_problem(2011, "F12")
print(mission.delta_v((mission.lb + mission.ub) / 2))  # km/s per maneuver

dispatch = cec.get_problem(2021, "RCM50")
x = (dispatch.lb + dispatch.ub) / 2
print(dispatch.get_objs(x))     # fuel cost and emissions
print(dispatch.get_eq_cons(x))  # signed MW balance including losses
```

Use the case codes for competition numbering. Earlier paper aliases such
as `rwco_2020.p3` keep their original meaning. See the guide for the
variable encodings and differences from the reference evaluators.

## Engineering benchmarks in studies from 2022 onward

The [engineering guide](docs/source/pages/engineering.rst) maps the journal
experiments to **42 additional classes and 60 configurations**. The module
year identifies the benchmark suite. The table counts a class only once,
even when several papers use it. For example, `rwcmop_2021` reuses 14
FSM-CMO classes and selects six inverter settings through one class.

```python
from enoppy.paper_based import dispatch_2011, rwcmop_2021, truss

beam = rwcmop_2021.RCM16()
mass, tip_deflection = beam.evaluate([0.04, 0.4])

tower = truss.TwentyFiveBarTrussProblem()
stress, movement = tower.responses(tower.ub)

daily = dispatch_2011.DynamicDispatchProblem(units=10)
assert daily.n_dims == 216
assert daily.schedule(daily.lb).shape == (24, 10)
```

The [FSM-CMO guide](docs/source/pages/fsm_cmo.rst) maps all 14 cases from
[Li et al., Table 19](https://doi.org/10.1016/j.swevo.2025.102222) to classes.
The [photovoltaic guide](docs/source/pages/photovoltaic.rst) covers measured
data, parameter units, publications and comparisons with reported RMSEs.

```python
import numpy as np
from enoppy.paper_based import fsm_cmo_2026 as fsm, pv_2024 as pv

brake = fsm.DiscBrakeProblem()
np.testing.assert_allclose(brake.evaluate([60, 90, 1500, 12]), [2.4255, 4.78557505])

cell = pv.SDM(device="RTC")
x = [0.760787966, 3.10684373e-7, 0.036546949, 52.8897872, 1.477267714]
np.testing.assert_allclose(cell.evaluate(x), [0.0007730063], rtol=1e-7)
```

The 110 voltage/current pairs are adapted from [Ali et al., Supplementary
Table S1](https://doi.org/10.3389/fenrg.2022.1028816.s001) under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Runnable examples

The [example guide](docs/source/pages/examples.rst) covers all twelve
scripts, including constraints with SciPy and weighted scores with MEALPY.
From an installed checkout or unpacked source archive, run any of the
following offline examples.

```sh
python -m examples.example_engineering_paper
python -m examples.example_with_scipy
python -m examples.example_fsm_cmo
python -m examples.example_photovoltaic
python -m examples.example_engineering_designs
python -m examples.example_real_world
python -m examples.example_truss
python -m examples.example_cec
python -m examples.example_trajectories
python -m examples.example_power_systems
python -m examples.example_rations
```

For the optional seeded MEALPY search, install the examples extra.

```sh
python -m pip install ".[examples]"
python -m examples.example_with_mealpy
```

## Use a custom penalty

A penalty function takes the objective and constraint arrays. It can return
a scalar for a single-objective optimizer.

```python
import numpy as np
from enoppy.paper_based.moeosma_2023 import HTBP

def penalty(objectives, constraints):
    if not (np.isfinite(objectives).all() and np.isfinite(constraints).all()):
        return np.inf
    violations = np.maximum(0, constraints)
    return objectives.sum() + 1e5 * (violations ** 2).sum()

problem = HTBP(f_penalty=penalty)
print(problem.evaluate([7, 6, 6e-6, 5]))
```

## Development

```sh
python -m pip install -r requirements.txt
python -m pytest -W error tests
python -m flake8 enoppy tests examples setup.py
python -m build
python -m twine check --strict dist/*
python -m pip install -r docs/requirements.txt
python -m sphinx -W -b html docs/source docs/_build/html
```

`enoppy.engineer.Engineer` validates and decodes each candidate, evaluates
the objectives and constraints, and calls the penalty function. Problem
classes provide the formulas and bounds. The catalogue tests discover each
class once, including classes with short aliases. Add numerical reference
cases under `tests/paper_based` when changing a formula. Tests also run
each Python code block in the README and guides independently.

See [benchmark corrections](CORRECTIONS.md) for the numerical changes in
1.0.0 and [the changelog](ChangeLog.md) for compatibility notes.

## Support

* [Source code](https://github.com/thieu1995/enoppy) and [release notes](ChangeLog.md)
* [Documentation](https://enoppy.readthedocs.io/) and [PyPI releases](https://pypi.org/project/enoppy/)
* [Report a discrepancy](https://github.com/thieu1995/enoppy/issues) with your input vector and the expected and observed results
* [Telegram community](https://t.me/+fRVCJGuGJg1mNDg1)

* Related projects in optimization and machine learning
	* https://github.com/thieu1995/mealpy
	* https://github.com/thieu1995/permetrics
    * https://github.com/thieu1995/opfunu
    * https://github.com/thieu1995/metaheuristics
    * https://github.com/thieu1995/MetaCluster
    * https://github.com/thieu1995/pfevaluator
    * https://github.com/thieu1995/IntelELM
    * https://github.com/thieu1995/MetaPerceptron
    * https://github.com/thieu1995/GrafoRVFL
    * https://github.com/thieu1995/reflame
    * https://github.com/aiir-team

## Citation

Cite ENOPPY and the source of the chosen benchmark. Record the version or
commit, variable encoding, constraint handling and solver settings. Cite
MEALPY when you use it to run the search.

```bibtex
@software{enoppy,
  author       = {Nguyen Van Thieu},
  title        = {ENOPPY: A Python Library for Engineering Optimization Problems},
  year         = 2023,
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.7953206},
  url          = {https://github.com/thieu1995/enoppy}
}

@article{van2023mealpy,
  title={MEALPY: An open-source library for latest meta-heuristic algorithms in Python},
  author={Van Thieu, Nguyen and Mirjalili, Seyedali},
  journal={Journal of Systems Architecture},
  year={2023},
  publisher={Elsevier},
  doi={10.1016/j.sysarc.2023.102871}
}
```


## References

The [source and citation guide](docs/source/pages/support.rst) links the
competition archives, equations and measurement tables. The paper modules
use the following benchmark studies.

| Module | Study |
| --- | --- |
| `ihaoavoa_2022` | [Xiao et al. (2022), IHAOAVOA, sections 5.1–5.5](https://doi.org/10.3934/mbe.2022512) |
| `moeosma_2023` | [Luo et al. (2023), multi-objective equilibrium optimizer slime mould algorithm](https://doi.org/10.1007/s00158-023-03568-y) |
| `pdo_2022` | [Ezugwu et al. (2022), Prairie Dog Optimization Algorithm](https://doi.org/10.1007/s00521-022-07530-9) |
| `rwco_2020`, `design_2020` | [Kumar et al. (2020), constrained real-world problems](https://doi.org/10.1016/j.swevo.2020.100693) |
| `rwcmop_2021` | [Kumar et al. (2021), constrained multi-objective problems](https://doi.org/10.1016/j.swevo.2021.100961) |
| `power_systems` | [CEC 2020 network tables](https://github.com/P-N-Suganthan/2020-RW-Constrained-Optimisation) and [CEC 2021 evaluator](https://github.com/P-N-Suganthan/2021-RW-MOP) |
| `real_world_2011`, `dispatch_2011`, `trajectory_2011` | [CEC 2011 competition archive](https://github.com/P-N-Suganthan/CEC-2011--Real_World_Problems) |
| `truss` | [CMES truss sizing study](https://doi.org/10.32604/cmes.2022.020819) and [CNNT-PSO reference designs](https://doi.org/10.3390/math8071087) |
| `fsm_cmo_2026` | [Li et al. (2026), Table 19](https://doi.org/10.1016/j.swevo.2025.102222) |
| `pv_2024` | [Abdel-Basset et al. (2024), Table 2 and equation 9](https://doi.org/10.1016/j.eswa.2024.124777) |
