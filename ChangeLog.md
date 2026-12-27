# Version 1.0.0 (2026-12-27)

## Documentation and validation

- Add a [guide to the 49 original paper designs](docs/source/pages/paper_models.rst),
  a [migration guide](docs/source/pages/quick_start.rst) and a
  [runnable example index](docs/source/pages/examples.rst). Record source
  papers, variants, variable order and objective directions.
- Exercise the Python blocks in README and the Sphinx guides, check the
  catalogue and run all twelve examples against the installed wheel.
  Importing an example no longer starts a search.

## New engineering problems

- Complete the [CEC engineering suites](docs/source/pages/cec.rst) with
  36 more cases across 2011, 2020 and 2021. Bundle the network, planetary
  and ingredient data and run four new examples offline in CI.
- Add `enoppy.cec.problem_ids` and `get_problem` for 129 case identifiers.
  Keep the original `rwco_2020.p1` through `p24` available. Provide CEC
  variants of RC07, RC11 and RC14 and document differences in numbering,
  encoding, equality tolerances and penalties.
- Add 42 classes covering 60 configurations studied since 2022. These
  include four static trusses and selected CEC 2011, 2020 and 2021 cases.
  The [engineering guide](docs/source/pages/engineering.rst) maps codes,
  objectives, constraints, experimental sources and numerical differences.
- Run three new offline examples on Python 3.8 through 3.14 and verify them
  against the installed wheel.
- Add all 14 FSM-CMO cases from Li et al. (2026), including ten new
  multi-objective formulations and four variants of existing benchmarks.
  See the [RWCMOP crosswalk](docs/source/pages/fsm_cmo.rst).
- Add single-, double- and triple-diode parameter estimation on five
  measured photovoltaic curves. See the [PV guide](docs/source/pages/photovoltaic.rst)
  for the two error metrics and data attribution.
- Include offline examples for finding non-dominated designs and fitting
  measured data with SciPy. CI runs both examples on all supported versions.

## Benchmark results

- Correct the MOEOSMA bulk carrier's sea days, annual capital cost and
  length-to-draft limit. Rerun prior comparisons for this model. RCM17
  retains its separate competition equations.
- Match the PDO column's upper thickness residual to its 0.8 limit.
  Add `ReinforcedConcreteBeamProblem` as an alias for the original spelling.
- Correct the speed reducer coefficient and second shaft stress reported in
  [#4](https://github.com/thieu1995/enoppy/issues/4). The example has a small
  stress violation, so its penalized score differs from its objective.
- Incorporate the review from [#5](https://github.com/thieu1995/enoppy/pull/5).
  See [CORRECTIONS.md](CORRECTIONS.md) for formula variants and references.
- Implement the seven-variable RWCO robot gripper as `p24` and `RGP`.
  Repair planetary gears, heat exchangers, blending, reactor balances,
  process synthesis and design, three-bar truss stress, clutch brake
  integer variables and pulley residuals.
- Restore the spring stress limit and reject nonphysical platform designs.
  Rerun affected benchmarks before comparing with results from 0.1.1.

## Compatibility

- Require Python 3.8 or newer. CI tests Python 3.8 through 3.14.
- Pass the original optimizer candidate to `evaluate`. All problem classes
  now decode their discrete variables automatically without changing the input.
  Pass the result of `amend_position` to `get_objs` and `get_cons` for raw values.
- The MOEOSMA batch plant exposes ten individual constraints. Its previous
  declaration of three combined constraints could not be evaluated.
- Constraint counts now include zero for missing types. The default penalty
  uses floating point and returns positive infinity for undefined designs.
  Malformed and nonfinite input vectors raise `ValueError` before counting an evaluation.
- Reject complex candidates and values too large for a floating-point
  representation before decoding.
- Validators reject fractional integers, nonfinite numbers and incomplete bounds.
  Unknown labels raise `ValueError` during encoding.
- NumPy and SciPy are the runtime dependencies. Install `enoppy[examples]`
  for MEALPY. The core library no longer installs OPFUNU.
- Add catalogue, numerical and packaging checks across Python versions.

# Version 0.1.1

+ Add docs
+ Add tests
+ Add citation
+ Add Github Action
+ Add engineering problems from papers:
  + Prairie Dog Optimization Algorithm (pdo_2022)
  + A Test-suite of Non-Convex Constrained Optimization Problems from the Real-World and Some Baseline Results (rwco_2020)


---------------------------------------------------------------------

# Version 0.1.0 (First version)

+ Add project, Engineer class, utils module.
+ Add engineering problems from papers:
  + Multi‑objective equilibrium optimizer slime mould algorithm and its application in solving engineering problems (moeosma_2023)
  + IHAOAVOA: An improved hybrid aquila optimizer and African vultures optimization algorithm for global optimization problems (ihaoavoa_2022)

