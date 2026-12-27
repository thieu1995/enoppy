# Benchmark corrections for 1.0.0

The modules follow individual papers. Two implementations of a similarly named
problem can have different bounds or coefficients. ENOPPY treats an inequality
as satisfied when its residual is at most zero.

Thanks to Diego Barajas (@desaubv) for the equation review in
[PR #5](https://github.com/thieu1995/enoppy/pull/5). The following notes use
the numbering in [his review](https://github.com/thieu1995/enoppy/blob/65f40da46f3c7aeb2f83a167def02da8605a4ff4/CORRECTIONS.md).
The tests in `tests/paper_based` cover these decisions.

## PDO (items 1–6)

- The welded beam has seven constraints. The speed reducer has bounds
  [17, 28] for tooth count and [7.3, 8.3] for the second shaft length.
- For the [pressure vessel](https://doi.org/10.1115/1.2912596), the second
  constraint uses head thickness. Both parts of the volume use the inner
  radius. A vessel below the required capacity must have a positive residual,
  so the expression is required volume minus actual volume.
- [Spring stress](https://doi.org/10.1016/S0166-3615(99)00046-9) depends on
  coil diameter. The first two truss stresses share a denominator.
  The first [bulkhead constraint](https://doi.org/10.3390/biomimetics8030305)
  uses depth in its leading product.
- The final tubular column residual now reads `t / 0.8 - 1` for thickness
  `t`. The previous divisor of 8 contradicted the declared upper bound.
  The residual is zero at 0.8, as in the
  [tubular column equations](https://www.nature.com/articles/s41598-025-90000-8).

## IHAOAVOA (items 7–9 and [issue #4](https://github.com/thieu1995/enoppy/issues/4))

- Section 5.2 of [Xiao et al.](https://doi.org/10.3934/mbe.2022512)
  includes the elastic modulus in both stress and deflection denominators.
  This convention differs from the PDO beam. The rounded design in
  Table 14 gives a cost of 1.724853 with all seven limits satisfied.
- Section 5.1 prints a strictly positive stress ratio for every spring
  with a coil diameter larger than its wire diameter. To allow feasible
  springs, the second residual subtracts the unit stress limit, as in
  [CEC 2020 problem 17](https://github.com/P-N-Suganthan/2020-RW-Constrained-Optimisation).
- [Xiao et al., sections 5.3–5.5](https://doi.org/10.3934/mbe.2022512)
  give a unit offset for the cantilever constraint and 0.7854 for the
  reducer cost. The second shaft stress uses a positive 157.5 million
  term inside the square root. Section 5.4 prints a lower bound of 7.8
  for the fifth variable, although some tabulated solutions fall below it.
  We retain that bound for this variant.
- The rolling bearing uses inverse trigonometric functions directly. The
  printed denominator is twice the arcsine of the diameter ratio.

## MOEOSMA (items 10–12)

- The bulk carrier uses the voyage, capital cost and draft equations from
  [Augusto et al., Appendix A](https://doi.org/10.1590/S0101-74382012005000014).
  Sea days are `5000 / (24 * speed_in_knots)`. The annual capital multiplier
  is `0.2 * 1.3`. The third inequality is `length / draft - 19 <= 0`.
  The previous speed multiplication could produce negative cargo and
  transport costs even at feasible points. The separate RCM17 benchmark
  preserves the published CEC evaluator, as explained in the
  [FSM-CMO guide](docs/source/pages/fsm_cmo.rst).
- The [spring problem](https://doi.org/10.1007/s00158-023-03568-y) uses the
  coil-to-wire diameter ratio in both stress calculations.
- Hydrostatic bearing pressure includes the logarithmic radius ratio and
  the inverse cube of film thickness. The load uses the effective annular
  area. Both objectives and constraints use the same pressure. See also
  [equations B.37–B.43](https://jjmie.hu.edu.jo/vol16-5/16-JJMIE-238-22.pdf#page=22).
- The batch plant has three equipment counts, three volumes, two cycle
  times and two batch sizes. The ten residuals are the time horizon, three
  capacity limits and six timing limits (product first, then stage).
  Each limit is tested separately as in the CEC 2020 implementation of
  problem 14. The single-objective RWCO variant keeps its own formulation.

## RWCO (items 13–15)

See the [CEC 2020 definitions and reference software](https://github.com/P-N-Suganthan/2020-RW-Constrained-Optimisation).

- Case 2 of the heat exchanger network raises each of the three cost terms
  to the power 0.6. The flow sheet uses a positive first variable and a
  negative second variable.
- The pulley returns three equality and eight inequality residuals in one
  vector. The definitions list 3 mm for the shaft spacing, while the
  executable reference for problem 23 uses 3 metres. We follow the latter.
  At a 30 mm first diameter, 3 mm would give an arcsine argument of 5.71.

## Additional RWCO fixes

- Heat exchanger case 1 uses the absolute temperature difference inside
  the log. The blending balance for the third component uses stream 38.
- The two-reactor formulation keeps its eight variables. It uses the
  negative exponents from the CEC software so a positive feed produces
  nonnegative output.
- The first limit in process synthesis (RC12) sums the first six variables.
  The objective uses the squared deviation in equation 14 of the report.
- For process design (RC13), the first residual printed in equation 15
  has a minimum of 1.9831172 within the bounds, so it excludes every
  design. We use the CEC executable objective and constraints instead.
  The design `[38.7919, 27, 45, 78, 33]` is feasible and costs 26887.44,
  close to the value of 26887 in table 3.
- The three-bar truss now reports both stresses. The clutch brake (RC21)
  uses all five integer variables specified in section 2.3.7. The encoded
  upper bounds allow truncation to `[80, 110, 3, 1000, 9]`.
- The planetary gear reads all seven tooth and planet counts, then two
  module indices. Invalid triangles use the reference violation of one million.
- The robot gripper (RC24) uses seven variables and seven inequalities.
  The objective is the range of force over the stroke. The implementation
  checks the endpoints as well as the extrema found by SciPy. A linkage
  that cannot complete the stroke receives the reference penalty of 10000.
