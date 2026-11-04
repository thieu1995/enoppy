# Suggestions for Correction

## Introduction

This document contains a series of corrections and suggestions
identified during the review of the implementations of the
optimization problems included in the library.

The proposals were derived by comparing the current implementations
with the mathematical formulations, variable definitions,
constraints, objective functions, and other information presented in
the original sources associated with each implementation.

The goal of these proposals is to improve the alignment between
the code and the original formulations, as well as to facilitate the
verification, readability, and reproducibility of the implementations. 

Translated with DeepL.com (free version)

---

# pdo_2022

## 1. Welded Beam Design Problem

### Original source

**Ref:** [https://sci-hub.mx/10.1016/s0166-3615(99)00046-9](https://sci-hub.mx/10.1016/s0166-3615(99)00046-9)

This implementation was reviewed primarily based on
the formulation presented in the original source cited
in the class documentation.

### Suggestions

#### 1.1 Corrección de `n_cons`

**What to Change**

Currently, the implementation uses the attribute `_n_cons = 11`:

```python
self._n_cons = 11
```

However, according to the source's restrictions
and those included in the class itself, the value should be `7`

```python
self._n_cons = 7
```

Changing the value to `7`

---

## 2. Pressure Vessel Design Problem

### Original source

**Ref:** [https://sci-hub.mx/10.1115/1.2912596](https://sci-hub.mx/10.1115/1.2912596)

This implementation was reviewed primarily based on
the formulation presented in the original source cited
in the class documentation.

### Suggestions

#### 2.1 Correction of the constraint `g_2(x)`

**What to Change**

Currently, the implementation uses:

```python
g2 = -x[2] + 0.00954 * x[2]
```

However, according to the formulation presented in the original source,
the corresponding constraint is:

```python
g2 = -x[1] + 0.00954 * x[2]
```

Replace the variable `x[2]` with `x[1]` in the first term,
as presented in the source.


#### 2.2 Correction to the constraint `g_3(x)`

**What to Change**

Currently, the implementation uses:

```python
g3 = -np.pi * x[1] ** 2 * x[3] - 4. / 3 * np.pi * x[2] ** 3 + 750 * 1728
```

However, according to the formulation presented in the original source,
the corresponding constraint is:

```python
g3 = np.pi * x[2] ** 2 * x[3] + (4. / 3) * np.pi * x[2] ** 3 - 750 * 1728
```

The currently implemented expression has differences in the
signs of the terms and uses `x[2]` instead of `x[1]` in the
first term.

In addition to correcting the sign—matching it to the original source

---

## 3. Compression Spring Design Problem

### Original source

**Ref:** [https://sci-hub.mx/10.1016/s0166-3615(99)00046-9](https://sci-hub.mx/10.1016/s0166-3615(99)00046-9)

This implementation was reviewed primarily based on
the formulation presented in the original source cited
in the class documentation.

### Suggestions

#### 3.1 Correction of the constraint `g_2(x)`

**What to Change**

Currently:

```python
g2 = (4 * x[1] ** 2 - x[0] * x[1]) / (12566 * (x[2] * x[0] ** 3 - x[0] ** 4)) + 1. / (5108 * x[0] ** 2) - 1
```

It should be:

```python
g2 = (4 * x[1] ** 2 - x[0] * x[1]) / (12566 * (x[1] * x[0] ** 3 - x[0] ** 4)) + 1. / (5108 * x[0] ** 2) - 1
```

**Why**

The currently implemented expression uses `x[2]` (`N`) in the second
term of the denominator, whereas the formulation presented in the
original source uses `x[1]` (`D`).

---

## 4. Speed Reducer Design Problem

### Original source

**Ref:** [https://sci-hub.mx/10.1007/s00521-022-07530-9](https://sci-hub.mx/10.1007/s00521-022-07530-9)

This implementation was reviewed primarily based on
the formulation presented in the original source cited
in the class documentation.

### Suggestions

#### 4.1 Correcting Variable Bounds

**What to Change**

Currently:

```python
self._bounds = [(2.6, 3.6), (0.7, 0.8), (17, 28.99), (7.3, 8.3), (7.3, 8.3), (2.9, 3.9), (5.0, 5.5)]
```

Should be:

```python
self._bounds = [(2.6, 3.6), (0.7, 0.8), (17, 28), (7.3, 8.3), (7.3, 8.3), (2.9, 3.9), (5.0, 5.5)]
```

**Why**

The bounds implemented for `x[2]` and `x[4]` do not match the
intervals defined in the original source.

For `x[2]`, `28.99` is currently used, whereas the original source
specifies an upper limit of `28`.

Additionally, for `x[4]`, `8,3` is used instead of `8.3`.

---

## 5. Three Bar Truss Design Problem

### Original source

**Ref:** [https://sci-hub.mx/10.1007/s00521-022-07530-9](https://sci-hub.mx/10.1007/s00521-022-07530-9)

This implementation was reviewed primarily based on
the formulation presented in the original source cited
in the class documentation.

### Suggestions

#### 5.1 Correction of the constraint `g_2(x)`

**What to Change**

Currently, the implementation uses the square root of the entire expression
$\sqrt {x_1 ^ 2 + 2  x_1  x_2 }$

```python
g2 = x[1] * self.P / (np.sqrt(x[0] ** 2 + 2 * x[0] * x[1])) - self.xichma
```

However, according to the original source, the square root should only be $\sqrt{2}$,
resulting in the following:

$\sqrt {2}  x_1 ^ 2 + 2 x_1  x_2$

```python
g2 = x[1] / (np.sqrt(2) * x[0] ** 2 + 2 * x[0] * x[1]) * self.P - self.xichma
```

Furthermore, by moving the constant `self.P` after the fraction,
it becomes very similar to the constraint `g_1(x)`

---

## 6. Corrugated Bulkhead Design Problem

### Original source

**Ref:** [https://sci-hub.mx/10.1007/s00521-022-07530-9](https://sci-hub.mx/10.1007/s00521-022-07530-9)

This implementation was reviewed primarily based on
the formulation presented in the original source cited
in the class documentation.

### Suggestions

#### 6.1 Correcting the constraint `g_1(x)`

**What to Change**

Currently, the implementation includes the variable $x_3$ (`x[2]`) in the first term

```python
g1 = -x[3] * x[2] * (0.4 * x[0] + x[2] / 6) + 8.94 * (x[0] + np.sqrt(np.abs(x[2] ** 2 - x[1] ** 2)))
```

However, according to the original source, it should be replaced with $x_2$ (`x[1]`),
resulting in the following:

```python
g1 = -x[3] * x[1] * (0.4 * x[0] + x[2] / 6) + 8.94 * (x[0] + np.sqrt(np.abs(x[2] ** 2 - x[1] ** 2)))
```

---

# ihaoavoa_2022

## 7. Cantilever beam design problem

### Original source

**Ref:** [https://www.aimspress.com/article/doi/10.3934/mbe.2022512](https://www.aimspress.com/article/doi/10.3934/mbe.2022512)

This implementation was reviewed primarily based on
the formulation presented in the original source cited
in the class documentation.

### Suggestions

#### 7.1 Correction of the constraint `g_1(x)`

**What to Change**

Currently, the implementation does not include the special case for <= 0

```python
g1 = 61 / x[0]**3 + 27/x[1]**3 + 19/x[2]**3 + 7/x[3]**3 + 1/x[4]**3
```

However, according to the original source and the internal logic of the
class, the case where <= 0 must be considered, so `-1` was added to the constraint

```python
g1 = 61 / x[0]**3 + 27/x[1]**3 + 19/x[2]**3 + 7/x[3]**3 + 1/x[4]**3 - 1
```

---

## 8. Speed reducer design problem

### Original source

**Ref:** [https://www.hindawi.com/journals/mpe/2013/419043/](https://www.hindawi.com/journals/mpe/2013/419043/)

This implementation was reviewed primarily based on
the formulation presented in the original source cited
in the class documentation.

### Suggestions

#### 8.1 Correction of the $x_5$ Boundary

**What to Change**

Currently, the implementation for the lower boundary uses `7.8`

```python
self._bounds = [(2.6, 3.6), (0.7, 0.8), (17, 28), (7.3, 8.3), (7.8, 8.3), (2.9, 3.9), (5.0, 5.5)]
```

However, according to the original source, this should be
similar to the limit of $x_4$, with the lower bound being `7.3`,
resulting in the following:

```python
self._bounds = [(2.6, 3.6), (0.7, 0.8), (17, 28), (7.3, 8.3), (7.3, 8.3), (2.9, 3.9), (5.0, 5.5)]
```

---

## 9. Rolling element bearing design problem

### Original source

**Ref:** [https://www.aimspress.com/article/doi/10.3934/mbe.2022512/](https://www.aimspress.com/article/doi/10.3934/mbe.2022512/)

This implementation was reviewed primarily based on
the formulation presented in the original source cited
in the class documentation.

### Suggestions

#### 9.1 Correction to the constraint variable `theta0`

**What to Change**

Currently, the implementation in the denominator includes a cosine in the product of $\frac{x}{y}$.

```python
theta0 = 2*np.pi - 1. / np.cos(xx / yy)
```
However, according to the original source, this should be
an arccos, resulting in the following:

```python
theta0 = 2*np.pi - 1. / np.arccos(xx / yy)
```

---

#### 9.2 Correction to the constraint `g_1(x)`

**What to Change**

Currently, the implementation in the denominator includes a `sin`

```python
g1 = theta0 / (2. / np.sin(x[1] / x[0])) - x[2] + 1
```

However, according to the original source, this should be
an arcsin, resulting in the following form

```python
g1 = theta0 / (2. / np.arcsin(x[1] / x[0])) - x[2] + 1
```

---

# moeosma_2023

## 10. Rolling element bearing design problem

### Original source

**Ref:** [https://doi.org/10.1007/s00158-023-03568-y](https://doi.org/10.1007/s00158-023-03568-y)

This implementation was reviewed primarily based on
the formulation presented in the original source cited
in the class documentation.

### Suggestions

#### 10.1 Correction to the constraint variable `C`

**What to Change**

Currently, the implementation of the variable `C` is $x_1 / x_1$.

```python
C = x[0] / x[0]
```
However, according to the original source, it should be
$x_2 / x_1$

```python
C = x[1] / x[0]
```

---


## 11. Hydrostatic thrust bearing design problem

### Original source

**Ref:** [https://doi.org/10.1007/s00158-023-03568-y](https://doi.org/10.1007/s00158-023-03568-y)

This implementation was reviewed primarily based on
the formulation presented in the original source cited
in the class documentation.

### Suggestions

#### 11.1 Correction to the constraint variable `W`

**What to Change**

Currently, the implementation of the variable `W` is $\frac{\pi P_0}{2}$

```python
W = np.pi * P0 / 2
```
However, according to the original source, this is incomplete; it is missing the multiplication by $\frac{R^2-R_0^2}{ln(R/R_0)}$

```python
W = np.pi * P0 / 2 * ((R ** 2 - R0 ** 2) / np.log(R / R0))
```

---

## 12. Multi-product batch plant problem

### Original source

**Ref:** [https://doi.org/10.1007/s00158-023-03568-y](https://doi.org/10.1007/s00158-023-03568-y)

This implementation was reviewed primarily based on
the formulation presented in the original source cited
in the class documentation.

### Suggestions

#### 12.1 Correction to the $f_3(x)$ Function

**What to Change**

Currently, the implementation uses `Q[2]`, but the size of `Q` is 2,
so this results in an out-of-index error

```python
f3 = self.Q[0] * x[6] / x[8] + self.Q[2] * x[7] / x[9]
```

With this, we can correct it to

```python
f3 = self.Q[0] * x[6] / x[8] + self.Q[1] * x[7] / x[9]
```

by subtracting `-1` from the index `Q[2]`.

---

#### 12.2 Correction to the $g_1(x)$ Constraint

**What to Change**

Since the constraint uses $f_3(x)$ and this follows the previous implementation,
this also falls outside the index

```python
g1 = self.Q[0] * x[6] / x[8] + self.Q[2] * x[7] / x[9] - self.H
```

We implement the same suggestion as in the previous point by subtracting `-1` from the index `Q[2]`

```python
g1 = self.Q[0] * x[6] / x[8] + self.Q[1] * x[7] / x[9] - self.H
```
---

#### 12.3 Correction to Constraint $g_2(x)$

**What to Change**

The paper states that $g_2(x) = \sum_{i=1}^N{S_{ij}B_i-V_j\leq0}$. Since $N=2$ and $M=3$, there are 3 constraints, one for each product:

$$g_{2,1}=2B_1+4B_2-V_1\leq0$$
$$g_{2,2}=3B_1+6B_2-V_2\leq0$$
$$g_{2,3}=4B_1+3B_2-V_3\leq0$$

The implemented code does the following:

```python
b = np.array(x[-2:])
v = np.array(x[self.M:2*self.M])
g2 = np.sum(b*self.S - v)
```

which causes several problems, starting with the fact that `b` has dimension 2 and `v` has dimension 3.

I suggest implementing the following code:

```python
self.S.T @ b - v
```

This produces:

$$
\begin{bmatrix}
2 & 4 \\
3 & 6 \\
4 & 3
\end{bmatrix}

\begin{bmatrix}
B_1 \\
B_2
\end{bmatrix}
-
\begin{bmatrix}
V_1 \\
V_2 \\
V_3
\end{bmatrix}
$$

that is

```python
[
    2*B1 + 4*B2 - V1,
    3*B1 + 6*B2 - V2,
    4*B1 + 3*B2 - V3
]
```

And now we add this up

```python
g2 = np.sum(self.S.T @ b - v)
```
---

#### 12.4 Correction to the constraint $g_3(x)$

**What to Change**

The paper states that $g_3(x) = t_{ij} - N_jT_{Li} \leq 0$, where $N = 2$ and $M = 3$, $i = 1, \ldots, N$, $j = 1, \ldots, M$

Since $N=2$ and $M=3$, there are 6 constraints, one for each combination of $i$ and $j$:

$$g_{3,11}=8-N_1T_{L1}\leq0$$
$$g_{3,12}=2-N_2T_{L1}\leq0$$
$$g_{3,13}=8-N_3T_{L1}\leq0$$
$$g_{3,21}=16-N_1T_{L2}\leq0$$
$$g_{3,22}=4-N_2T_{L2}\leq0$$
$$g_{3,23}=4-N_3T_{L2}\leq0$$

The implemented code does the following:

```python
g3 = np.sum([
    self.t[i,j] - x[j] * x[2*self.M+i+self.N]
    for i in range(self.N)
    for j in range(self.N, 2*self.M)
])
```

This causes several problems. First, the index $j$ does not correspond to the products $N_j$, since it starts at `self.N = 2`, when it should iterate through 0, 1, 2 to represent $N_1, N_2, N_3$. Furthermore, the batch times $TL_i$ must be obtained from x[6:8]. Finally, np.sum is used, which combines the 6 constraints into a single one.

I suggest implementing the following code:

```python
N = x[0:3]
TL = x[6:8]

(self.t - np.outer(TL, N)).flatten()
```

This produces:

```python
[
    8  - N1*TL1,
    20 - N2*TL1,
    8  - N3*TL1,
    16 - N1*TL2,
    4  - N2*TL2,
    4  - N3*TL2
]

```

And finally, we add it up

```python
g3 = np.sum((self.t - np.outer(TL, N)).flatten())
```

---

#### 12.5 Correction to the Bounds

**What to Change**

Currently, the length of the bounds is only 9, since the constant `N`
is used to set the bounds of the variable $N_i$

```python
self._bounds = [(1, 3.99)] * self.N + [(250, 2500)] * self.M + [(6, 20), (4, 16), (40, 700), (10, 450)]
```

I suggest replacing the use of the constants `N` and `M` with
direct constants that more accurately reflect the paper

```python
self._bounds = [(1, 3.99)] * 3 + [(250, 2500)] * 3 + [(6, 20), (4, 16), (40, 700), (10, 450)]
```

---

# rwco_2020

## 13. Heat Exchanger Network Design Case 2 (Industrial Chemical Processes)

### Original source

**Ref:** [https://doi.org/10.1016/j.swevo.2020.100693](https://doi.org/10.1016/j.swevo.2020.100693)

This implementation was reviewed primarily based on
the formulation presented in the original source cited
in the class documentation.

### Suggestions

#### 13.1 Correction to the objective function $f_1(x)$

**What to Change**

Currently, the implementation multiplies by $(\frac{x_3}{40 x_6}){0.6}$

```python
f1 = (x[0] / (120 * x[3])) ** 0.6 + (x[1] / (80 * x[4])) ** 0.6 + (x[2] / (40 * x[5])) * 0.6
```

However, according to the source, it should be raised to the power of $(\frac{x_3} {40 x_6})^{0.6}$

```python
f1 = (x[0] / (120 * x[3])) ** 0.6 + (x[1] / (80 * x[4])) ** 0.6 + (x[2] / (40 * x[5])) ** 0.6
```

by adding a `*` before the `0.6`.

---

## 14. Process flow sheeting problem (Process design and synthesis problems)

### Original source

**Ref:** [https://doi.org/10.1016/j.swevo.2020.100693](https://doi.org/10.1016/j.swevo.2020.100693)

This implementation was reviewed primarily based on
the formulation presented in the original source cited
in the class documentation.

### Suggestions

#### 14.1 Correction to the constraint $g_2(x)$

**What to Change**

There is an error in the bounds; the bounds for $x_1$ and $x_2$ have been swapped. According to the paper,
the bounds are:

$$
-2.22554 \leq x_2 \leq -1,
0.2 \leq x_1 \leq 1.0,
x_3 \in {\set{0,1}}
$$

```python
self._bounds = np.array([(-2.22554, -1), (0.2, 1.0), (0., 1.99)])
```

By changing the order of the bounds, it would look like this

```python
self._bounds = np.array([(0.2, 1.0), (-2.22554, -1), (0., 1.99)])
```

---

## 15. Step-cone pulley problem (Mechanical design problems)

### Original source

**Ref:** [https://doi.org/10.1016/j.swevo.2020.100693](https://doi.org/10.1016/j.swevo.2020.100693)

This implementation was reviewed primarily based on
the formulation presented in the original source cited
in the class documentation.

### Suggestions

#### 15.1 Correction to the constraint $g_2(x)$

**What to Change**

The code converts the diameters:

```python
d1 = x[0] * 1e-3
...
w = x[4] * 1e-3
```
from mm to m. However, it defines `a = 3`, whereas the paper specifies that $a = 3 mm$

If the rest of the lengths have already been converted to meters, then it should be:

```python
self.a = 3e-3
```

Otherwise, meters and millimeters are being mixed within the expressions for
$C_i, R_i$, and $P_i$

---