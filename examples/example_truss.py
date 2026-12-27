"""Find a feasible uniform sizing and compare it with a published nonuniform tower.

Geometry and loading https://doi.org/10.32604/cmes.2022.020819
Published section sizes https://doi.org/10.3390/math8071087
"""

import numpy as np

from enoppy.paper_based import design_2020, truss


def uniform_sections(problem):
    # With one common area, stresses and displacements both scale as 1 / area.
    # Bisect the interval while keeping the upper design feasible.
    low, high = problem.lb, problem.ub
    assert np.all(problem.get_cons(high) <= 0)
    for _ in range(35):
        middle = (low + high) / 2
        if np.all(problem.get_cons(middle) <= 0):
            high = middle
        else:
            low = middle
    return high


if __name__ == "__main__":
    for model in (truss.TenBarTrussProblem(case=1), truss.TenBarTrussProblem(case=2),
                  truss.SeventeenBarTrussProblem(), truss.TwentyFiveBarTrussProblem(), truss.SeventyTwoBarTrussProblem()):
        design = uniform_sections(model)
        stresses, movement = model.responses(design)
        print(model.name, model.paras, "uniform area (in²)", design[0], "weight (lb)", model.evaluate(design)[0],
              "peak absolute stress (ksi)", abs(stresses).max(), "peak absolute motion (in)", abs(movement).max())

    # Table 7, https://doi.org/10.3390/math8071087. Rounded values have a small violation.
    tower = truss.TwentyFiveBarTrussProblem()
    areas = np.array([0.01, 1.9870, 2.9935, 0.01, 0.01, 0.6839, 1.6769, 2.6622])
    print("Published sections (lb)", tower.get_objs(areas)[0], "largest residual", tower.get_cons(areas).max())
    adjusted = areas * 1.0001
    assert np.all(tower.get_cons(adjusted) <= 0)
    print("Feasible adjustment (lb)", tower.evaluate(adjusted)[0])

    # The frequency-constrained problem uses SI units and different loads.
    dynamic = design_2020.TenBarFrequencyProblem()
    sections = np.full(10, 0.003)
    print("Mass (kg)", dynamic.get_objs(sections)[0], "first modes (Hz)", dynamic.frequencies(sections)[:3])
