"""Examples are importable without solving a problem or installing MEALPY."""

import runpy
import sys
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
GUIDE = (ROOT / "docs/source/pages/examples.rst").read_text(encoding="utf-8")


@pytest.mark.parametrize("path", sorted(EXAMPLES.glob("example_*.py")), ids=lambda path: path.stem)
def test_example_is_documented_and_importable(path, capsys, monkeypatch):
    assert f"``{path.stem}``" in GUIDE
    # The optional solver should be imported only when its example runs.
    monkeypatch.setitem(sys.modules, "mealpy", None)
    runpy.run_path(str(path))
    output = capsys.readouterr()
    assert not output.out and not output.err


def test_explicit_constraints_scipy_example():
    example = runpy.run_path(str(EXAMPLES / "example_with_scipy.py"))
    spring, result = example["optimize_spring"]()
    # The spring is continuous in this paper. Rounding the coil count
    # or minimizing a second penalty would change the optimum.
    np.testing.assert_allclose(result.fun, 0.01266523, rtol=1e-4)
    assert spring.get_cons(result.x).max() < 1e-7


def test_brake_example_reports_feasible_tradeoffs():
    example = runpy.run_path(str(EXAMPLES / "example_fsm_cmo.py"))
    front = list(example["sample_brakes"]())
    mass, time, designs = zip(*front)
    assert len(front) > 1
    assert np.all(np.diff(mass) > 0) and np.all(np.diff(time) < 0)
    problem = example["fsm"].DiscBrakeProblem()
    for design in designs:
        assert np.all(problem.get_cons(design) <= 0)
