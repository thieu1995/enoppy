"""Run the public snippets and compare the documented catalogue with the package."""

import csv
import inspect
import re
from importlib import import_module
from pathlib import Path
from textwrap import dedent

import pytest

from enoppy import __version__, cec
from enoppy.engineer import Engineer
from enoppy.paper_based import rwco_2020


ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs" / "source"
README = (ROOT / "README.md").read_text(encoding="utf-8")
PAPERS = (DOCS / "pages" / "paper_models.rst").read_text(encoding="utf-8")


def snippets():
    # Keep one namespace per block so each example works when copied on its own.
    # Preserve source line numbers for useful tracebacks on CI.
    markdown = re.compile(r"^```python\n(.*?)^```$", re.MULTILINE | re.DOTALL)
    rst = re.compile(r"^\.\. code-block:: python\n\n((?:[ \t]+[^\n]*\n|\n)+)", re.MULTILINE)
    for path in [ROOT / "README.md", *sorted(DOCS.rglob("*.rst"))]:
        source = path.read_text(encoding="utf-8") + "\n"
        pattern = markdown if path.suffix == ".md" else rst
        for match in pattern.finditer(source):
            lineno = source.count("\n", 0, match.start(1))
            code = "\n" * lineno + dedent(match.group(1))
            yield pytest.param(path, code, id=f"{path.name}-{lineno + 1}")


@pytest.mark.parametrize("path, code", list(snippets()))
def test_python_snippet(path, code):
    exec(compile(code, str(path), "exec"), {"__name__": "__main__"})


def test_readme_catalogue_counts():
    # Count concrete definitions once, even when a class has multiple aliases.
    rows = re.findall(r"^\| `(\w+)` \| (\d+) \|", README, re.MULTILINE)
    assert rows
    for name, count in rows:
        module = import_module("enoppy.paper_based." + name)
        classes = {cls for cls in vars(module).values() if inspect.isclass(cls)
                   and cls.__module__ == module.__name__ and issubclass(cls, Engineer) and not inspect.isabstract(cls)}
        assert len(classes) == int(count), name
    total = sum(int(count) for _, count in rows)
    assert f"{total} benchmark" in README
    assert f"{total} benchmark" in (DOCS / "index.rst").read_text(encoding="utf-8")
    assert f"{sum(len(cec.problem_ids(y)) for y in (2011, 2020, 2021))} cases" in README


@pytest.mark.parametrize("module, count", [("pdo_2022", 12), ("ihaoavoa_2022", 5), ("moeosma_2023", 8)])
def test_paper_design_tables(module, count):
    # Each section introduces the module before its table. Only the
    # multi-objective table needs an explicit column for objective count.
    section = PAPERS.split(f"``{module}``", 1)[1].split(".. code-block::", 1)[0]
    rows = re.findall(r"^   ([A-Z]+, \d+, .*)$", section, re.MULTILINE)
    assert len(rows) == count
    models = import_module("enoppy.paper_based." + module)
    classes = set()
    for alias, dims, *objectives, inequalities, description in csv.reader(rows, skipinitialspace=True):
        problem = getattr(models, alias)()
        classes.add(type(problem))
        assert description and problem.n_dims == int(dims)
        assert problem.n_objs == (int(objectives[0]) if objectives else 1)
        assert (problem.n_ineq_cons, problem.n_eq_cons) == (int(inequalities), 0)
    assert len(classes) == count


def test_rwco_paper_table():
    rows = re.findall(r"^   (p\d+, .*)$", PAPERS, re.MULTILINE)
    assert len(rows) == 24
    for number, alias, dims, g, h, _, code in csv.reader(rows, skipinitialspace=True):
        cls = getattr(rwco_2020, number)
        assert cls is getattr(rwco_2020, alias)
        p = cls()
        assert (p.n_dims, p.n_ineq_cons, p.n_eq_cons) == (int(dims), int(g), int(h))
        if code not in {"RC07", "RC11", "RC14"}:  # distinct CEC formulations
            assert type(cec.get_problem(2020, code)) is cls


def test_local_links_and_version():
    for target in re.findall(r"\]\(([^)]+)\)", README):
        if "://" not in target and not target.startswith("#"):
            assert (ROOT / target.split("#")[0]).exists(), target
    citation = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert f"version: {__version__}" in citation.splitlines()
    assert f"# Version {__version__} " in (ROOT / "ChangeLog.md").read_text(encoding="utf-8")
