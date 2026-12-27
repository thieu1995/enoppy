"""Numerical tables for CEC engineering benchmarks.

Generated from the data in P-N-Suganthan's CEC-2011--Real_World_Problems,
2020-RW-Constrained-Optimisation and 2021-RW-MOP repositories. The first
two lines of each CSV identify the source and columns.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np


@lru_cache(maxsize=None)
def _table(name):
    """Share read-only arrays across problems without downloading data."""
    values = np.loadtxt(Path(__file__).with_name(name + ".csv"), delimiter=",")
    values.setflags(write=False)
    return values
