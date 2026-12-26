#!/usr/bin/env python
# Created by "Thieu" at 11:23, 16/03/2020 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

"""Engineering optimization problems from published benchmarks."""

from . import utils
from .engineer import Engineer
from ._version import __version__

__all__ = ["Engineer", "utils", "__version__"]
