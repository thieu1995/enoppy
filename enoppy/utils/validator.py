#!/usr/bin/env python
# Created by "Thieu" at 21:39, 29/06/2022 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

from math import isfinite
from numbers import Integral, Real


def is_in_bound(value, bound):
    """Lists specify closed intervals and tuples specify open intervals."""
    if not isinstance(bound, (list, tuple)) or len(bound) != 2:
        raise ValueError("Expected a pair of bounds in a list or tuple.")
    lower, upper = bound
    if isinstance(bound, tuple):
        return lower < value < upper
    return lower <= value <= upper


def is_str_in_list(value: str, my_list: list):
    return isinstance(value, str) and my_list is not None and value in my_list


def _is_number(value):
    return isinstance(value, Real) and not isinstance(value, bool) and (isinstance(value, Integral) or isfinite(value))


def check_int(name: str, value: int, bound=None):
    if _is_number(value) and int(value) == value and (bound is None or is_in_bound(value, bound)):
        return int(value)
    limits = "" if bound is None else f" in {bound}"
    raise ValueError(f"'{name}' must be an integer{limits}.")


def check_float(name: str, value: float, bound=None):
    if _is_number(value) and (bound is None or is_in_bound(value, bound)):
        return float(value)
    limits = "" if bound is None else f" in {bound}"
    raise ValueError(f"'{name}' must be a finite number{limits}.")


def check_str(name: str, value: str, bound=None):
    if isinstance(value, str) and (bound is None or is_str_in_list(value, bound)):
        return value
    choices = "" if bound is None else f" in {bound}"
    raise ValueError(f"'{name}' must be a string{choices}.")


def check_bool(name: str, value: bool, bound=(True, False)):
    if isinstance(value, bool) and (bound is None or value in bound):
        return value
    raise ValueError(f"'{name}' must be an allowed boolean value.")


def _check_tuple(name, values, bounds, check_item):
    if not isinstance(values, (tuple, list)) or len(values) < 2:
        raise ValueError(f"'{name}' must contain at least two values.")
    if bounds is not None and len(bounds) != len(values):
        raise ValueError(f"'{name}' needs one pair of bounds per value.")
    for i, value in enumerate(values):
        check_item(f"{name}[{i}]", value, None if bounds is None else bounds[i])
    return values


def check_tuple_int(name: str, values: tuple, bounds=None):
    return _check_tuple(name, values, bounds, check_int)


def check_tuple_float(name: str, values: tuple, bounds=None):
    return _check_tuple(name, values, bounds, check_float)
