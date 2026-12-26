import numpy as np
import pytest

from enoppy.utils.encoder import LabelEncoder
from enoppy.utils import validator


def test_label_roundtrip_and_unknowns():
    encoder = LabelEncoder()
    with pytest.raises(ValueError):
        encoder.transform([1])
    with pytest.raises(ValueError):
        encoder.inverse_transform([0])
    x = [2.25, 1.5, 2.25]
    codes = encoder.fit_transform(x)
    np.testing.assert_array_equal(codes, [1, 0, 1])
    np.testing.assert_array_equal(encoder.inverse_transform(codes), x)
    assert encoder.inverse_transform([-1, 1, 2]).tolist() == ["unknown", 2.25, "unknown"]
    with pytest.raises(ValueError):
        encoder.transform([3])


def test_scalar_bounds_and_types():
    assert validator.check_int("n", np.int64(1), [1, 3]) == 1
    assert validator.check_float("x", np.float32(0.5), (0, 1)) == 0.5
    assert validator.check_str("name", "a", ["a", "b"]) == "a"
    assert validator.check_bool("flag", True, None)
    for x in (True, 1.5, np.inf, np.nan, 0):
        with pytest.raises(ValueError):
            validator.check_int("n", x, (0, 2))
    with pytest.raises(ValueError):
        validator.check_float("x", np.nan)
    with pytest.raises(ValueError):
        validator.check_bool("flag", 1)
    with pytest.raises(ValueError):
        validator.check_str("name", "c", ["a", "b"])
    with pytest.raises(ValueError):
        validator.is_in_bound(2, [1])


@pytest.mark.parametrize("check", [validator.check_tuple_float, validator.check_tuple_int])
def test_tuple_bounds_cannot_be_silently_skipped(check):
    assert check("x", (0, 2), [[0, 1], (1, 3)]) == (0, 2)
    with pytest.raises(ValueError):
        check("x", (0, 2), [[0, 1]])
    with pytest.raises(ValueError):
        check("x", (0, 2), [(0, 1), (1, 3)])
    with pytest.raises(ValueError):
        check("x", (1,))
