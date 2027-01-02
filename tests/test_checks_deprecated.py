import platform
from types import SimpleNamespace

import pytest

from kwave.utils import checks


@pytest.mark.parametrize(
    "helper, args, expected",
    [
        (checks.enforce_fields, ({"x": 1}, "x"), None),
        (checks.enforce_fields_obj, (SimpleNamespace(x=1), "x"), None),
        (checks.check_field_names, ({"x": 1}, "x"), None),
        (checks.check_str_eq, ("abc", "abc"), True),
        (checks.check_str_in, ("abc", ["xyz"]), False),
        (checks.is_unix, (), platform.system() in ["Linux", "Darwin"]),
        (checks.check_factors, (2, 4), None),
        (checks.check_divisible, (6, 3), True),
    ],
)
def test_deprecated_checks_warn_and_keep_their_result(helper, args, expected):
    with pytest.warns(DeprecationWarning, match=rf"{helper.__name__}.*1\.0\.0") as recorded:
        assert helper(*args) == expected
    assert len(recorded) == 1
    assert "0.8.0" in str(recorded[0].message)
