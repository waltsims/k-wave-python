import warnings
from dataclasses import replace

import pytest

from kwave.options.simulation_options import SimulationOptions


@pytest.mark.parametrize(
    "kwargs, warn, expected, error",
    [
        ({}, False, "linear", None),
        ({"cartesian_interp": "nearest"}, False, "nearest", None),
        ({"cart_interp": "nearest"}, True, "nearest", None),
        ({"cart_interp": "linear", "cartesian_interp": "linear"}, True, "linear", None),
        ({"cart_interp": "nearest", "cartesian_interp": "linear"}, True, None, "conflicts"),
        ({"cart_interp": "linear", "cartesian_interp": "nearest"}, True, None, "conflicts"),
    ],
)
def test_cartesian_interp_alias(kwargs, warn, expected, error):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        if error:
            with pytest.raises(ValueError, match=error):
                SimulationOptions(**kwargs)
        else:
            opts = SimulationOptions(**kwargs)
            assert opts.cartesian_interp == expected
            flipped = "linear" if expected == "nearest" else "nearest"
            replaced = replace(opts, cartesian_interp=flipped)
            assert replaced.cartesian_interp == flipped
    dep = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    if warn:
        assert len(dep) == 1
        assert "cartesian_interp" in str(dep[0].message)
        assert "1.0" in str(dep[0].message)
    else:
        assert dep == []
