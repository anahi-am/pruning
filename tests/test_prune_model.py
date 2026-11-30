import warnings

import pytest

from src.prune_model import DEFAULT_RATIO, _warn_if_large_reduction


def test_default_ratio_is_015() -> None:
    assert DEFAULT_RATIO == 0.15


def test_warns_above_effective_reduction_threshold() -> None:
    with pytest.warns(UserWarning, match="Effective parameter reduction"):
        _warn_if_large_reduction(100, 94)


def test_does_not_warn_at_or_below_effective_reduction_threshold() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _warn_if_large_reduction(100, 95)
