import warnings

import pytest

from src.prune_model import (
    BOUNDARY_DEFAULT_RATIO,
    DEFAULT_RATIO,
    DEFAULT_SCOPE,
    _warn_if_large_reduction,
)


def test_default_ratio_is_005() -> None:
    assert DEFAULT_RATIO == 0.05


def test_default_scope_is_c3k2_internal() -> None:
    assert DEFAULT_SCOPE == "c3k2-internal"


def test_boundary_default_ratio_is_015() -> None:
    assert BOUNDARY_DEFAULT_RATIO == 0.15


def test_warns_above_effective_reduction_threshold() -> None:
    with pytest.warns(UserWarning, match="Effective parameter reduction"):
        _warn_if_large_reduction(100, 94)


def test_does_not_warn_at_or_below_effective_reduction_threshold() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _warn_if_large_reduction(100, 95)
