# vim: sw=4:ts=4:expandtab
"""Provides tests for the project configuration."""

import pytest


def test_norecursedirs(pytestconfig: pytest.Config) -> None:
    """Test that pytest skips build artifacts with stale copies of meza."""
    norecursedirs = set(pytestconfig.getini("norecursedirs"))
    assert {"build", "dist", ".eggs", "*.egg", "*.egg-info"} <= norecursedirs
