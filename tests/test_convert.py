# vim: sw=4:ts=4:expandtab
"""Provides unit tests for the convert module."""

from datetime import date
from pathlib import Path

import pytest

from meza import convert as cv, BOM


def test_records2csv_bom() -> None:
    """Test adding a byte order marker to csv output."""
    csv_obj = cv.records2csv([{"a": 1}], bom=True)
    assert next(csv_obj).startswith(BOM + "a")


def test_to_date_ignores_dt_format() -> None:
    """Test that a datetime format doesn't stop a date from being parsed."""
    assert date(1982, 5, 4) == cv.to_date("5/4/82", dt_format="%Y-%m-%d %H:%M")


def test_to_filepath_without_file_name(tmp_path: Path) -> None:
    """Test that a directory without a file name to use raises a clear error."""
    with pytest.raises(ValueError, match="resource_id"):
        cv.to_filepath(str(tmp_path))
