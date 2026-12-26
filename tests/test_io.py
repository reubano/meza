# vim: sw=4:ts=4:expandtab
"""Provides main unit tests."""

from __future__ import annotations

import itertools as it
import os
import shutil
import sys
import warnings

from os import path as p
from json import loads
from tempfile import TemporaryFile
from io import StringIO, BytesIO
from decimal import Decimal
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any, cast
from urllib.request import urlopen
from contextlib import closing

import requests
import responses
import pygogo as gogo
import pytest

from dbfread import DBFNotFound
from python_calamine import CalamineSheet

from meza import io, convert as cv, dbf, DATA_DIR

__INITIALIZED__ = False

logger = gogo.Gogo(__name__, monolog=True).logger  # pylint: disable=C0103


def setup_module():
    """Site initialization."""
    global __INITIALIZED__  # pylint: disable=global-statement
    __INITIALIZED__ = True
    print("Site Module Setup\n")


class TestReader:
    def func(filepath):
        reader = lambda f, **kw: (x.strip().split(",") for x in f)
        next(io.read_any(filepath, reader, "rU"))


class TestIterStringIO:
    """Unit tests for IterStringIO."""

    def setup_method(self):
        self.phrase = io.IterStringIO(iter("Hello World"))
        self.text = io.IterStringIO("line one\nline two\nline three\n")
        self.ints = io.IterStringIO("0123456789", 5)

    def test_lines(self):
        """Test for reading lines."""
        assert bytearray(b"Hello") == self.phrase.read(5)
        self.phrase.write(iter("ly person"))
        assert bytearray(b" Worldly") == self.phrase.read(8)

        self.phrase.write(": Iñtërnâtiônàližætiøn")
        expected = bytearray(" person: Iñtërnâtiônàližætiøn".encode())
        assert expected == self.phrase.read()

        assert bytearray(b"line one") == self.text.readline()
        assert bytearray(b"line two") == next(self.text)

        self.text.seek(0)
        assert bytearray(b"line one") == next(self.text)
        assert bytearray(b"line two") == next(self.text)
        assert 16 == self.text.tell()

        self.text.seek(0)
        lines = list(self.text.readlines())
        assert bytearray(b"line three") == lines[2]

    def test_seeking(self):
        """Test for seeking a file."""
        assert bytearray(b"01234") == self.ints.read(5)
        self.ints.seek(0)
        assert bytearray(b"0") == self.ints.read(1)
        assert bytearray(b"1") == self.ints.read(1)
        assert bytearray(b"2") == self.ints.read(1)

        self.ints.seek(3)
        assert bytearray(b"3") == self.ints.read(1)

        self.ints.seek(6)
        assert bytearray(b"6") == self.ints.read(1)

        self.ints.seek(3)
        assert bytearray(b"3") == self.ints.read(1)

        self.ints.seek(3)
        assert bytearray(b"3") == self.ints.read(1)

        self.ints.seek(4)
        assert bytearray(b"4") == self.ints.read(1)

        self.ints.seek(6)
        assert bytearray(b"6") == self.ints.read(1)

        self.ints.seek(0)
        assert bytearray(b"2") == self.ints.read(1)


class TestReencoder:
    """Unit tests for Reencoder."""

    @pytest.mark.parametrize(
        ("content", "fromenc", "decode", "expected"),
        [
            (b"hi\n", "latin-1", True, "hi\n"),
            ("\ufeffhi\n".encode(), "utf-8", True, "hi\n"),
            ("a\n".encode("utf-16"), "utf-16", True, "a\n"),
            ("\ufeffa\nb\n".encode("utf-16-le"), "utf-16-le", True, "a\nb\n"),
            ("\ufeffa\nb\n".encode("utf-16-le"), "utf-16-le", False, b"a\nb\n"),
            ("\ufeffa\nb\n".encode("utf-16-be"), "utf-16-be", True, "a\nb\n"),
        ],
    )
    def test_remove_bom(
        self,
        content: bytes,
        fromenc: str,
        decode: bool,
        expected: str | bytes,
    ) -> None:
        """Test removing the BOM while reencoding."""
        reenc = io.Reencoder(BytesIO(content), fromenc, remove_BOM=True, decode=decode)
        assert expected == reenc.read()

    def test_lines_and_chunk_boundaries(self) -> None:
        """Test reading lines across encoding and CRLF chunk boundaries."""
        f = BytesIO("a\nb\n".encode("utf-16-le"))
        assert [b"a\n", b"b\n"] == io.Reencoder(f, "utf-16-le").readlines()

        f = BytesIO(b"a\rb\r\nc")
        assert ["a\r", "b\r\n", "c"] == list(io.Reencoder(f, decode=True))

        class ChunkedStream:
            def __init__(self, chunks: list[str]) -> None:
                self._it = iter(chunks)
                self.closed = False

            def __iter__(self) -> ChunkedStream:
                return self

            def __next__(self) -> str:
                return next(self._it)

            def fileno(self) -> int:
                raise io.UnsupportedOperation

            def close(self) -> None:
                self.closed = True

        reenc = io.Reencoder(ChunkedStream(["a\r", "\nb\r", "c"]), decode=True)
        assert ["a\r\n", "b\r", "c"] == list(reenc)

    def test_read_size_and_readline(self) -> None:
        """Test character-based read(n), readline(n), and EOF handling."""
        reenc = io.Reencoder(BytesIO(b"abc\ndef\n"), decode=True)
        assert "ab" == reenc.read(2)
        assert "c\n" == reenc.readline()
        assert "de" == reenc.readline(2)
        assert ["f\n"] == list(reenc)
        assert "" == reenc.read()
        assert "" == reenc.readline()

    def test_empty_input(self) -> None:
        """Test empty streams return empty values without error."""
        reenc = io.Reencoder(BytesIO(b""), decode=True)
        assert "" == reenc.read()
        assert "" == reenc.readline()
        assert [] == io.Reencoder(BytesIO(b"")).readlines()
        assert b"" == io.Reencoder(BytesIO(b""), toenc="utf-16").read()
        assert b"" == io.Reencoder(BytesIO(b""), toenc="utf-16").readline()

    def test_incremental_output_encoding_single_bom(self) -> None:
        """Test BOM-writing output codecs emit only one BOM."""
        reenc = io.Reencoder(BytesIO(b"a\nb\n"), "utf-8", "utf-16")
        chunks = [cast(bytes, chunk) for chunk in reenc]
        joined = b"".join(chunks)
        assert joined.decode("utf-16") == "a\nb\n"
        bom_count = joined.count("\ufeff".encode("utf-16-le")) + joined.count(
            "\ufeff".encode("utf-16-be")
        )
        assert bom_count == 1

    def test_close(self) -> None:
        """Test that closing a Reencoder closes its underlying source."""
        f = BytesIO(b"x\n")
        io.Reencoder(f).close()
        assert f.closed

        f = BytesIO(b"x\n")

        with io.Reencoder(f):
            pass

        assert f.closed

    def test_read_csv(self) -> None:
        """Test reading CSV records from a Reencoder."""
        f = BytesIO("\ufeffa,b\n1,ʤ\n".encode())
        reenc = io.reencode(f, remove_BOM=True, decode=True)
        assert [{"a": "1", "b": "ʤ"}] == list(io.read_csv(reenc))


class TestUnicodeReader:
    """Unit tests for unicode support."""

    def setup_method(self):
        self.cls_initialized = False
        self.row1 = {"a": "1", "b": "2", "c": "3"}
        self.row2 = {"a": "4", "b": "5", "c": "©"}
        self.row3 = {"a": "4", "b": "5", "c": "ʤ"}
        self.row4 = {"a": "4", "b": "5", "c": "ñ"}
        self.detected_windows_row = {
            "a": "4",
            "b": "5",
            "c": "ñ" if os.name == "posix" else "–",
        }

    def test_utf8(self):
        """Test for reading utf-8 files."""
        filepath = p.join(io.DATA_DIR, "utf8.csv")
        records = io.read_csv(filepath, sanitize=True)
        assert self.row1 == next(records)
        assert self.row3 == next(records)

    def test_latin(self):
        """Test for reading latin-1 files."""
        filepath = p.join(io.DATA_DIR, "latin1.csv")
        records = io.read_csv(filepath, encoding="latin-1")
        assert self.row1 == next(records)
        assert self.row2 == next(records)

    def test_windows(self):
        """Test for reading windows-1252 files."""
        filepath = p.join(io.DATA_DIR, "windows1252.csv")

        # based on my testing, when excel for mac saves a csv file as
        # 'Windows-1252', you have to open with 'mac-roman' in order
        # to properly read it
        records = io.read_csv(filepath, encoding="mac-roman")
        assert self.row1 == next(records)
        assert self.row4 == next(records)

    def test_iso(self):
        """Test for reading iso-8859-1 files."""
        filepath = p.join(io.DATA_DIR, "iso88591.csv")
        records = io.read_csv(filepath, encoding="iso-8859-1")
        assert self.row1 == next(records)
        assert self.row2 == next(records)

    def test_utf16_big(self):
        """Test for reading utf-16BE files."""
        filepath = p.join(io.DATA_DIR, "utf16_big.csv")
        records = io.read_csv(filepath, encoding="utf-16-be")
        assert self.row1 == next(records)
        assert self.row3 == next(records)

    def test_utf16_little(self):
        """Test for reading utf-16LE files."""
        filepath = p.join(io.DATA_DIR, "utf16_little.csv")
        records = io.read_csv(filepath, encoding="utf-16-le")
        assert self.row1 == next(records)
        assert self.row3 == next(records)

    def test_bytes_encoding_detection_latin(self):
        """Test for detecting the encoding of a latin-1 bytes file."""
        filepath = p.join(io.DATA_DIR, "latin1.csv")
        records = io.read_csv(filepath, mode="rb")
        assert self.row1 == next(records)
        assert self.row2 == next(records)

    def test_wrong_encoding_detection_latin(self):
        """Test for detecting the encoding of a latin-1 file opened in ascii."""
        filepath = p.join(io.DATA_DIR, "latin1.csv")
        records = io.read_csv(filepath, encoding="ascii")
        assert self.row1 == next(records)
        assert self.row2 == next(records)

    def test_bytes_encoding_detection_windows(self):
        """Test for detecting the encoding of a windows-1252 bytes file."""
        filepath = p.join(io.DATA_DIR, "windows1252.csv")
        records = io.read_csv(filepath, mode="rb")
        assert self.row1 == next(records)
        assert self.detected_windows_row == next(records)

    def test_wrong_encoding_detection_windows(self):
        """Test for detecting the encoding of a windows file opened in ascii."""
        filepath = p.join(io.DATA_DIR, "windows1252.csv")
        records = io.read_csv(filepath, encoding="ascii")
        assert self.row1 == next(records)
        assert self.detected_windows_row == next(records)

    def test_kwargs(self):
        """Test for passing kwargs while reading csv files."""
        filepath = p.join(io.DATA_DIR, "utf8.csv")
        kwargs = {"delimiter": ","}
        records = io.read_csv(filepath, **kwargs)
        assert self.row1 == next(records)


class TestInput:
    """Unit tests for reading files."""

    def setup_method(self):
        self.cls_initialized = False
        self.sheet0 = {
            "sparse_data": "Iñtërnâtiônàližætiøn",
            "some_date": "1982-05-04",
            "some_value": "234.0",
            "unicode_test": "Ādam",
        }

        self.sheet0_alt = {
            "sparse_data": "Iñtërnâtiônàližætiøn",
            "some_date": "05/04/82",
            "some_value": "234",
            "unicode_test": "Ādam",
        }

        self.sheet1 = {
            "boolean": "False",
            "date": "1915-12-31",
            "datetime": "1915-12-31",
            "float": "41800000.01",
            "integer": "164.0",
            "text": "Chicago Tribune",
            "time": "00:00:00",
        }

    def test_newline_json(self):  # pylint: disable=R0201
        """Test for reading newline delimited JSON files."""
        expected = {
            "sepal_width": "3.5",
            "petal_width": "0.2",
            "species": "Iris-setosa",
            "sepal_length": "5.1",
            "petal_length": "1.4",
        }

        filepath = p.join(io.DATA_DIR, "iris.csv")
        records = io.read_csv(filepath)
        json = cv.records2json(records, newline=True)
        assert expected == loads(next(json))

        filepath = p.join(io.DATA_DIR, "newline.json")
        records = io.read_json(filepath, newline=True)
        assert {"a": 2, "b": 3} == next(records)

    def test_xls(self):
        """Test for reading excel files."""
        filepath = p.join(io.DATA_DIR, "test.xlsx")
        records = io.read_xls(filepath, sanitize=True, sheet=0)
        assert self.sheet0 == next(records)

        records = io.read_xls(filepath, sanitize=True, sheet=1)
        assert self.sheet1 == next(records)

        kwargs = {"first_row": 1, "first_col": 1}
        records = io.read_xls(filepath, sanitize=True, sheet=2, **kwargs)
        assert self.sheet0 == next(records)

        records = io.read_xls(filepath, sanitize=True, sheet=3, **kwargs)
        assert self.sheet1 == next(records)

    @pytest.mark.parametrize("filename", ["test.xls", "test.xlsx"])
    def test_xls_cell_types(self, filename: str) -> None:
        """Test that xls and xlsx cells are formatted the same way."""
        filepath = p.join(io.DATA_DIR, filename)
        records = list(io.read_xls(filepath, sheet=1))
        assert self.sheet1 == records[0]

        # datetimes keep their time part (midnight datetimes are dates)
        assert records[1]["datetime"] == "1943-12-31 14:57:13"
        records = io.read_xls(filepath, sheet=1, dt_format="%Y%m%dT%H%M")
        assert next(records)["datetime"] == "1915-12-31"
        assert next(records)["datetime"] == "19431231T1457"
        records = list(io.read_xls(filepath, sheet=1))

        # whole numbers are floats even when stored as ints (as in xls files)
        assert records[2]["integer"] == "40.0"
        assert records[2]["float"] == "1.0"

        # trailing empty cells are dropped unless `pad_rows` is set
        assert "empty_column" not in records[0]
        records = io.read_xls(filepath, sheet=1, pad_rows=True)
        assert {**self.sheet1, "empty_column": ""} == next(records)

    @pytest.mark.parametrize(
        "value,expected",
        [
            (True, "True"),
            (164, "164.0"),
            (0.44, "0.44"),
            (datetime(1943, 12, 31, 14, 57, 13), "1943-12-31 14:57:13"),
            (datetime(1943, 12, 31), "1943-12-31"),
            (date(1943, 12, 31), "1943-12-31"),
            (time(4, 14), "04:14:00"),
            (timedelta(hours=4, minutes=14), "04:14:00"),
            (timedelta(days=1, hours=12), "36:00:00"),
            (timedelta(hours=100, seconds=5.9), "100:00:05"),
            (timedelta(0), "00:00:00"),
            (timedelta(minutes=-90), "-01:30:00"),
            ("text", "text"),
        ],
    )
    def test_format_cell(self, value: io.CellValue, expected: str) -> None:
        """Test formatting xls/xlsx cell values as strings."""
        assert expected == io._format_cell(value)

    @pytest.mark.parametrize(
        "duration_format,expected",
        [
            ("{days}d {hours}h {minutes}m", "1d 12h 30m"),
            ("{sign}{total_hours}:{minutes:02d}", "36:30"),
        ],
    )
    def test_format_cell_duration_format(
        self, duration_format: str, expected: str
    ) -> None:
        """Test formatting durations with a custom format."""
        value = timedelta(days=1, hours=12, minutes=30)
        assert expected == io._format_cell(value, duration_format=duration_format)

    @pytest.mark.parametrize("opener", ["path", "rb", "BytesIO"])
    def test_get_sheet(self, opener: str) -> None:
        """Test opening a sheet of an xls/xlsx file."""
        filepath = p.join(io.DATA_DIR, "test.xlsx")

        if opener == "path":
            sheet = io.get_sheet(filepath, 1)
        else:
            with open(filepath, "rb") as f:
                fobj = f if opener == "rb" else BytesIO(f.read())
                sheet = io.get_sheet(fobj, 1)

        assert sheet.name == "sheet1"
        values = [v for i, v in io.sanitize_sheet(sheet) if i == 1]
        assert values[:3] == ["Chicago Tribune", "1915-12-31", "164.0"]

    @pytest.mark.parametrize(
        "kwargs,warns",
        [
            ({"time_format": "%H.%M"}, True),
            ({"time_format": "%H.%M", "duration_format": "{total_hours}h"}, False),
            ({}, False),
        ],
    )
    def test_xls_duration_time_format_warning(
        self, kwargs: dict[str, Any], warns: bool
    ) -> None:
        """Test warning when `time_format` may be expected to format durations."""

        class Sheet:
            def to_python(self, **kwargs: Any) -> list[list[Any]]:
                return [["duration"], [timedelta(hours=1)], [timedelta(hours=2)]]

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            sheet = cast(CalamineSheet, Sheet())
            values = [v for i, v in io.sanitize_sheet(sheet, **kwargs)]

        msgs = [w for w in caught if "duration_format" in str(w.message)]
        assert len(msgs) == (1 if warns else 0)
        assert len(values) == 3

    @pytest.mark.parametrize("filename", ["test.xls", "test.xlsx"])
    def test_xls_formats(self, filename: str) -> None:
        """Test custom date, datetime, and time formats."""
        filepath = p.join(io.DATA_DIR, filename)
        kwargs = {"date_format": "%d/%m/%Y", "dt_format": "%Y%m%dT%H%M"}
        records = io.read_xls(filepath, sheet=1, time_format="%H.%M", **kwargs)
        next(records)
        record = next(records)
        assert record["date"] == "31/12/1943"
        assert record["datetime"] == "19431231T1457"
        assert record["time"] == "14.57"

    def test_xls_no_header(self) -> None:
        """Test reading xls files without a header row."""
        filepath = p.join(io.DATA_DIR, "test.xls")
        records = io.read_xls(filepath, has_header=False)
        assert next(records)["column_1"] == "Some Date"
        assert next(records) == {
            "column_1": "1982-05-04",
            "column_2": "Iñtërnâtiônàližætiøn",
            "column_3": "234.0",
            "column_4": "Ādam",
            "column_5": " ",
        }

    @pytest.mark.parametrize(
        "kwargs,expected",
        [
            ({"first_row": 1}, ["US", "UK", "FR"]),
            ({"first_row": 1, "last_row": 2}, ["US", "UK"]),
            ({"first_row": 1, "last_row": -1}, ["US", "UK"]),
            ({"first_row": 2, "has_header": False}, ["US", "UK", "FR"]),
        ],
    )
    def test_xls_rows(self, kwargs: dict[str, Any], expected: list[str]) -> None:
        """Test skipping rows above `first_row` and stopping at `last_row`."""
        filepath = p.join(io.DATA_DIR, "headers.xlsx")
        records = io.read_xls(filepath, sheet=0, **kwargs)
        key = "column_1" if "has_header" in kwargs else "country"
        assert expected == [r[key] for r in records]

    def test_xls_non_text_headers(self) -> None:
        """Test reading headers that are numbers or dates."""
        filepath = p.join(io.DATA_DIR, "headers.xlsx")
        expected = {"country": "US", "2019": "1.0", "2.5": "2.0", "2020-01-31": "3.0"}
        assert expected == next(io.read_xls(filepath, sheet=1))

        # e.g., when `first_row` points to a row of data
        filepath = p.join(io.DATA_DIR, "test.xls")
        records = io.read_xls(filepath, first_row=1, first_col=1)
        assert {"Iñtërnâtiônàližætiøn": "", "234": "100.0", "Ādam": ""} == next(records)

    @pytest.mark.parametrize(
        "kwargs,expected",
        [
            ({}, {"Name": "c", "name": "b", "value": "1.0"}),
            (
                {"dedupe": True},
                {"Name": "a", "name": "b", "Name_2": "c", "value": "1.0"},
            ),
            (
                {"dedupe": True, "sanitize": True},
                {"name": "a", "name_2": "b", "name_3": "c", "value": "1.0"},
            ),
        ],
    )
    def test_xls_dedupe(
        self, kwargs: dict[str, bool], expected: dict[str, str]
    ) -> None:
        """Test deduplicating header names."""
        filepath = p.join(io.DATA_DIR, "headers.xlsx")
        assert expected == next(io.read_xls(filepath, sheet=2, **kwargs))

    @pytest.mark.parametrize("filename", ["date1900.xlsx", "date1904.xlsx"])
    def test_xls_date_systems(self, filename: str) -> None:
        """Test reading workbooks that use the 1900 or 1904 date system."""
        filepath = p.join(io.DATA_DIR, filename)
        assert {"date": "1982-05-04"} == next(io.read_xls(filepath))

    def test_xls_uncommon_cells(self) -> None:
        """Test reading error, duration, percent, and negative number cells."""
        filepath = p.join(io.DATA_DIR, "cell_types.xlsx")
        assert next(io.read_xls(filepath)) == {
            "error": "",
            "short_duration": "04:14:00",
            "long_duration": "36:00:00",
            "percent": "0.25",
            "negative": "-3.0",
        }

    def test_sanitize_sheet_mode(self) -> None:
        """Test that `sanitize_sheet`'s `mode` is deprecated."""
        sheet = io.get_sheet(p.join(io.DATA_DIR, "test.xls"))

        with pytest.warns(DeprecationWarning, match="`mode` is ignored"):
            values = [v for i, v in io.sanitize_sheet(sheet, 0) if i == 1]

        assert values[0] == "1982-05-04"

    @pytest.mark.parametrize("kwarg", ["encoding", "on_demand"])
    def test_xls_ignored_kwargs(self, kwarg: str) -> None:
        """Test that ignored xls kwargs are deprecated."""
        filepath = p.join(io.DATA_DIR, "test.xls")

        with pytest.warns(DeprecationWarning, match=f"`{kwarg}` is ignored"):
            records = io.read_xls(filepath, sanitize=True, **{kwarg: "utf-8"})
            assert self.sheet0 == next(records)

    def test_xls_no_deprecation_warning(self, recwarn: pytest.WarningsRecorder) -> None:
        """Test that reading xls files without ignored kwargs doesn't warn."""
        filepath = p.join(io.DATA_DIR, "test.xls")
        assert self.sheet0 == next(io.read_xls(filepath, sanitize=True))
        assert not [w for w in recwarn if w.category is DeprecationWarning]

    @pytest.mark.parametrize("filename", ["test.xls", "test.xlsx"])
    @pytest.mark.parametrize("opener", ["r", "rb", "r+b", "BytesIO"])
    def test_xls_file_objects(self, filename: str, opener: str) -> None:
        """Test reading xls/xlsx files from file like objects."""
        filepath = p.join(io.DATA_DIR, filename)

        if opener == "BytesIO":
            with open(filepath, "rb") as f:
                fobj = BytesIO(f.read())
        else:
            fobj = open(filepath, opener)

        with fobj:
            records = io.read_xls(fobj, sanitize=True, sheet=0)
            assert self.sheet0 == next(records)

    def test_csv(self):
        """Test for reading csv files."""
        filepath = p.join(io.DATA_DIR, "no_header_row.csv")
        records = io.read_csv(filepath, has_header=False)
        expected = {"column_1": "1", "column_2": "2", "column_3": "3"}
        assert expected == next(records)

        filepath = p.join(io.DATA_DIR, "test_bad.csv")
        kwargs = {"sanitize": True, "first_row": 1, "first_col": 1}
        records = io.read_csv(filepath, **kwargs)
        assert self.sheet0_alt == next(records)

        filepath = p.join(io.DATA_DIR, "fixed_w_header.txt")
        widths = [0, 18, 29, 33, 38, 50]
        records = io.read_fixed_fmt(filepath, widths, has_header=True)
        expected = {
            "News Paper": "Chicago Reader",
            "Founded": "1971-01-01",
            "Int": "40",
            "Bool": "True",
            "Float": "1.0",
            "Timestamp": "04:14:001971-01-01T04:14:00",
        }

        assert expected == next(records)

    def test_csv_last_row(self):
        """Test for reading csv files with last_row option."""
        filepath = p.join(io.DATA_DIR, "iris.csv")
        expected = {
            "sepal_width": "3.5",
            "petal_width": "0.2",
            "species": "Iris-setosa",
            "sepal_length": "5.1",
            "petal_length": "1.4",
        }

        records = list(io.read_csv(filepath))
        assert expected == records[0]
        assert 150 == len(records)

        records = list(io.read_csv(filepath, last_row=10))
        assert expected == records[0]
        assert 10 == len(records)

        records = list(io.read_csv(filepath, last_row=-50))
        assert expected == records[0]
        assert 100 == len(records)

    def test_dbf(self):  # pylint: disable=R0201
        """Test for reading dbf files."""
        filepath = p.join(io.DATA_DIR, "test.dbf")

        with open(filepath, "rb") as f:
            records = io.read_dbf(f, sanitize=True)
            expected = {
                "awater10": 12416573076,
                "aland10": 71546663636,
                "intptlat10": "+47.2400052",
                "lsad10": "C2",
                "cd111fp": "08",
                "namelsad10": "Congressional District 8",
                "funcstat10": "N",
                "statefp10": "27",
                "cdsessn": "111",
                "mtfcc10": "G5200",
                "geoid10": "2708",
                "intptlon10": "-092.9323194",
            }

            assert expected == next(records)

    @pytest.mark.parametrize(
        "mode,encoding,position",
        [("r", "latin-1", 0), ("rb", None, 100), ("rb", None, 0)],
    )
    def test_dbf_file_objects(
        self, mode: str, encoding: str | None, position: int
    ) -> None:
        """Test reading dbf file objects in any mode, position, or with `load`."""
        filepath = p.join(io.DATA_DIR, "test.dbf")

        with open(filepath, mode, encoding=encoding) as f:
            f.seek(position)
            records = list(io.read_dbf(f, sanitize=True, load=True))

        assert len(records) == 8
        assert records[0]["geoid10"] == "2708"

    def test_dbf_attributes(self) -> None:
        """Test the attributes of a dbf table."""
        with open(p.join(io.DATA_DIR, "test.dbf"), "rb") as f:
            table = dbf.DBF2(f)

        assert table.name == "test"
        assert str(table.date) == "2010-12-03"
        assert table.encoding == "ascii"
        assert len(table.field_names) == 12

        with pytest.raises(AttributeError):
            getattr(table, "nonexistent")

    def test_dbf_ignorecase(self, tmp_path: Path) -> None:
        """Test finding dbf files regardless of their file name's case."""
        shutil.copy(p.join(io.DATA_DIR, "test.dbf"), tmp_path / "TEST.DBF")
        records = io.read_dbf(str(tmp_path / "test.dbf"))
        assert next(records)["GEOID10"] == "2708"

        with open(tmp_path / "TEST.DBF", "rb") as f:
            assert next(io.read_dbf(f))["GEOID10"] == "2708"

    def test_dbf_errors(self, tmp_path: Path) -> None:
        """Test reading missing files, BytesIO objects, and unknown kwargs."""
        filepath = p.join(io.DATA_DIR, "test.dbf")

        with pytest.raises(DBFNotFound):
            next(io.read_dbf(str(tmp_path / "missing.dbf")))

        with pytest.raises(TypeError):
            with open(filepath, "rb") as f:
                next(io.read_dbf(BytesIO(f.read())))

        with pytest.raises(TypeError):
            next(io.read_dbf(filepath, bogus=True))

        with pytest.raises(TypeError):
            with open(filepath, "rb") as f:
                next(io.read_dbf(f, bogus=True))

    def test_html_empty_table(self) -> None:
        """Test reading an html table without rows."""
        assert [] == list(io.read_html(StringIO("<table></table>")))

    def test_mdb(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Test reading an mdb table via (faked) mdbtools."""

        class Process:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                self.stdout = StringIO("Name,Value\nalpha,1\nbeta,2\n")

        monkeypatch.setattr(io, "check_output", lambda args: b"table1\n")
        monkeypatch.setattr(io, "Popen", Process)
        records = io.read_mdb("file.mdb", sanitize=True)
        expected = [{"name": "alpha", "value": "1"}, {"name": "beta", "value": "2"}]
        assert expected == list(records)

    @pytest.mark.parametrize(
        ("encoding", "expected"),
        [
            (None, [{"Nam�e": "caf�", "Value": "ok"}]),
            ("cp1252", [{"Namÿe": "café", "Value": "ok"}]),
        ],
    )
    def test_mdb_export_encoding(
        self, monkeypatch: pytest.MonkeyPatch, encoding: str | None, expected: list
    ) -> None:
        """Test decoding invalid bytes in the header and data of an export."""
        popen = io.Popen

        def export(_: list, **kwargs: Any) -> Any:
            code = r"sys.stdout.buffer.write(b'Nam\xffe;Value\ncaf\xe9;ok\n')"
            return popen([sys.executable, "-c", "import sys; " + code], **kwargs)

        monkeypatch.setattr(io, "check_output", lambda args: b"table1\n")
        monkeypatch.setattr(io, "Popen", export)
        records = io.read_mdb("file.mdb", encoding=encoding, delimiter=";")
        assert expected == list(records)

    @pytest.mark.skipif(
        not shutil.which("mdb-tables") or not shutil.which("mdb-export"),
        reason="mdbtools is not installed",
    )
    def test_mdb_binary_data(self) -> None:
        """Test a generated MDB whose OLE payload contains invalid UTF-8 bytes."""
        filepath = p.join(io.DATA_DIR, "encoded.mdb")
        assert list(io.read_mdb(filepath, table="Sample")) == [
            {"Name": "café", "Payload": "��A"}
        ]

    def test_mdb_without_mdbtools(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Test reading an mdb file when mdbtools isn't installed."""

        def check_output(args: list[str]) -> bytes:
            raise OSError

        monkeypatch.setattr(io, "check_output", check_output)
        assert [None] == list(io.read_mdb("file.mdb"))

    def test_vertical_table(self):  # pylint: disable=R0201
        """Test for reading a vertical html table."""
        filepath = p.join(io.DATA_DIR, "vertical_table.html")
        records = io.read_html(filepath, vertical=True)
        assert "See IBM products" == next(records)["Products"]
        records = io.read_html(filepath, vertical=True, table=2)

        with pytest.raises(StopIteration):
            next(records)

    @pytest.mark.parametrize("parser", ["lxml", "html.parser"])
    def test_excel_html_export(self, parser, monkeypatch):
        """Test for reading an html table exported from excel."""
        if parser == "lxml":
            pytest.importorskip("lxml")

        beautiful_soup = io.BeautifulSoup
        used_parsers = []

        def parse(markup, features):
            if parser == "html.parser" and features != parser:
                raise io.FeatureNotFound(features)

            used_parsers.append(features)
            return beautiful_soup(markup, features)

        monkeypatch.setattr(io, "BeautifulSoup", parse)
        filepath = p.join(io.DATA_DIR, "test.htm")
        records = io.read_html(filepath, sanitize=True, first_row_as_header=True)

        expected = {
            "sparse_data": "Iñtërnâtiônàližætiøn",
            "some_date": "05/04/82",
            "some_value": "234",
            "unicode_test": "Ādam",
        }

        assert expected == next(records)
        assert used_parsers == [parser]

    def test_get_reader(self):  # pylint: disable=R0201
        """Test for reading a file via the reader selector."""
        assert callable(io.get_reader("csv"))

        with pytest.raises(KeyError):
            io.get_reader("")

    def test_opened_files(self):
        """Test for reading open files."""
        filepath = p.join(io.DATA_DIR, "test.csv")

        with open(filepath, encoding="utf-8") as f:
            records = io.read_csv(f, sanitize=True)  # pylint: disable=W0212
            assert self.sheet0_alt == next(records)

        f = open(filepath, encoding="utf-8")

        try:
            records = io.read_csv(f, sanitize=True)
            assert self.sheet0_alt == next(records)
        finally:
            f.close()

        f = open(filepath, encoding="utf-8", newline=None)

        try:
            records = io.read_csv(f, sanitize=True)
            assert self.sheet0_alt == next(records)
        finally:
            f.close()

        filepath = p.join(io.DATA_DIR, "test.xlsx")

        with open(filepath, "r+b") as f:
            records = io.read_xls(f, sanitize=True, sheet=0)
            assert self.sheet0 == next(records)

        f = open(filepath, "r+b")

        try:
            records = io.read_xls(f, sanitize=True, sheet=0)
            assert self.sheet0 == next(records)
        finally:
            f.close()

    def test_reencode(self):
        file_ = p.join(io.DATA_DIR, "utf16_big.csv")

        with open(file_, encoding="utf-16-be") as f:
            utf8_f = io.reencode(f, remove_BOM=True)
            assert b"a,b,c" == next(utf8_f).strip()
            assert b"1,2,3" == next(utf8_f).strip()
            assert "4,5,ʤ".encode() == next(utf8_f)

    @pytest.mark.parametrize("linesep", ["\n", "\r\n"])
    @pytest.mark.parametrize("binary", [False, True])
    def test_reencode_newline_independent_of_platform(
        self, monkeypatch, linesep, binary
    ):
        monkeypatch.setattr(os, "linesep", linesep)
        content = "a,b,c\n1,2,3\n4,5,ʤ"
        stream = BytesIO(content.encode("utf-16-be")) if binary else StringIO(content)
        encoded = io.reencode(stream, fromenc="utf-16-be")
        assert list(encoded) == [b"a,b,c\n", b"1,2,3\n", "4,5,ʤ".encode()]


class TestUrlopen:
    """Unit tests for reading files with urlopen."""

    def setup_method(self):
        self.cls_initialized = False
        self.utf8_row = {"a": "4", "b": "5", "c": "ʤ"}
        self.latin_row = {"a": "4", "b": "5", "c": "©"}

    def test_urlopen_utf8(self):
        """Test for reading utf-8 files."""
        filepath = p.join(io.DATA_DIR, "utf8.csv")

        with closing(urlopen(Path(filepath).as_uri())) as response:
            f = response.fp
            records = io.read_csv(f)
            row = next(it.islice(records, 1, 2))
            assert self.utf8_row == row

    def test_urlopen_latin1(self):
        """Test for reading latin-1 files."""
        filepath = p.join(io.DATA_DIR, "latin1.csv")

        with closing(urlopen(Path(filepath).as_uri())) as response:
            f = response.fp
            records = io.read_csv(f, encoding="latin-1")
            row = next(it.islice(records, 1, 2))
            assert self.latin_row == row

    # def test_urlopen_remote(self):
    #     """Test for reading remote web files"""
    #     filepath = 'https://opendata.co.ke...'
    #     response = urlopen('file://{}'.format(filepath))
    #     records = io.read_csv(response.fp)
    #     assert_equal({}, next(records))


class TestBytes:
    """Unit tests for reading byte streams."""

    def setup_method(self):
        self.cls_initialized = False

        self.row1 = {"a": "1", "b": "2", "c": "3"}
        self.row2 = {"a": "4", "b": "5", "c": "ʤ"}

        self.sheet0_alt = {
            "sparse_data": "Iñtërnâtiônàližætiøn",
            "some_date": "05/04/82",
            "some_value": "234",
            "unicode_test": "Ādam",
        }

    def test_bytes_io(self):
        """Test for reading BytesIO."""
        with open(p.join(io.DATA_DIR, "utf8.csv"), "rb") as f:
            b = BytesIO(f.read())
            records = io.read_csv(b, sanitize=True)
            assert self.row1 == next(records)
            assert self.row2 == next(records)

    def test_bytes(self):
        """Test for reading bytes mode opened file."""
        with open(p.join(io.DATA_DIR, "test.csv"), "rb") as f:
            records = io.read_csv(f, sanitize=True)
            assert self.sheet0_alt == next(records)


class TestGeoJSON:
    """Unit tests for reading GeoJSON."""

    def setup_method(self):
        self.cls_initialized = False
        self.bbox = [
            -70.0624999987871,
            12.595833309901533,
            -70.0208333321201,
            12.637499976568533,
        ]

        self.filepath = p.join(io.DATA_DIR, "test.geojson")
        names = ["test", "line", "polygon"]
        fname = "{}.geojson"
        self.filepaths = [p.join(io.DATA_DIR, fname.format(n)) for n in names]

    def test_geojson(self):
        """Test for reading GeoJSON files."""
        expected = {
            "id": 6635402,
            "iso3": "ABW",
            "bed_prv_pr": Decimal("0.003"),
            "ic_mhg_cr": Decimal("0.0246"),
            "bed_prv_cr": 0,
            "type": "Point",
            "lon": Decimal("-70.0624999987871"),
            "lat": Decimal("12.637499976568533"),
        }

        records = io.read_geojson(self.filepath)
        record = next(records)
        assert expected == record

        for record in records:
            assert "id" in record
            assert record["lon"] == record["lon"]
            assert record["lat"] == record["lat"]

    def test_geojson_with_key(self):
        """Test for reading GeoJSON files with a key."""
        for filepath in self.filepaths:
            records = io.read_geojson(filepath)
            f = cv.records2geojson(records, key="id")
            geojson = loads(f.read())

            assert "FeatureCollection" == geojson["type"]
            assert "crs" in geojson
            assert self.bbox == geojson["bbox"]
            assert geojson["features"]

            for feature in geojson["features"]:
                assert "Feature" == feature["type"]
                assert "id" in feature
                assert 2 <= len(feature["properties"])

                geometry = feature["geometry"]

                if geometry["type"] == "Point":
                    assert 2 == len(geometry["coordinates"])
                elif geometry["type"] == "LineString":
                    assert 2 == len(geometry["coordinates"][0])
                elif geometry["type"] == "Polygon":
                    assert 2 == len(geometry["coordinates"][0][0])

    def test_geojson_with_crs(self):
        """Test for reading GeoJSON files with CRS."""
        records = io.read_geojson(self.filepath)
        f = cv.records2geojson(records, crs="EPSG:4269")
        geojson = loads(f.read())

        assert "crs" in geojson
        assert "name" == geojson["crs"]["type"]
        assert "EPSG:4269" == geojson["crs"]["properties"]["name"]


class TestOutput:
    """Unit tests for writing files."""

    @responses.activate  # pylint: disable=E1101
    def test_write(self):  # pylint: disable=R0201
        """Test for writing to a file."""
        url = "http://google.com"
        body = '<!doctype html><html itemtype="http://schema.org/page">'
        content1 = StringIO("Iñtërnâtiônàližætiøn")
        assert 20 == io.write(StringIO(), content1)
        content1.seek(0)
        with TemporaryFile() as tf:
            assert 20 == io.write(tf, content1)

        content2 = io.IterStringIO(iter("Hello World"))
        with TemporaryFile() as tf:
            assert 12 == io.write(tf, content2, chunksize=2)

        # pylint: disable=E1101
        responses.add(responses.GET, url=url, body=body)
        r = requests.get(url, stream=True)  # pylint: disable=C0103
        with TemporaryFile() as tf:
            assert 55 == io.write(tf, r.iter_content)
