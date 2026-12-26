#!/usr/bin/env python
# vim: sw=4:ts=4:expandtab

"""Provides methods for reading/writing/processing tabular formatted files.

Examples:
    basic usage::

        >>> from meza.io import read_csv
        >>>
        >>> path = p.join(DATA_DIR, 'test.csv')
        >>> csv_records = read_csv(path)
        >>> csv_header = next(csv_records).keys()
        >>> next(csv_records)['Some Value'] == '100'
        True
"""

from __future__ import annotations

import itertools as it
import hashlib
import json
import os
import re
import sqlite3
import sys
import warnings

from os import PathLike, path as p
from datetime import date, datetime, time, timedelta
from mmap import mmap, ACCESS_READ
from collections import deque
from subprocess import check_output, check_call, Popen, PIPE, CalledProcessError
from http import client
from csv import Error as csvError
from functools import partial
from codecs import getincrementalencoder, iterdecode, StreamReader
from itertools import zip_longest
from math import inf
from typing import IO, Any, Union, cast
from collections.abc import Callable, Iterable, Iterator

import yaml
import pygogo as gogo

from bs4 import BeautifulSoup, FeatureNotFound
from ijson import items
from chardet.universaldetector import UniversalDetector
from python_calamine import CalamineSheet, CalamineWorkbook
from io import StringIO, TextIOBase, BytesIO, UnsupportedOperation

from . import fntools as ft, process as pr, unicsv as csv, dbf, ENCODING, BOM, DATA_DIR

# pylint: disable=C0103
logger = gogo.Gogo(__name__, monolog=True, verbose=True).logger

# pylint: disable=C0103
encode = lambda iterable: (s.encode(ENCODING) for s in iterable)
chain = lambda iterable: it.chain.from_iterable(iterable or [])

NEWLINES = {b"\n", b"\r", b"\r\n", "\n", "\r", "\r\n"}

# A `python-calamine` cell value
CellValue = Union[bool, int, float, str, date, datetime, time, timedelta]

# An xls/xlsx file path, file, or file like object
XlsSource = Union[str, "PathLike[str]", IO[bytes], IO[str]]

# Excel's `[h]:mm:ss` duration format, i.e., hours don't roll over into days
DURATION_FORMAT: str = "{sign}{total_hours:02d}:{minutes:02d}:{seconds:02d}"

# `read_xls` kwargs that are ignored, and what to do instead
IGNORED_XLS_KWARGS: dict[str, str] = {
    "encoding": (
        "The file's own encoding is always used. If an old xls file decodes "
        "incorrectly, re-save it as xlsx."
    ),
    "on_demand": "Sheets are always loaded on demand.",
}


def groupby_line(iterable):
    return it.groupby(iterable, lambda s: s not in NEWLINES)


class IterStringIO(TextIOBase):
    """A lazy StringIO that reads a generator of strings.

    https://stackoverflow.com/a/32020108/408556
    https://stackoverflow.com/a/20260030/408556
    """

    # pylint: disable=super-init-not-called
    def __init__(self, iterable=None, bufsize=4096, decode=False, **_):
        r"""IterStringIO constructor.

        Kwargs:
            iterable (Seq[str]): Iterable of strings or bytes
            bufsize (Int): Buffer size for seeking
            decode (bool): Decode the text into a string (default: False)

        Examples:
            >>> StringIO(iter('Hello World')).read(5)  # doctest: +ELLIPSIS
            Traceback (most recent call last):
            TypeError:...
            >>> IterStringIO(iter('Hello World')).read(5)
            b'Hello'
            >>> i = IterStringIO(iter('one\ntwo\n'))
            >>> list(next(i.lines)) == [b'o', b'n', b'e']
            True
            >>> decoded = IterStringIO(iter('Hello World'), decode=True)
            >>> decoded.read(5) == 'Hello'
            True
        """
        iterable = iterable if iterable else []
        chained = chain(iterable)
        self.iter = encode(chained)
        self.decode = decode
        self.bufsize = bufsize

        # Not sure why I used bytearray here... maybe it was to be able to read
        # by `num` of bytes??
        self.last = deque(bytearray(), self.bufsize)
        self.pos = 0

    def __next__(self):
        return self._read(next(self.lines))

    def __iter__(self):
        return self

    @property
    def lines(self):
        """Reads all the lines of content."""
        # TODO: what about a csv with embedded newlines?
        groups = groupby_line(self.iter)
        return (g for k, g in groups if k)

    def _read(self, iterable, num=None, newline=True):
        """Helper method used to read content."""
        content = it.islice(iterable, num) if num else iterable

        byte = ft.byte(content)
        self.last.extend(byte)
        self.pos += num or len(byte)

        if newline:
            self.last.append(os.linesep)

        return byte.decode(ENCODING) if self.decode else bytes(byte)

    def write(self, iterable):
        """Writes the content."""
        chained = chain(iterable)
        self.iter = it.chain(self.iter, encode(chained))

    def read(self, num=None):
        """Reads the content."""
        return self._read(self.iter, num, newline=False)

    def readline(self, num=None):
        """Reads a line of content."""
        return self._read(next(self.lines), num)

    def readlines(self):
        """Reads all the lines of content."""
        return map(self._read, self.lines)

    def seek(self, num):
        """Goes to a specific position within a file."""
        next_pos = self.pos + 1
        beg_buf = max([0, self.pos - self.bufsize])

        if num <= beg_buf:
            self.iter = it.chain(self.last, self.iter)
            self.last = deque([], self.bufsize)
        elif self.pos > num > beg_buf:
            extend = [self.last.pop() for _ in range(self.pos - num)]
            self.iter = it.chain(reversed(extend), self.iter)
        elif num == self.pos:
            pass
        elif num == next_pos:
            self.last.append(next(self.iter))
        elif num > next_pos:
            pos = num - self.pos
            [self.last.append(x) for x in it.islice(self.iter, 0, pos)]

        self.pos = beg_buf if num < beg_buf else num

    def tell(self):
        """Gets the current position within a file."""
        return self.pos


_LINE_RE = re.compile(r"[^\r\n]*(?:\r\n|\n|\r)")


def _decode_stream(f, fromenc):
    """Yield decoded text chunks from a binary or text iterable."""
    it_f = iter(f)
    first = next(it_f, None)

    if first is not None:
        chained = it.chain([first], it_f)
        source = iterdecode(chained, fromenc) if isinstance(first, bytes) else chained
        yield from source


def _iter_decoded_lines(f, fromenc, strip_bom):
    """Decode chunks from a stream and yield lines with their original endings."""
    pending = ""

    for chunk in _decode_stream(f, fromenc):
        if strip_bom and chunk:
            strip_bom = False
            chunk = chunk[len(BOM) :] if chunk.startswith(BOM) else chunk

        buf = pending + chunk
        trailing_cr = buf.endswith("\r")
        body = buf[:-1] if trailing_cr else buf
        pos = 0

        for match in _LINE_RE.finditer(body):
            yield match.group(0)
            pos = match.end()

        pending = body[pos:] + ("\r" if trailing_cr else "")

    if pending:
        yield pending


class Reencoder(StreamReader):
    """Recodes a file like object from one encoding to another."""

    def __init__(self, f, fromenc=ENCODING, toenc=ENCODING, **kwargs):
        r"""Reencoder constructor.

        Args:
            f (obj): File-like object

        Kwargs:
            fromenc (str): The input encoding.
            toenc (str): The output encoding.
            remove_BOM (bool): Remove Byte Order Marker (default: False)
            decode (bool): Decode the text into a string (default: False)

        Examples:
            >>> encoding = 'utf-16-be'
            >>> eff = p.join(DATA_DIR, 'utf16_big.csv')
            >>>
            >>> with open(eff, 'rb') as f:
            ...     reenc = Reencoder(f, encoding)
            ...     first = reenc.readline(keepends=False)
            ...     first.decode('utf-8') == '\ufeffa,b,c'
            ...     reenc.readlines()[1].decode('utf-8') == '4,5,ʤ'
            True
            True
            >>> with open(eff, 'rb') as f:
            ...     reenc = Reencoder(f, encoding, decode=True)
            ...     reenc.readline(keepends=False) == '\ufeffa,b,c'
            True
            >>> with open(eff, encoding=encoding) as f:
            ...     reenc = Reencoder(f, remove_BOM=True)
            ...     reenc.readline(keepends=False) == b'a,b,c'
            ...     reenc.readline() == b'1,2,3\n'
            ...     reenc.readline().decode('utf-8') == '4,5,ʤ'
            True
            True
            True
        """
        self._source = f
        self.fileno = f.fileno
        decode = bool(kwargs.get("decode"))
        self.binary = not decode
        self._encoder = None if decode else getincrementalencoder(toenc)()
        self._buf = ""
        self._lines = _iter_decoded_lines(f, fromenc, bool(kwargs.get("remove_BOM")))
        self.stream = cast(Any, self._lines)

    def _encode(self, text, final=False):
        if self._encoder is not None:
            # a BOM-writing encoder would turn empty text into a lone BOM
            text = self._encoder.encode(text, final=final) if text else b""

        return text

    def _take_line(self):
        if self._buf:
            line = self._buf
            self._buf = ""
        else:
            line = next(self._lines, "")

        return line

    def __next__(self) -> Any:
        line = self._take_line()

        if not line:
            raise StopIteration

        return self._encode(line)

    def __iter__(self):
        return self

    def read(self, n=None):
        if n is None or n < 0:
            text = self._buf + "".join(self._lines)
            self._buf = ""
            final = True
        elif n == 0:
            text = ""
            final = False
        else:
            while len(self._buf) < n:
                chunk = next(self._lines, "")

                if not chunk:
                    break

                self._buf += chunk

            text = self._buf[:n]
            self._buf = self._buf[n:]
            final = False

        return self._encode(text, final=final)

    def readline(self, n=None, keepends=True):
        line = self._take_line()

        if n is not None and n >= 0 and len(line) > n:
            self._buf = line[n:]
            line = line[:n]

        if not keepends:
            line = line.rstrip("\r\n")

        return self._encode(line)

    def readlines(self, sizehint=None):
        return list(self)

    def close(self):
        self._source.close()

    def __exit__(self, *args):
        self.close()

    def tell(self):
        pass

    def reset(self):
        pass


class BytesError(ValueError):
    pass


def patch_http_response_read(func):
    """Patches httplib to read poorly encoded chunked data.

    https://stackoverflow.com/a/14206036/408556
    """

    def inner(*args):
        """Inner."""
        try:
            response = func(*args)
        except client.IncompleteRead as err:
            response = err.partial

        return response

    return inner


client.HTTPResponse.read = patch_http_response_read(client.HTTPResponse.read)


def _remove_bom_from_dict(row, bom):
    """Removes a byte order marker (BOM) from a dict."""
    for k, v in row.items():
        try:
            if all([k, v, bom in k, bom in v]):
                yield (k.lstrip(bom), v.lstrip(bom))
            elif v and bom in v:
                yield (k, v.lstrip(bom))
            elif k and bom in k:
                yield (k.lstrip(bom), v)
            else:
                yield (k, v)
        except TypeError:
            yield (k, v)


def _remove_bom_from_list(row, bom):
    """Removes a byte order marker (BOM) from a list."""
    for pos, col in enumerate(row):
        try:
            if not pos and bom in col:
                yield col.lstrip(bom)
            else:
                yield col
        except TypeError:
            yield col


def _remove_bom_from_scalar(row, bom):
    """Removes a byte order marker (BOM) from a scalar."""
    try:
        bomless = row.lstrip(bom)
    except AttributeError:
        bomless = row

    return bomless


def is_listlike(item):
    """Determines if a scalar is listlike."""
    if hasattr(item, "keys"):
        listlike = False
    else:
        listlike = {"append", "next", "__reversed__"}.intersection(dir(item))

    return listlike


def remove_bom(row, bom):
    """Removes a byte order marker (BOM)."""
    if is_listlike(row):
        bomless = list(_remove_bom_from_list(row, bom))
    else:
        try:
            # pylint: disable=R0204
            bomless = dict(_remove_bom_from_dict(row, bom))
        except AttributeError:
            bomless = _remove_bom_from_scalar(row, bom)

    return bomless


def detect_encoding(f, verbose=False):
    """Detects a file's encoding.

    Args:
        f (obj): The file like object to detect.

    Kwargs:
        verbose (bool): Log the detection result (default: False).

    Returns:
        dict: The encoding result

    Examples:
        >>> filepath = p.join(DATA_DIR, 'test.csv')
        >>>
        >>> with open(filepath, 'rb') as f:
        ...     result = detect_encoding(f)
        ...     result == {'confidence': 0.99, 'language': '', 'encoding': 'utf-8'}
        True
    """
    pos = f.tell()
    detector = UniversalDetector()

    for line in f:
        detector.feed(line)

        if detector.done:
            break

    detector.close()
    f.seek(pos)

    if verbose:
        logger.debug("result %s", detector.result)

    return detector.result


def get_encoding(filepath):
    """Detects the encoding of a file path.

    Examples:
        >>> get_encoding(p.join(DATA_DIR, 'utf16_big.csv')) == 'UTF-16'
        True
    """
    with open(filepath, "rb") as f:
        encoding = detect_encoding(f)["encoding"]

    return encoding


def get_file_encoding(f, encoding=None, bytes_error=False):
    """Detects a file's encoding."""
    if not encoding and hasattr(f, "encoding"):
        encoding = f.encoding

    if not bytes_error:
        # Set the encoding to None so that we can detect the correct one.
        extra = (f" ({encoding})") if encoding else ""
        logger.warning("%s was opened with the wrong encoding%s", f, extra)
        encoding = None

    if not encoding:
        try:
            f.seek(0)
        except AttributeError:
            pass
        else:
            try:
                # See if we have bytes to avoid reopening the file
                encoding = detect_encoding(f)["encoding"]
            except UnicodeDecodeError:
                msg = "Incorrectly encoded file, reopening with bytes to detect"
                msg += " encoding"
                logger.warning(msg)
                f.close()
                encoding = get_encoding(f.name)
        finally:
            if hasattr(f, "name"):  # otherwise we can't reopen it
                f.close()

    if encoding:
        logger.debug("detected encoding: %s", encoding)

    return encoding


def sanitize_file_encoding(encoding):
    if encoding == "Windows-1252" and os.name == "posix":
        # based on my testing, when excel for mac saves a csv file as
        # 'Windows-1252', you have to open with 'mac-roman' in order
        # to properly read it
        new_encoding = "mac-roman"
        msg = "Detected a `Windows-1252` encoded file on a %s machine."
        msg += " Setting encoding to `%s` instead."
        logger.warning(msg, sys.platform, new_encoding)
    else:
        new_encoding = encoding

    return new_encoding


def is_binary(f):
    try:
        result = "b" in f.mode
    except AttributeError:
        result = isinstance(f, BytesIO)

    return result


def reopen(f, encoding):
    sanitized_encoding = sanitize_file_encoding(encoding)
    logger.debug("Reopening %s with encoding: %s", f, sanitized_encoding)

    try:
        decoded_f = open(f.name, encoding=sanitized_encoding)
    except AttributeError:
        f.seek(0)
        decoded_f = iterdecode(f, sanitized_encoding)

    return decoded_f


def _reread_any(
    f: Any,
    reader: Callable[..., Iterable[Any]],
    err: Exception,
    pos: int,
    recursed: bool,
    *args: Any,
    **kwargs: Any,
) -> Iterator[Any]:
    """Re-reads a file (for after detecting its proper encoding)."""
    encoding = kwargs.pop("encoding", None)

    if not recursed:
        bytes_error = isinstance(err, BytesError)
        encoding = get_file_encoding(f, encoding=encoding, bytes_error=bytes_error)

    if recursed or not encoding:
        logger.error("Unable to detect proper file encoding")
    else:
        decoded_f = reopen(f, encoding)

        try:
            rkwargs = pr.merge([kwargs, {"pos": pos, "recursed": True}])
            yield from _read_any(decoded_f, reader, *args, **rkwargs)
        finally:
            decoded_f.close()


def _read_any(f, reader, *args, pos=0, recursed=False, **kwargs):
    """Helper func to read a file or filepath."""
    last_row = kwargs.pop("last_row", None) or inf

    # https://github.com/jaraco/csv2ofx/commit/0560beb53d5db94506142298644a226b64c8a95f
    q = deque()

    try:
        if is_binary(f) and reader.__name__ != "writer":
            # only allow binary mode for writing files, not reading
            message = "%s was opened in bytes mode but isn't being written to"
            raise BytesError(message % f)

        for num, line in enumerate(reader(f, *args, **kwargs)):
            if last_row > num >= pos:
                yield line
                pos += 1
            elif last_row < 0:
                q.append(line)

                if (num >= abs(last_row)) and (num >= pos):
                    yield q.popleft()

                pos += 1

    except (UnicodeDecodeError, csvError, BytesError) as err:
        logger.warning(err)
        yield from _reread_any(f, reader, err, pos, recursed, *args, **kwargs)


def read_any(filepath, reader, mode="r", *args, **kwargs):
    """Reads a file or filepath.

    Args:
        filepath (str): The file path or file like object.
        reader (func): The processing function.
        args (Any): Positional arguments passed to the reader.

    Kwargs:
        mode (str): The file open mode (default: 'r').
        encoding (str): File encoding.

        last_row (int): Last row, use a negative value to count from the end (zero
            based, default: 0).

        kwargs (Any): Keyword arguments that are passed to the reader.

    See Also:
        - `meza.io.read_csv`
        - `meza.io.read_fixed_fmt`
        - `meza.io.read_json`
        - `meza.io.read_geojson`
        - `meza.io.write`
        - `meza.io.hash_file`

    Yields:
        scalar: Result of applying the reader func to the file.

    Examples:
        >>> filepath = p.join(DATA_DIR, 'test.csv')
        >>> reader = lambda f, **kw: (l.strip().split(',') for l in f)
        >>> result = read_any(filepath, reader, 'r')
        >>> next(result) == [
        ...     'Some Date',
        ...     'Sparse Data',
        ...     'Some Value',
        ...     'Unicode Test',
        ...     '',
        ... ]
        True
    """
    if hasattr(filepath, "read"):
        if is_binary(filepath):
            kwargs.setdefault("encoding", ENCODING)
        else:
            kwargs.pop("encoding", None)

        for line in _read_any(filepath, reader, *args, **kwargs):
            yield remove_bom(line, BOM)
    else:
        encoding = None if "b" in mode else kwargs.pop("encoding", ENCODING)

        with open(filepath, mode, encoding=encoding) as f:
            for line in _read_any(f, reader, *args, **kwargs):
                yield remove_bom(line, BOM)


def _read_csv(f, header=None, has_header=True, first_col=0, **kwargs):
    """Helps read a csv file.

    Args:
        f (obj): The csv file like object.

    Kwargs:
        header (Seq[str]): Sequence of column names.
        has_header (bool): Whether or not file has a header.
        first_col (int): The first column (default: 0).
        kwargs (Any): Keyword arguments passed to `csv.DictReader`.

    Yields:
        dict: A csv record.

    See Also:
        - `meza.io.read_csv`

    Examples:
        >>> filepath = p.join(DATA_DIR, 'test.csv')
        >>> with open(filepath, 'r', encoding='utf-8') as f:
        ...     sorted(next(_read_csv(f)).items()) == [
        ...         ('Some Date', '05/04/82'),
        ...         ('Some Value', '234'),
        ...         ('Sparse Data', 'Iñtërnâtiônàližætiøn'),
        ...         ('Unicode Test', 'Ādam'),
        ...     ]
        True
    """
    if header and has_header:
        next(f)
    elif not (header or has_header):
        raise ValueError("Either `header` or `has_header` must be specified.")

    header = (list(it.repeat("", first_col)) + header) if first_col else header
    reader = csv.DictReader(f, header, **kwargs)

    # Remove empty keys
    records = (dict(x for x in r.items() if x[0]) for r in reader)

    # Remove empty rows
    for row in records:
        if any(v.strip() for v in row.values() if v):
            yield row


def _read_mdb_table(
    filepath: str, table: str | bytes | None, args: list[str], **kwargs: Any
) -> Iterator[dict[str, str]]:
    """Reads an mdb table with `mdb-export`.

    Alternatively reads the file's first table (listed by the `args` command) if `table`
    is empty. Besides `sanitize` and `dedupe`, also passes `kwargs` to `csv.reader`.
    """
    sanitize = kwargs.pop("sanitize", None)
    dedupe = kwargs.pop("dedupe", False)
    table = table or check_output(args).splitlines()[0]
    encoding = kwargs.pop("encoding", None) or "utf-8"
    pkwargs = {
        "stdout": PIPE,
        "bufsize": 1,
        "universal_newlines": True,
        "encoding": encoding,
        "errors": "replace",
    }

    # https://stackoverflow.com/a/2813530/408556
    # https://stackoverflow.com/a/17698359/408556
    process = Popen(["mdb-export", filepath, table], **pkwargs)

    # `stdout=PIPE` guarantees `process.stdout` is a file
    with cast(IO[str], process.stdout) as pipe:
        first_line = StringIO(str(pipe.readline()))
        names = next(csv.reader(first_line, **kwargs))
        uscored = ft.underscorify(names) if sanitize else names
        header = list(ft.dedupe(uscored) if dedupe else uscored)

        for line in iter(pipe.readline, b""):
            try:
                next_line = StringIO(str(line))
                values = next(csv.reader(next_line, **kwargs))
            except StopIteration:
                # `readline` returns an empty line at the end of the output
                break

            yield dict(zip(header, values))


def read_mdb(filepath, table=None, **kwargs):
    """Reads an MS Access file and replaces undecodable bytes with `�`.

    Args:
        filepath (str): The mdb file path.

    Kwargs:
        table (str): The table to load (default: None, the first found table).
        sanitize (bool): Underscorify and lowercase field names (default: False).
        dedupe (bool): Deduplicate field names (default: False).
        ignorecase (bool): Treat file name as case insensitive (default: true).
        encoding (str): Output character encoding (default: utf-8).
        kwargs (Any): Keyword arguments that are passed to the csv reader.

    Yields:
        dict: A row of data whose keys are the field names.

    Raises:
        TypeError: If unable to read the db file.

    Examples:
        >>> filepath = p.join(DATA_DIR, 'test.mdb')
        >>> records = read_mdb(filepath, sanitize=True)
        >>> expected = {
        ...     'surname': 'Aaron',
        ...     'forenames': 'William',
        ...     'freedom': '07/03/60 00:00:00',
        ...     'notes': 'Order of Court',
        ...     'surname_master_or_father': '',
        ...     'how_admitted': 'Redn.',
        ...     'id_no': '1',
        ...     'forenames_master_or_father': '',
        ...     'remarks': '',
        ...     'livery': '',
        ...     'date_of_order_of_court': '06/05/60 00:00:00',
        ...     'source_ref': 'MF 324',
        ... }
        >>> first_row = next(records)
        >>> (expected == first_row) if first_row else True
        True
    """
    args = ["mdb-tables", "-1", filepath]

    # Check if 'mdb-tools' is installed on system
    try:
        check_output(args)
    except OSError:
        url = "http://sourceforge.net/projects/mdbtools"
        msg = f"You must install [mdbtools] ({url}) in order to use this function"
        logger.error(msg)
        yield
        installed = False
    except CalledProcessError:
        raise TypeError(f"{filepath} is not readable by mdbtools")
    else:
        installed = True

    if installed:
        yield from _read_mdb_table(filepath, table, args, **kwargs)


def read_dbf(filepath, **kwargs):
    """Reads a dBase, Visual FoxPro, or FoxBase+ file.

    Args:
        filepath (str): The dbf file path or file like object.

    Kwargs:
        load (bool): Load all records into memory (default: false).

        encoding (str): Character encoding (default: None, parsed from the
            `language_driver`).

        sanitize (bool): Underscorify and lowercase field names (default: False).
        ignorecase (bool): Treat file name as case insensitive (default: true).

        ignore_missing_memofile (bool): Suppress `MissingMemoFile` exceptions (default:
            False).

        kwargs (Any): Keyword arguments that are passed to the DBF reader.

    Yields:
        OrderedDict: A row of data whose keys are the field names.

    Raises:
        MissingMemoFile: If unable to find the memo file.
        DBFNotFound: If unable to find the db file.

    Examples:
        >>> filepath = p.join(DATA_DIR, 'test.dbf')
        >>> records = read_dbf(filepath, sanitize=True)
        >>> next(records) == {
        ...     'awater10': 12416573076,
        ...     'aland10': 71546663636,
        ...     'intptlat10': '+47.2400052',
        ...     'lsad10': 'C2',
        ...     'cd111fp': '08',
        ...     'namelsad10': 'Congressional District 8',
        ...     'funcstat10': 'N',
        ...     'statefp10': '27',
        ...     'cdsessn': '111',
        ...     'mtfcc10': 'G5200',
        ...     'geoid10': '2708',
        ...     'intptlon10': '-092.9323194',
        ... }
        True
    """
    kwargs["lowernames"] = kwargs.pop("sanitize", None)
    return iter(dbf.DBF2(filepath, **kwargs))


def read_sqlite(filepath, table=None):
    """Reads a sqlite file.

    Args:
        filepath (str): The sqlite file path

    Kwargs:
        table (str): The table to load (default: None, the first found table).

    Yields:
        dict: A row of data whose keys are the field names.

    Raises:
        NotFound: If unable to find the resource.

    See Also:
        - `meza.io.read_any`

    Examples:
        >>> filepath = p.join(DATA_DIR, 'test.sqlite')
        >>> records = read_sqlite(filepath)
        >>> next(records) == {
        ...     'sparse_data': 'Iñtërnâtiônàližætiøn',
        ...     'some_date': '05/04/82',
        ...     'some_value': 234,
        ...     'unicode_test': 'Ādam',
        ... }
        True
    """
    con = sqlite3.connect(filepath)
    con.row_factory = sqlite3.Row
    cursor = con.cursor()
    cursor.execute("SELECT name FROM sqlite_master WHERE type = 'table'")

    if not table or table not in set(cursor.fetchall()):
        table = cursor.fetchone()[0]

    cursor.execute(f"SELECT * FROM {table}")
    return map(dict, cursor)


def read_csv(filepath, mode="r", **kwargs):
    """Reads a csv file.

    Args:
        filepath (str): The csv file path or file like object.

    Kwargs:
        mode (str): The file open mode (default: 'r').
        delimiter (str): Field delimiter (default: ',').
        quotechar (str): Quote character (default: '"').
        encoding (str): File encoding.
        has_header (bool): Has header row (default: True).
        custom_header (List[str]): Custom header names (default: None).
        first_row (int): First row (zero based, default: 0).

        last_row (int): Last row, use a negative value to count from the end (zero
            based, default: 0).

        first_col (int): First column (zero based, default: 0).
        sanitize (bool): Underscorify and lowercase field names (default: False).
        dedupe (bool): Deduplicate field names (default: False).
        kwargs (Any): Keyword arguments that are passed to the csv reader.

    Yields:
        dict: A row of data whose keys are the field names.

    Raises:
        NotFound: If unable to find the resource.

    See Also:
        - `meza.io.read_any`
        - `meza.io._read_csv`

    Examples:
        >>> filepath = p.join(DATA_DIR, 'test.csv')
        >>> records = read_csv(filepath, sanitize=True)
        >>> expected = {
        ...     'sparse_data': 'Iñtërnâtiônàližætiøn',
        ...     'some_date': '05/04/82',
        ...     'some_value': '234',
        ...     'unicode_test': 'Ādam',
        ... }
        >>> next(records) == expected
        True
        >>> filepath = p.join(DATA_DIR, 'test.tsv')
        >>> records = read_csv(filepath, sanitize=True, dialect='excel-tab')
        >>> next(records) == expected
        True
    """

    def reader(f, **kwargs):
        """File reader."""
        first_row = kwargs.pop("first_row", 0)
        first_col = kwargs.pop("first_col", 0)
        sanitize = kwargs.pop("sanitize", False)
        dedupe = kwargs.pop("dedupe", False)
        has_header = kwargs.pop("has_header", True)
        custom_header = kwargs.pop("custom_header", None)

        # position file pointer at the first row
        [next(f) for _ in range(first_row)]

        first_line = StringIO(str(next(f)))
        names = next(csv.reader(first_line, **kwargs))

        if has_header or custom_header:
            names = custom_header if custom_header else names
            stripped = (name for name in names if name.strip())
            uscored = ft.underscorify(stripped) if sanitize else stripped
            header = list(ft.dedupe(uscored) if dedupe else uscored)

        if not has_header:
            # reposition file pointer at the first row
            try:
                f.seek(0)
            except AttributeError:
                msg = "Non seekable files must have either a specified or"
                msg += "custom header."
                logger.error(msg)
                raise

            [next(f) for _ in range(first_row)]

        if not (has_header or custom_header):
            header = ["column_%i" % (n + 1) for n in range(len(names))]

        return _read_csv(f, header, False, first_col=first_col, **kwargs)

    return read_any(filepath, reader, mode, **kwargs)


def read_tsv(filepath, mode="r", **kwargs):
    """Reads a csv file.

    Args:
        filepath (str): The tsv file path or file like object.

    Kwargs:
        mode (str): The file open mode (default: 'r').
        quotechar (str): Quote character (default: '"').
        encoding (str): File encoding.
        has_header (bool): Has header row (default: True).
        first_row (int): First row (zero based, default: 0).

        last_row (int): Last row, use a negative value to count from the end (zero
            based, default: 0).

        first_col (int): First column (zero based, default: 0).
        sanitize (bool): Underscorify and lowercase field names (default: False).
        dedupe (bool): Deduplicate field names (default: False).
        kwargs (Any): Keyword arguments that are passed to the csv reader.

    Yields:
        dict: A row of data whose keys are the field names.

    Raises:
        NotFound: If unable to find the resource.

    See Also:
        - `meza.io.read_any`

    Examples:
        >>> filepath = p.join(DATA_DIR, 'test.tsv')
        >>> records = read_tsv(filepath, sanitize=True)
        >>> next(records) == {
        ...     'sparse_data': 'Iñtërnâtiônàližætiøn',
        ...     'some_date': '05/04/82',
        ...     'some_value': '234',
        ...     'unicode_test': 'Ādam',
        ... }
        True
    """
    return read_csv(filepath, mode, dialect="excel-tab", **kwargs)


def read_fixed_fmt(filepath, widths=None, mode="r", **kwargs):
    """Reads a fixed-width csv file.

    Args:
        filepath (str): The fixed width formatted file path or file like object.

    Kwargs:
        widths (List[int]): The zero-based 'start' position of each column.
        mode (str): The file open mode (default: 'r').
        has_header (bool): Has header row (default: False).
        first_row (int): First row (zero based, default: 0).

        last_row (int): Last row, use a negative value to count from the end (zero
            based, default: 0).

        first_col (int): First column (zero based, default: 0).
        sanitize (bool): Underscorify and lowercase field names (default: False).
        dedupe (bool): Deduplicate field names (default: False).
        kwargs (Any): Keyword arguments that are passed to the csv reader.

    Yields:
        dict: A row of data whose keys are the field names.

    Raises:
        NotFound: If unable to find the resource.

    See Also:
        - `meza.io.read_any`

    Examples:
        >>> filepath = p.join(DATA_DIR, 'fixed.txt')
        >>> widths = [0, 18, 29, 33, 38, 50]
        >>> records = read_fixed_fmt(filepath, widths)
        >>> next(records) == {
        ...     'column_1': 'Chicago Reader',
        ...     'column_2': '1971-01-01',
        ...     'column_3': '40',
        ...     'column_4': 'True',
        ...     'column_5': '1.0',
        ...     'column_6': '04:14:001971-01-01T04:14:00',
        ... }
        True
    """

    def reader(f, **kwargs):
        """File reader."""
        sanitize = kwargs.get("sanitize")
        dedupe = kwargs.pop("dedupe", False)
        has_header = kwargs.get("has_header")
        first_row = kwargs.get("first_row", 0)
        schema = tuple(zip_longest(widths, widths[1:]))
        [next(f) for _ in range(first_row)]

        if has_header:
            line = next(f)
            names = (_f for _f in (line[s:e].strip() for s, e in schema) if _f)
            uscored = ft.underscorify(names) if sanitize else names
            header = list(ft.dedupe(uscored) if dedupe else uscored)
        else:
            header = ["column_%i" % (n + 1) for n in range(len(widths))]

        zipped = tuple(zip(header, schema))
        get_row = lambda line: {k: line[v[0] : v[1]].strip() for k, v in zipped}
        return map(get_row, f)

    return read_any(filepath, reader, mode, **kwargs)


def _format_cell(
    value: CellValue,
    date_format: str = "%Y-%m-%d",
    dt_format: str = "%Y-%m-%d %H:%M:%S",
    time_format: str = "%H:%M:%S",
    duration_format: str = DURATION_FORMAT,
    **_: Any,
) -> str:
    """Formats a `python-calamine` cell value as a string.

    Numbers always include a decimal (e.g., '164.0'), `dt_format` only applies to
    datetimes with a time part, and `duration_format` takes the fields `sign`,
    `total_hours`, `days`, `hours`, `minutes`, and `seconds`.

    Examples:
        >>> _format_cell(date(1982, 5, 4), date_format='%m/%d/%Y')
        '05/04/1982'
    """
    if isinstance(value, bool):
        formatted = str(value)
    elif isinstance(value, (int, float)):
        # Excel stores all numbers as floats
        formatted = str(float(value))
    elif isinstance(value, datetime) and value.time() != time():
        formatted = value.strftime(dt_format)
    elif isinstance(value, date):
        # `datetime` is a subclass of `date`, so midnight datetimes land here
        formatted = value.strftime(date_format)
    elif isinstance(value, time):
        formatted = value.strftime(time_format)
    elif isinstance(value, timedelta):
        total_hours, seconds = divmod(int(abs(value).total_seconds()), 3600)
        minutes, seconds = divmod(seconds, 60)
        days, hours = divmod(total_hours, 24)

        formatted = duration_format.format(
            sign="-" if value < timedelta(0) else "",
            total_hours=total_hours,
            days=days,
            hours=hours,
            minutes=minutes,
            seconds=seconds,
        )
    else:
        formatted = value

    return formatted


def get_sheet(filepath: XlsSource, sheet: int = 0) -> CalamineSheet:
    """Opens an xls/xlsx sheet.

    Args:
        filepath: The xls/xlsx file path, file, or file like object.

    Kwargs:
        sheet: Zero indexed sheet to open.

    Returns:
        The sheet, e.g., for `sanitize_sheet`.

    Examples:
        >>> filepath = p.join(DATA_DIR, 'test.xlsx')
        >>> get_sheet(filepath, 1).name
        'sheet1'
    """
    if isinstance(filepath, (str, PathLike)):
        book = CalamineWorkbook.from_path(filepath)
    else:
        try:
            fileno = filepath.fileno()
        except (AttributeError, UnsupportedOperation):
            # an in-memory file like object, e.g., BytesIO
            book = CalamineWorkbook.from_filelike(cast(IO[bytes], filepath))
        else:
            # works for files opened in text or binary mode
            with mmap(fileno, 0, access=ACCESS_READ) as contents:
                book = CalamineWorkbook.from_filelike(BytesIO(contents.read()))

    return book.get_sheet_by_index(sheet)


def sanitize_sheet(
    sheet: CalamineSheet, mode: Any = None, first_col: int = 0, **kwargs: Any
) -> Iterator[tuple[int, str]]:
    """Formats content from xls/xslx files as strings according to its cell type.

    Args:
        sheet: The sheet, e.g., from `get_sheet`.

    Kwargs:
        mode: Deprecated and ignored. Uses the workbook's own 1900/1904 date system.
            Add/subtract 1462 days to convert from a 1900/1904 workbook's date.

        first_col: The first column to read (zero based).
        date_format (str): `strftime()` format for dates.
        dt_format (str): `strftime()` format for datetimes that have a time part.
        time_format (str): `strftime()` format for times.
        duration_format (str): `str.format()` format for durations.
        pad_rows (bool): Keep trailing empty cells (default: False).
        kwargs (Any): Keyword arguments

    Yields:
        A (row number, formatted value) pair for each cell.

    Examples:
        >>> filepath = p.join(DATA_DIR, 'test.xls')
        >>> sanitized = sanitize_sheet(get_sheet(filepath))
        >>> [v for i, v in sanitized if i == 1]
        ['1982-05-04', 'Iñtërnâtiônàližætiøn', '234.0', 'Ādam', ' ']
    """
    pad_rows = kwargs.pop("pad_rows", False)

    if mode is not None:
        msg = "`mode` is ignored and will be removed in a future release. Uses the "
        msg += "workbook's own 1900/1904 date system. Add/subtract 1462 days to convert"
        msg += "from a 1900/1904 workbook's date."
        warnings.warn(msg, DeprecationWarning, stacklevel=2)

    warn_durations = "time_format" in kwargs and "duration_format" not in kwargs

    # `skip_empty_area=False` keeps row and column indices absolute, i.e., relative to
    # cell A1 instead of the first non empty cell
    for i, row in enumerate(sheet.to_python(skip_empty_area=False)):
        values = list(row)

        while values and not pad_rows and values[-1] == "":
            values.pop()

        for value in values[first_col:]:
            if warn_durations and isinstance(value, timedelta):
                msg = "`time_format` no longer applies to durations. Use "
                msg += "`duration_format` instead."
                warnings.warn(msg, UserWarning, stacklevel=2)
                warn_durations = False

            yield (i, _format_cell(value, **kwargs))


# pylint: disable=unused-argument
def get_header(names, dedupe=False, sanitize=False, **_):
    """Generates a header row."""
    stripped = (name for name in names if name.strip())
    uscored = ft.underscorify(stripped) if sanitize else stripped
    return list(ft.dedupe(uscored) if dedupe else uscored)


def _format_header_cell(value: CellValue, **kwargs: Any) -> str:
    """Formats a header cell like `_format_cell`, but drops decimals from whole numbers.

    E.g., '2019' instead of '2019.0'.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        formatted = _format_cell(value, **kwargs)
    elif float(value).is_integer():
        formatted = str(int(value))
    else:
        formatted = _format_cell(value, **kwargs)

    return formatted


def _gen_xls_records(
    sanitized: Iterable[tuple[int, str]],
    header: list[str],
    first_row: int = 0,
    has_header: bool = True,
) -> Iterator[dict[str, str]]:
    """Groups formatted xls/xlsx cells into records.

    Skips rows above `first_row`, the header row, and empty rows.
    """
    for key, group in it.groupby(sanitized, lambda v: v[0]):
        if key < first_row or (has_header and key == first_row):
            continue

        values = [g[1] for g in group]

        if any(v and v.strip() for v in values):
            yield dict(zip(header, values))


def read_xls(filepath: XlsSource, **kwargs: Any) -> Iterator[dict[str, str]]:
    """Reads an xls/xlsx file.

    Args:
        filepath: The xls/xlsx file path, file, or file like object.

    Kwargs:
        sheet (int): Zero indexed sheet to open (default: 0)
        has_header (bool): Has header row (default: True).

        first_row (int): The header row, or the first row of data without a header (zero
            based, default: 0). Skups rows above it.

        last_row (int): Number of records to read. Use a negative value to skip records
            from the end (default: all records).

        first_col (int): First column (zero based, default: 0).

        date_format (str): Date format passed to `strftime()` (default: '%Y-%m-%d', i.e,
            'YYYY-MM-DD').

        dt_format (str): Datetime format passed to `strftime()` (default: '%Y-%m-%d
            %H:%M:%S').

        time_format (str): Time format passed to `strftime()` (default: '%H:%M:%S').

        duration_format (str): Duration format passed to `str.format()` with the fields
            `sign`, `total_hours`, `days`, `hours`, `minutes`, and `seconds` (default:
            `DURATION_FORMAT`, i.e., total hours, e.g., '36:00:00').

        encoding (str): Deprecated and ignored. Encoding is derived from the file, e.g.,
            an xls file's `CODEPAGE` number. If an xls file decodes incorrectly, re-save
            it as xlsx.

        sanitize (bool): Underscorify and lowercase field names (default: False).
        dedupe (bool): Deduplicate field names (default: False).
        on_demand (bool): Deprecated and ignored. Sheets are always loaded on demand.

        pad_rows (bool): Add empty cells so that all rows have the same number of
            columns as the sheet (default: False).

        kwargs (Any): Keyword arguments that are passed to the xls reader.

    Yields:
        A record for each row, keyed by the field names.

    Raises:
        OSError: If unable to open the file.

    Examples:
        >>> filepath = p.join(DATA_DIR, 'test.xls')
        >>> records = read_xls(filepath, sanitize=True)
        >>> next(records) == {
        ...     'some_value': '234.0',
        ...     'some_date': '1982-05-04',
        ...     'sparse_data': 'Iñtërnâtiônàližætiøn',
        ...     'unicode_test': 'Ādam',
        ... }
        True

    Notes:
        Error cells, e.g., `#DIV/0!`, display as empty strings.
    """
    has_header = kwargs.get("has_header", True)
    first_row = kwargs.get("first_row", 0)
    last_row = kwargs.pop("last_row", None)

    for kwarg in IGNORED_XLS_KWARGS.keys() & kwargs.keys():
        msg = f"`{kwarg}` is ignored and will be removed in a future release. "
        warnings.warn(msg + IGNORED_XLS_KWARGS[kwarg], DeprecationWarning, stacklevel=2)

    sheet = get_sheet(filepath, kwargs.pop("sheet", 0))

    # Get header row and remove empty columns
    rows = sheet.to_python(skip_empty_area=False, nrows=first_row + 1)
    names = list(rows[first_row])

    while names and not kwargs.get("pad_rows") and names[-1] == "":
        names.pop()

    names = names[kwargs.get("first_col", 0) :]

    if has_header:
        names = map(partial(_format_header_cell, **kwargs), names)
        header = get_header(names, kwargs.pop("dedupe", False), **kwargs)
    else:
        header = ["column_%i" % (n + 1) for n in range(len(names))]

    # Convert to strings
    sanitized = sanitize_sheet(sheet, **kwargs)

    # Group cells into records
    records = _gen_xls_records(sanitized, header, first_row, has_header)

    if last_row and last_row > 0:
        records = it.islice(records, last_row)
    elif last_row:
        # buffer the last `abs(last_row)` records so they can be dropped
        q = deque()

        for record in records:
            q.append(record)

            if len(q) > abs(last_row):
                yield q.popleft()

        records = []

    yield from records


class _Utf8Reader:
    """Reads utf-8 encoded bytes out of a text file (ijson only parses bytes)."""

    def __init__(self, f: IO[str]) -> None:
        self.f = f

    def read(self, size: int = -1) -> bytes:
        return self.f.read(size).encode("utf-8")


def read_json(filepath, mode="r", path="item", newline=False):
    """Reads a json file (both regular and newline-delimited).

    Args:
        filepath (str): The json file path or file like object.

    Kwargs:
        mode (str): The file open mode (default: 'r').

        path (str): Path to the content you wish to read (default: 'item', i.e., the
            root list). Note: `path` must refer to a list.

        newline (bool): Interpret file as newline-delimited (default: False).

    Returns:
        Iterable: The parsed records

    See Also:
        - `meza.io.read_any`

    Examples:
        >>> filepath = p.join(DATA_DIR, 'test.json')
        >>> records = read_json(filepath)
        >>> next(records) == {
        ...     'text': 'Chicago Reader',
        ...     'float': 1,
        ...     'datetime': '1971-01-01T04:14:00',
        ...     'boolean': True,
        ...     'time': '04:14:00',
        ...     'date': '1971-01-01',
        ...     'integer': 40,
        ... }
        True
    """

    def reader(f: IO[str], **_: Any) -> Iterator[Any]:
        return map(json.loads, f) if newline else items(_Utf8Reader(f), path)

    return read_any(filepath, reader, mode)


def get_point(coords, lat_first):
    """Converts GeoJSON coordinates into a point tuple."""
    if lat_first:
        point = (coords[1], coords[0])
    else:
        point = (coords[0], coords[1])

    return point


def gen_records(_type, record, coords, properties, **kwargs):
    """GeoJSON record generator."""
    lat_first = kwargs.get("lat_first")

    if _type == "Point":
        record["lon"], record["lat"] = get_point(coords, lat_first)
        yield pr.merge([record, properties])
    elif _type == "LineString":
        for point in coords:
            record["lon"], record["lat"] = get_point(point, lat_first)
            yield pr.merge([record, properties])
    elif _type == "Polygon":
        for pos, poly in enumerate(coords):
            for point in poly:
                record["lon"], record["lat"] = get_point(point, lat_first)
                record["pos"] = pos
                yield pr.merge([record, properties])
    else:
        raise TypeError(f"Invalid geometry type {_type}.")


def read_geojson(filepath, key="id", mode="r", **kwargs):
    """Reads a geojson file.

    Args:
        filepath (str): The geojson file path or file like object.

    Kwargs:
        key (str): GeoJSON Feature ID (default: 'id').
        mode (str): The file open mode (default: 'r').
        lat_first (bool): Latitude listed as first coordinate (default: False).
        encoding (str): File encoding.
        kwargs (Any): Keyword arguments passed to `read_any`.

    Returns:
        Iterable: The parsed records

    Raises:
        TypeError if no features list or invalid geometry type.

    See Also:
        - `meza.io.read_any`
        - `meza.convert.records2geojson`

    Examples:
        >>> from decimal import Decimal

        >>> filepath = p.join(DATA_DIR, 'test.geojson')
        >>> records = read_geojson(filepath)
        >>> next(records) == {
        ...     'id': 6635402,
        ...     'iso3': 'ABW',
        ...     'bed_prv_pr': Decimal('0.003'),
        ...     'ic_mhg_cr': Decimal('0.0246'),
        ...     'bed_prv_cr': 0,
        ...     'type': 'Point',
        ...     'lon': Decimal('-70.0624999987871'),
        ...     'lat': Decimal('12.637499976568533'),
        ... }
        True
    """

    def reader(f, **kwargs):
        """File reader."""
        try:
            features = items(_Utf8Reader(f), "features.item")
        except KeyError:
            raise TypeError("Only GeoJSON with features are supported.")
        else:
            for feature in features:
                _type = feature["geometry"]["type"]
                properties = feature.get("properties") or {}
                coords = feature["geometry"]["coordinates"]
                record = {
                    "id": feature.get(key, properties.get(key)),
                    "type": feature["geometry"]["type"],
                }

                args = (record, coords, properties)

                yield from gen_records(_type, *args, **kwargs)

    return read_any(filepath, reader, mode, **kwargs)


def read_yaml(filepath, mode="r", **kwargs):
    """Reads a YAML file.

    TODO: convert to a streaming parser

    Args:
        filepath (str): The yaml file path or file like object.

    Kwargs:
        mode (str): The file open mode (default: 'r').
        encoding (str): File encoding.
        kwargs (Any): Keyword arguments passed to `read_any`.

    Returns:
        Iterable: The parsed records

    See Also:
        - `meza.io.read_any`

    Examples:
        >>> from datetime import date, datetime as dt

        >>> filepath = p.join(DATA_DIR, 'test.yml')
        >>> records = read_yaml(filepath)
        >>> next(records) == {
        ...     'text': 'Chicago Reader',
        ...     'float': 1.0,
        ...     'datetime': dt(1971, 1, 1, 4, 14),
        ...     'boolean': True,
        ...     'time': '04:14:00',
        ...     'date': date(1971, 1, 1),
        ...     'integer': 40,
        ... }
        True
    """
    return read_any(filepath, yaml.safe_load, mode, **kwargs)


def get_text(element):
    if element and element.text:
        text = element.text.strip()
    else:
        text = ""

    if not text and element and element.string:
        text = element.string.strip()

    if not text and element and element.a:
        text = element.a.text or element.a.href or ""
        text = text.strip()

    return text


def _find_table(soup, pos=0):
    if pos:
        try:
            table = soup.find_all("table")[pos]
        except IndexError:
            table = None
    else:
        table = soup.table

    return table


def _gen_from_rows(rows, header, vertical=False):
    if vertical:
        # nested_tds = [('one', 'two'), ('uno', 'dos'), ('un', 'deux')]
        nested_tds = (tr.find_all("td") for tr in rows)

        # tds = ('one', 'uno', 'un')
        for tds in zip(*nested_tds):
            row = map(get_text, tds)
            yield dict(zip(header, row))
    else:
        for tr in rows:  # pylint: disable=C0103
            row = map(get_text, tr.find_all("td"))
            yield dict(zip(header, row))


def read_html(filepath, table=0, mode="r", **kwargs):
    """Reads tables from an html file.

    TODO: convert to lxml.etree.iterparse
    http://lxml.de/parsing.html#iterparse-and-iterwalk

    Args:
        filepath (str): The html file path or file like object. If you have a url, use
            the following pattern: r = requests.get('http://example.com', stream=True)
            records = read_html(r.raw, sanitize=True)

    Kwargs:
        table (int): Zero indexed table to open (default: 0)
        mode (str): The file open mode (default: 'r').
        encoding (str): File encoding.
        sanitize (bool): Underscorify and lowercase field names (default: False).
        dedupe (bool): Deduplicate field names (default: False).
        vertical (bool): The table has headers in the left column (default: False).
        kwargs (Any): Keyword arguments

    Returns:
        Iterable: The parsed records

    See Also:
        - `meza.io.read_any`

    Examples:
        >>> filepath = p.join(DATA_DIR, 'test.html')
        >>> records = read_html(filepath, sanitize=True)
        >>> next(records) == {
        ...     '': 'Mediterranean',
        ...     'january': '82',
        ...     'february': '346',
        ...     'march': '61',
        ...     'april': '1,244',
        ...     'may': '95',
        ...     'june': '10',
        ...     'july': '230',
        ...     'august': '684',
        ...     'september': '268',
        ...     'october': '432',
        ...     'november': '105',
        ...     'december': '203',
        ...     'total_to_date': '3,760',
        ... }
        True
    """

    def reader(f, **kwargs):
        """File reader."""
        try:
            soup = BeautifulSoup(f, "lxml")
        except FeatureNotFound:
            soup = BeautifulSoup(f, "html.parser")

        sanitize = kwargs.get("sanitize")
        dedupe = kwargs.get("dedupe")
        vertical = kwargs.get("vertical")
        first_row_as_header = kwargs.get("first_row_as_header")
        tbl = _find_table(soup, table)

        if rows := tbl.find_all("tr") if tbl else []:
            for num, a_row in enumerate(rows):
                if a_row.find("th"):
                    break

            ths = a_row.find_all("th")

            if first_row_as_header and not ths:
                ths = rows[0].find_all("td")

            if vertical or len(ths) == 1:
                # the headers are vertical instead of horizontal
                vertical = True
                names = (get_text(row.th) for row in rows)
            elif ths:
                rows = rows[1:]
                names = map(get_text, ths)
            else:
                col_nums = range(len(a_row))
                names = [f"column_{i}" for i in col_nums]

            uscored = ft.underscorify(names) if sanitize else names
            header = list(ft.dedupe(uscored) if dedupe else uscored)
            records = _gen_from_rows(rows, header, vertical)
        else:
            records = iter([])

        return records

    return read_any(filepath, reader, mode, **kwargs)


def write(filepath, content, mode="wb+", **kwargs):
    """Writes content to a file path or file like object.

    Args:
        filepath (str): The file path or file like object to write to.
        content (obj): File like object or `requests` iterable response.

    Kwargs:
        mode (str): The file open mode (default: 'wb+').
        encoding (str): The file encoding.
        chunksize (int): Number of bytes to write at a time (default: None, i.e., all).
        length (int): Length of content (default: 0).
        bar_len (int): Length of progress bar (default: 50).
        kwargs: Keyword arguments.

    Returns:
        int: bytes written

    See Also:
        - `meza.io.read_any`

    Examples:
        >>> from tempfile import TemporaryFile
        >>>
        >>> with TemporaryFile() as f:
        ...     write(f, StringIO('Hello World'))
        11
        >>> write(StringIO(), StringIO('Hello World'))
        11
        >>> content = IterStringIO(iter('Internationalization'))
        >>> write(StringIO(), content)
        20
        >>> content = IterStringIO(iter('Iñtërnâtiônàližætiøn'))
        >>> write(StringIO(), content)
        28
    """

    def writer(f, content, **kwargs):
        """File writer."""
        chunksize = kwargs.get("chunksize")
        length = int(kwargs.get("length") or 0)
        bar_len = kwargs.get("bar_len", 50)
        encoding = kwargs.get("encoding", ENCODING)
        progress = 0

        for chunk in ft.chunk(content, chunksize):
            text = ft.byte(chunk) if hasattr(chunk, "sort") else chunk

            try:
                f.write(text)
            except UnicodeEncodeError:
                f.write(text.encode(encoding))
            except TypeError:
                try:
                    f.write(text.decode(encoding))
                except AttributeError:
                    f.write(bytes(text, encoding))

            progress += chunksize or len(text)

            if length:
                bars = min(int(bar_len * progress / length), bar_len)
                logger.debug("\r[%s%s]", "=" * bars, " " * (bar_len - bars))
                sys.stdout.flush()

        yield progress

    return sum(read_any(filepath, writer, mode, content, **kwargs))


def hash_file(filepath, algo="sha1", chunksize=0, verbose=False):
    """Hashes a file path or file like object.

    https://stackoverflow.com/a/1131255/408556

    Args:
        filepath (str): The file path or file like object to hash.

    Kwargs:
        algo (str): The hashlib hashing algorithm to use (default: sha1).
        chunksize (int): Number of bytes to write at a time (default: 0, i.e., all).
        verbose (bool): Print debug statements (default: False).

    Returns:
        str: File hash.

    See Also:
        - `meza.io.read_any`
        - `meza.process.hash`

    Examples:
        >>> from tempfile import TemporaryFile
        >>>
        >>> with TemporaryFile() as f:
        ...     hash_file(f)
        'da39a3ee5e6b4b0d3255bfef95601890afd80709'
    """

    def writer(f, hasher, **_):  # pylint: disable=W0613
        """File writer."""
        if chunksize:
            while True:
                data = f.read(chunksize)
                if not data:
                    break

                hasher.update(data)
        else:
            hasher.update(f.read())

        yield hasher.hexdigest()

    args = [getattr(hashlib, algo)()]
    file_hash = next(read_any(filepath, writer, "rb", *args))

    if verbose:
        logger.debug("File %s hash is %s.", filepath, file_hash)

    return file_hash


def reencode(f, fromenc=ENCODING, toenc=ENCODING, **kwargs):
    """Reencodes a file from one encoding to another.

    Args:
        f (obj): The file like object to convert.

    Kwargs:
        fromenc (str): The input encoding.
        toenc (str): The output encoding (default: ENCODING).
        remove_BOM (bool): Remove Byte Order Marker (default: False)
        kwargs (Any): Keyword arguments passed to `Reencoder`.

    Returns:
        obj: file like object of decoded strings

    Examples:
        >>> eff = p.join(DATA_DIR, 'utf16_big.csv')
        >>>
        >>> with open(eff, 'rb') as f:
        ...     encoded = reencode(f, 'utf-16-be', remove_BOM=True)
        ...     encoded.readline(keepends=False) == b'a,b,c'
        True
    """
    return Reencoder(f, fromenc, toenc, **kwargs)


def get_reader(extension):
    """Gets the appropriate reader for a given file extension.

    Args:
        extension (str): The file extension.

    Returns:
        func: The file reading function

    See Also:
        - `meza.io.read`

    Raises:
        TypeError: If unable to find a suitable reader.

    Examples:
        >>> get_reader('xls')  # doctest: +ELLIPSIS
        <function read_xls at 0x...>
    """
    switch = {
        "csv": read_csv,
        "xls": read_xls,
        "xlsx": read_xls,
        "mdb": read_mdb,
        "json": read_json,
        "geojson": read_geojson,
        "geojson.json": read_geojson,
        "sqlite": read_sqlite,
        "dbf": read_dbf,
        "tsv": read_tsv,
        "yaml": read_yaml,
        "yml": read_yaml,
        "html": read_html,
        "fixed": read_fixed_fmt,
    }

    try:
        return switch[extension.lstrip(".").lower()]
    except IndexError:
        msg = "Reader for extension `{}` not found!"
        raise TypeError(msg.format(extension))


def read(filepath, ext=None, **kwargs):
    """Reads any supported file format.

    Args:
        filepath (str): The file path or file like object.

    Kwargs:
        ext (str): The file extension.
        kwargs (Any): Keyword arguments passed to the format's reader.

    Returns:
        Iterable: The parsed records

    See Also:
        - `meza.io.get_reader`
        - `meza.io.join`

    Examples:
        >>> filepath = p.join(DATA_DIR, 'test.xls')
        >>> next(read(filepath, sanitize=True)) == {
        ...     'some_value': '234.0',
        ...     'some_date': '1982-05-04',
        ...     'sparse_data': 'Iñtërnâtiônàližætiøn',
        ...     'unicode_test': 'Ādam',
        ... }
        True
        >>> filepath = p.join(DATA_DIR, 'test.csv')
        >>> next(read(filepath, sanitize=True)) == {
        ...     'sparse_data': 'Iñtërnâtiônàližætiøn',
        ...     'some_date': '05/04/82',
        ...     'some_value': '234',
        ...     'unicode_test': 'Ādam',
        ... }
        True
    """
    ext = ext or p.splitext(filepath)[1]
    return get_reader(ext)(filepath, **kwargs)


def join(*filepaths, **kwargs):
    """Reads multiple filepaths and yields all the resulting records.

    Args:
        filepaths (iter[str]): Iterator of filepaths or file like objects.

    Kwargs:
        ext (str): The file extension.
        kwargs (Any): keyword args passed to the individual readers.

    Yields:
        dict: A parsed record

    See Also:
        - `meza.io.read`

    Examples:
        >>> fs = [p.join(DATA_DIR, 'test.xls'), p.join(DATA_DIR, 'test.csv')]
        >>> next(join(*fs, sanitize=True)) == {
        ...     'some_value': '234.0',
        ...     'some_date': '1982-05-04',
        ...     'sparse_data': 'Iñtërnâtiônàližætiøn',
        ...     'unicode_test': 'Ādam',
        ... }
        True
    """
    reader = partial(read, **kwargs)
    return it.chain.from_iterable(map(reader, filepaths))
