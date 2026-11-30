#!/usr/bin/env python
# vim: sw=4:ts=4:expandtab

"""Provides methods for reading dbf files.

Examples:
    basic usage::

        >>> from meza.dbf import DBF2
        >>> from meza import DATA_DIR
        >>>
        >>> path = p.join(DATA_DIR, 'test.dbf')
        >>> next(iter(DBF2(path)))['INTPTLON10'] == '-092.9323194'
        True


Attributes:
    ENCODING (str): Default file encoding.
"""

from __future__ import annotations

from os import path as p
from typing import IO, Any

from dbfread import DBF


class DBF2(DBF):
    """Reads DBF tables (dBase, Visual FoxPro, or FoxBase+ files) as dicts.

    Args:
        filepath: The dbf file path, or a file object with a file name.

    Kwargs:
        load (bool): Load all records into memory (default: False).
        encoding (str): Character encoding (default: parsed from the `language_driver`).
        lowernames (bool): Convert field names to lower case (default: False).
        ignorecase (bool): Treat the file name as case insensitive (default: True).

        ignore_missing_memofile (bool): Suppress `MissingMemoFile` exceptions (default:
            False).

        kwargs: Other `dbfread.DBF` options, e.g., `char_decode_errors`.
    """

    def __init__(self, filepath: str | IO[Any], **kwargs: Any) -> None:
        kwargs["recfactory"] = dict

        # `dbfread` reads records by reopening the file by name, so a file
        # object is only usable through its `name`
        super().__init__(getattr(filepath, "name", filepath), **kwargs)
