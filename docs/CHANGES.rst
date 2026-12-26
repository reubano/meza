Changelog
=========

Unreleased
----------

Fixes
^^^^^

- ``records2geojson`` can now write a collection containing a mix of points,
  lines and polygons.

v0.48.2 (2026-11-30)
--------------------

New
^^^

- ``read_mdb`` accepts ``encoding`` to set the file's encoding (default: ``utf-8``).

Fixes
^^^^^

- ``read_mdb`` no longer crashes on undecodable bytes. It now replaces them with ``�``.
- ``read_html`` now reads HTML that isn't valid XML when ``lxml`` is installed.
- ``reencode`` and ``Reencoder`` now correctly detect ``\n`` line endings on Windows.

v0.48.1 (2026-11-30)
--------------------

Dev
^^^

- Fix Changelog header levels

v0.48.0 (2026-11-30)
--------------------

New
^^^

- ``meza.io.get_sheet`` opens an xls/xlsx sheet, e.g., for ``sanitize_sheet``.

- ``read_xls`` and ``sanitize_sheet`` accept ``duration_format``, e.g.,
  ``'{days}d {hours}h'``.

Changes
^^^^^^^

- ``read_xls``:

  - No longer shows error cell text, e.g., ``#DIV/0!``. It now displays an empty string.
  - Now formats durations as total hours (e.g., ``36:00:00``) by default and uses
    ``duration_format`` instead of ``time_format``.
  - Raises ``UserWarning`` when passed ``time_format`` without ``duration_format`` for a
    sheet with durations.
  - ``encoding`` is deprecated, ignored, and raises a ``DeprecationWarning`` when
    passed. ``meza`` now uses the file's own encoding. If an xls file decodes
    incorrectly, re-save it as xlsx.
  - ``on_demand`` is deprecated, ignored, and raises a ``DeprecationWarning`` when
    passed. ``meza`` now always loads sheets on demand.

- ``sanitize_sheet``:

  - Now takes a ``python-calamine`` sheet instead of an ``xlrd`` sheet. Replace
    ``xlrd.open_workbook(path).sheet_by_index(0)`` with ``get_sheet(path)``.
  - ``mode`` is deprecated, ignored, and raises a ``DeprecationWarning`` when passed.
  - ``meza`` now uses the workbook's own 1900/1904 date system and can no longer be
    overridden. Add/subtract 1462 days to convert from a 1900/1904 workbook's date.

- ``read_dbf`` and ``DBF2``:

  - Raise ``TypeError`` for unknown kwargs with file objects instead of ignoring them.
  - Raise ``TypeError`` instead of ``AttributeError`` for file objects without a file
    name, e.g., ``BytesIO``.
  - ``DBF2`` raises ``AttributeError`` for missing attributes instead of returning
    ``None``.

Fixes
^^^^^

- ``read_xls``:

  - No longer drops the time from datetime cells. It now formats cells with a time part
    with ``dt_format`` (default: ``%Y-%m-%d %H:%M:%S``).
  - No longer raises ``PermissionError`` for files opened in ``rb`` mode, or
    ``UnsupportedOperation`` for ``BytesIO`` objects.
  - No longer formats durations longer than a day as a date (e.g., ``1900-01-01``).
  - No longer raises ``AttributeError`` for header rows with numbers or dates. Whole
    numbers become keys without a decimal (e.g., ``2019``).
  - No longer returns rows above ``first_row`` as records.
  - Now supports ``last_row``.

- ``read_dbf`` and ``DBF2`` no longer fail for file objects that are opened in text
  mode, aren't at the start of the file, or are passed with ``load=True``.

- ``read_html`` no longer raises ``UnboundLocalError`` for tables without rows.

- ``read_json`` and ``read_geojson`` no longer raise ``ijson``'s ``DeprecationWarning``.

- ``records2csv`` no longer raises ``TypeError`` when passed ``bom=True``.

- ``to_date`` and ``type_cast`` no longer raise ``AttributeError`` for dates when passed
  ``dt_format``.

- ``detect_types`` no longer raises ``UnboundLocalError`` for empty records.

- ``grep`` no longer raises ``UnboundLocalError`` when there are no rules or fields to
  check. Every record matches (or none do with ``any_match``).

- Raises ``ValueError`` with a clear message instead of an unrelated error for:

  - ``type_cast`` with an unknown type
  - ``to_filepath`` with a directory but no ``resource_id`` or ``content-disposition``
    header
  - ``combine`` when ``pred`` matches but ``op`` isn't passed

Dev
^^^

- pytest no longer collects stale copies of meza in ``build/`` and ``.eggs/``.

v0.47.2 (2026-11-29)
--------------------

Dev
^^^

- ``manage.py`` works on Python 3.11 and newer.

v0.47.1 (2026-10-31)
--------------------

Fixes
^^^^^

- ``to_datetime`` retries impossible dates (e.g., ``2/31/15``) on Python 3.14.

Dev
^^^

- CI tests PyPy 3.11.
