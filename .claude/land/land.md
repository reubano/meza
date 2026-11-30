# meza: land notes

## Before the gates

- The user edits and stages files while you work. Never use `git stash`,
  `git stash pop`, `git checkout`, `git reset`, or `git restore` on the working
  tree. Re-read a file right before editing it, and if it changed under you,
  keep the user's version and adapt.
- Package code under `meza/` must stay Python 3.8-compatible (`python_requires
  >= 3.8`): use `from __future__ import annotations`, `typing.Union`/`Optional`
  in runtime type aliases, and no `match` statements or other 3.9+ syntax.

## Gates

- `prettify` runs `ruff check --fix-only` then `ruff format`, which apply ruff's
  safe fixes (including docstring periods) and reformat the code in place.
- `style` (`tox -e py312-style`) runs `ruff check` and `ruff format --check`,
  then `helpers/astcheck.py`. Together these enforce Google-style docstrings
  (ruff `D`, except missing docstrings), module-level functions and classes
  defined before use (mutual recursion is allowed; `astcheck.py`), and
  one `return` per function (ruff `PLR0911` with `max-returns = 1`: assign a
  result variable; generators use `break` or a flag). Fix the code; don't work
  around the checker.
- `types` (`tox -e types`, an env with all optional dependencies) runs a pinned
  basedpyright (`[tool.basedpyright]` in `pyproject.toml`). It fails on any
  error not recorded in `.basedpyright/baseline.json`, and drops fixed errors
  from that file itself. Only the user grows the baseline. Never run
  `--writebaseline` to make the gate pass; fix the new errors instead.
- `docs` runs `tox -e docs` (docutils over the `docs/*.rst` files).
- `test` runs `tox -e py312,py312-optional` under the lock.

## Commit plan

- Do not commit and do not stage: the user commits. Present the plan as the
  files and hunks for each commit, with proposed messages.
- Changelog entries go in `docs/CHANGES.rst` under an `Unreleased` heading, in
  riko-style sections in this order: New, Changes, Removed, Fixes, Dev.
  - Entries describe only behavior a user can see.
  - No dependency versions or pins.
  - No implementation details.
  - Tooling work (helpers, tox, gates, `.claude/`) is not user-visible and gets
    no entry.

## Report

- Give the basedpyright result. If it shrank the baseline, say so: the only
  tree change is `.basedpyright/baseline.json`.
- List any changelog entries added, and confirm no commits were made.
