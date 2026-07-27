(contributing)=
# Contributing

RegressionInC uses one locked uv environment for development, tests,
documentation, and packaging.

## Prepare the checkout

Use Python 3.11, 3.12, 3.13, or 3.14 and install
[uv](https://docs.astral.sh/uv/). Create the complete environment and install
the maintained hooks:

```console
uv sync --locked --all-groups
uv run --locked --no-sync pre-commit install
```

The `--locked` and `--no-sync` flags ensure normal contributor commands cannot
silently change the lock or environment.

## Run quality checks

Use focused tests while developing, then run the complete suite and coverage
gate:

```console
uv run --locked --no-sync pytest -q tests/test_linear.py
uv run --locked --no-sync pytest
uv run --locked --no-sync python scripts/check_coverage.py
```

Production code must retain 100% branch coverage. Exercise numerical and
validation branches directly; coverage exclusions are reserved for genuinely
unreachable defensive paths and require an adjacent explanation.

Run the maintained source-quality checks with:

```console
uv run --locked --no-sync ruff format --check regressioninc tests scripts
uv run --locked --no-sync ruff check regressioninc tests scripts
uv run --locked --no-sync pydoclint --config=pyproject.toml regressioninc
uv run --locked --no-sync pyrefly check --min-severity warn
uv run --locked --no-sync pre-commit run --all-files
```

Ruff is the sole formatter and general linter. Pydoclint checks the Sphinx
field-list contracts used in API docstrings. Pyrefly is the sole type checker,
and its committed baseline must remain an empty JSON object.

## Write documentation

All maintained documentation uses MyST Markdown. Tutorials are executable
MyST-NB text notebooks, and API pages use standard Sphinx autodoc directives.
Do not add authored reStructuredText, Sphinx-Gallery, or a second API generator.

Run the offline-capable, warning-fatal documentation gate after changing
documentation or public behavior:

```console
uv run --locked --no-sync python scripts/check_documentation.py
```

External links change independently and use a separate networked check:

```console
uv run --locked --no-sync python scripts/check_documentation.py links
```

## Suppressions

Fix the implementation, annotation, or documentation first. A necessary
suppression must name one diagnostic, sit on the narrowest possible
declaration, explain the tool limitation, and retain a behavioral test when
the suppressed contract matters. Do not add package-wide exclusions or type
errors to the baseline.

## Before hand-off

Run `git diff --check`, preserve unrelated worktree changes, and use the
{ref}`release verification guide <release-verification>` for the complete
candidate checklist.
