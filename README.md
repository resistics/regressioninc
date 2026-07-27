# RegressionInC

[![Code style: Ruff](https://img.shields.io/badge/code%20style-Ruff-D7FF64.svg)](https://docs.astral.sh/ruff/)

RegressionInC provides estimator-style numerical linear regression for real-
and complex-valued NumPy arrays. Estimators retain their latest fitted state
and expose an immutable result snapshot containing coefficients and numerical
diagnostics.

```python
import numpy as np

from regressioninc import LeastSquares, add_intercept

predictors = np.array([[1 + 1j], [2 - 1j], [3 + 2j]])
design = add_intercept(predictors)
observations = design @ np.array([2 - 1j, 4 + 3j])

estimator = LeastSquares().fit(design, observations)
print(estimator.coef_)
```

The package supports ordinary least squares, weighted least squares, and a
warm-startable trimmed-mean M-estimate. It intentionally supports one
observation vector at a time and does not add intercepts automatically.

## Estimator interface

The public lifecycle follows familiar scikit-learn conventions without taking
a scikit-learn dependency:

- `fit()` validates inputs, replaces fitted state only after a successful
  solve, and returns the estimator.
- Learned attributes use trailing underscores, including `coef_`, `rank_`,
  `singular_values_`, and `result_`.
- `predict()` and fitted attributes raise `NotFittedError` before fitting.
- `MEstimate(warm_start=True)` uses compatible fitted coefficients to
  initialize a later call to `fit()`.
- `result_` is an immutable snapshot that remains safe to retain independently
  of subsequent fits.

Incomplete `MM_estimate`, `ComplexAsGLR`, and the installed
`regressioninc.testing` package were removed.

## Development

RegressionInC supports Python 3.11 through 3.14 and uses uv for its sole locked
development environment:

```console
uv sync --locked --all-groups
uv run --locked --no-sync pytest
uv run --locked --no-sync pre-commit run --all-files
```

The complete local production gate is:

```console
uv run --locked --no-sync ruff format --check regressioninc tests scripts
uv run --locked --no-sync ruff check regressioninc tests scripts
uv run --locked --no-sync pydoclint --config=pyproject.toml regressioninc
uv run --locked --no-sync pyrefly check --min-severity warn
uv run --locked --no-sync pytest
uv run --locked --no-sync python scripts/check_coverage.py
uv run --locked --no-sync python scripts/check_documentation.py
uv build --no-sources
uv run --locked --no-sync python scripts/check_minimum_dependencies.py
uv run --locked --no-sync python scripts/audit_dependencies.py
uv run --locked --no-sync python scripts/check_no_legacy_packaging.py
```

External documentation links and vulnerability data require network access and
have explicit commands described in the
[contributor documentation](https://github.com/resistics/regressioninc/blob/main/docs/source/contributing.md).

The package version remains `0.1.0a0`. Passing these local checks does not
authorise tagging or publication.
