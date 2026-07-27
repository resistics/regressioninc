# Changelog

## Unreleased

- Rebuilt the ordinary, weighted, and M-estimate regressors around a consistent
  estimator lifecycle with immutable `RegressionResult` snapshots.
- Added fitted-attribute conventions, not-fitted errors, convergence
  diagnostics, and compatible warm starts for M-estimation.
- Established explicit input validation and a stable top-level estimator API.
- Removed incomplete regressors and the installed testing/plotting helpers.
- Replaced Black, Flake8, and darglint with Ruff, pydoclint, and Pyrefly.
- Migrated documentation and tutorials from reStructuredText and
  Sphinx-Gallery to MyST and executable MyST-NB notebooks.
- Reduced direct runtime dependencies to NumPy and Statsmodels.

The distribution version remains `0.1.0a0`; this section does not represent a
published release.
