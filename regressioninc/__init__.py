"""Numerical linear regression for real- and complex-valued data."""

from importlib.metadata import PackageNotFoundError, version

from regressioninc.estimator import NotFittedError, Regressor
from regressioninc.linear import (
    LeastSquares,
    MEstimate,
    WeightedLeastSquares,
    add_intercept,
    complex_problem_to_real,
    real_coefficients_to_complex,
)
from regressioninc.result import RegressionResult

try:
    __version__ = version("regressioninc")
except PackageNotFoundError:  # pragma: no cover - source trees may be uninstalled.
    __version__ = "unknown"

__all__ = [
    "LeastSquares",
    "MEstimate",
    "NotFittedError",
    "RegressionResult",
    "Regressor",
    "WeightedLeastSquares",
    "__version__",
    "add_intercept",
    "complex_problem_to_real",
    "real_coefficients_to_complex",
]
