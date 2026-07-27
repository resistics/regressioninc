"""Tests for the supported package-level interface."""

import regressioninc


def test_public_api_is_explicit() -> None:
    """Expose only the supported estimator-style regression contract."""
    assert regressioninc.__all__ == [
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
    assert not hasattr(regressioninc, "M_estimate")
    assert not hasattr(regressioninc, "least_squares")
