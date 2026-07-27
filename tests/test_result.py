"""Tests for immutable regression results."""

from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from regressioninc import RegressionResult


def result() -> RegressionResult:
    """Return a small result used by result-contract tests."""
    return RegressionResult(
        coefficients=np.array([2.0, -1.0]),
        residual_sum_squares=0.5,
        rank=2,
        singular_values=np.array([3.0, 1.0]),
    )


def test_result_owns_read_only_array_copies() -> None:
    """Do not retain mutable arrays supplied by callers."""
    coefficients = np.array([2.0, -1.0])
    singular_values = np.array([3.0, 1.0])
    regression_result = RegressionResult(
        coefficients=coefficients,
        residual_sum_squares=np.float64(0.5),
        rank=np.int32(2),
        singular_values=singular_values,
    )

    coefficients[0] = 99
    singular_values[0] = 99
    np.testing.assert_array_equal(regression_result.coefficients, [2.0, -1.0])
    np.testing.assert_array_equal(regression_result.singular_values, [3.0, 1.0])
    assert not regression_result.coefficients.flags.writeable
    assert not regression_result.singular_values.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        regression_result.coefficients[0] = 4
    with pytest.raises(FrozenInstanceError):
        regression_result.rank = 1


def test_result_predicts_compatible_observations() -> None:
    """Multiply new predictors by the stored coefficients."""
    predictors = np.array([[1.0, 3.0], [2.0, 4.0]])
    np.testing.assert_array_equal(result().predict(predictors), [-1.0, 0.0])


@pytest.mark.parametrize(
    "field,value,message",
    [
        ("coefficients", np.ones((1, 1)), "coefficients"),
        ("singular_values", np.ones((1, 1)), "singular_values"),
        ("residual_sum_squares", -1.0, "residual_sum_squares"),
        ("residual_sum_squares", np.inf, "residual_sum_squares"),
        ("rank", -1, "rank"),
    ],
)
def test_result_rejects_invalid_diagnostics(
    field: str, value: object, message: str
) -> None:
    """Reject malformed constructor values even for direct construction."""
    values = {
        "coefficients": np.array([1.0]),
        "residual_sum_squares": 0.0,
        "rank": 1,
        "singular_values": np.array([1.0]),
    }
    values[field] = value
    with pytest.raises(ValueError, match=message):
        RegressionResult(**values)


@pytest.mark.parametrize(
    "predictors,error,message",
    [
        ([[1.0, 2.0]], TypeError, "NumPy"),
        (np.array([1.0, 2.0]), ValueError, "2-dimensional"),
        (np.ones((2, 3)), ValueError, "2 features"),
        (np.array([[1.0, np.nan]]), ValueError, "finite"),
    ],
)
def test_result_validates_prediction_inputs(
    predictors: object, error: type[Exception], message: str
) -> None:
    """Reject prediction matrices that violate the fitted feature contract."""
    with pytest.raises(error, match=message):
        result().predict(predictors)
