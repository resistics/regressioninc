"""Private validation helpers for numerical regression inputs."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

NumericArray = NDArray[Any]


def numeric_array(name: str, value: object, *, ndim: int) -> NumericArray:
    """Validate and return a finite numeric NumPy array.

    :param name: Public argument name used in validation messages.
    :param value: Value to validate.
    :param ndim: Required number of dimensions.

    :return: The validated array.

    :raises TypeError: If the value is not a numeric NumPy array.
    :raises ValueError: If the array has an invalid shape or values.
    """
    if not isinstance(value, np.ndarray):
        raise TypeError(f"{name} must be a NumPy array")
    if np.issubdtype(value.dtype, np.bool_) or not np.issubdtype(
        value.dtype, np.number
    ):
        raise TypeError(f"{name} must have a numeric dtype")
    if value.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}-dimensional, got {value.ndim}")
    if value.size == 0 or any(size == 0 for size in value.shape):
        raise ValueError(f"{name} must not be empty")
    if not np.all(np.isfinite(value)):
        raise ValueError(f"{name} must contain only finite values")
    return value


def regression_inputs(
    predictors: object, observations: object
) -> tuple[NumericArray, NumericArray]:
    """Validate predictors and observations for a single-output regression.

    :param predictors: Predictor matrix to validate.
    :param observations: Observation vector to validate.

    :return: Validated predictors and observations.

    :raises ValueError: If the arrays contain different sample counts.
    """
    checked_predictors = numeric_array("predictors", predictors, ndim=2)
    checked_observations = numeric_array("observations", observations, ndim=1)
    if checked_predictors.shape[0] != checked_observations.shape[0]:
        raise ValueError(
            "predictors and observations must contain the same number of samples"
        )
    return checked_predictors, checked_observations


def sample_weights(weights: object, *, n_samples: int) -> NumericArray:
    """Validate one real, non-negative weight per observation.

    :param weights: Weight vector to validate.
    :param n_samples: Required number of weights.

    :return: The validated weights.

    :raises TypeError: If weights are complex.
    :raises ValueError: If weights have invalid values or a wrong sample count.
    """
    checked = numeric_array("weights", weights, ndim=1)
    if np.iscomplexobj(checked):
        raise TypeError("weights must be real-valued")
    if checked.shape[0] != n_samples:
        raise ValueError("weights must contain one value per observation")
    if np.any(checked < 0):
        raise ValueError("weights must be non-negative")
    if not np.any(checked > 0):
        raise ValueError("at least one weight must be positive")
    return checked


def prediction_inputs(predictors: object, *, n_features: int) -> NumericArray:
    """Validate predictors supplied to a fitted regression result.

    :param predictors: Predictor matrix to validate.
    :param n_features: Required number of predictor columns.

    :return: The validated predictors.

    :raises ValueError: If the predictor column count does not match the result.
    """
    checked = numeric_array("predictors", predictors, ndim=2)
    if checked.shape[1] != n_features:
        raise ValueError(
            f"predictors must contain {n_features} features, got {checked.shape[1]}"
        )
    return checked
