"""Immutable results returned by RegressionInC solvers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from regressioninc._validation import prediction_inputs

NumericArray = NDArray[Any]


def _read_only_copy(values: NumericArray) -> NumericArray:
    """Return an owned, read-only copy of an array.

    :param values: Array to copy.

    :return: An owned array with mutation disabled.
    """
    copied = np.array(values, copy=True)
    copied.flags.writeable = False
    return copied


@dataclass(frozen=True, slots=True)
class RegressionResult:
    """Result of a single-output linear regression.

    :param coefficients: Estimated coefficient for each predictor column.
    :param residual_sum_squares: Sum of squared residual magnitudes on the
        original, unweighted inputs.
    :param rank: Rank of the final design matrix used by the solver.
    :param singular_values: Singular values of the final design matrix.
    """

    coefficients: NumericArray
    residual_sum_squares: float
    rank: int
    singular_values: NumericArray

    def __post_init__(self) -> None:
        """Own and freeze array fields and normalize scalar diagnostics.

        :raises ValueError: If a result field has an invalid shape or value.
        """
        coefficients = np.asarray(self.coefficients)
        singular_values = np.asarray(self.singular_values)
        if coefficients.ndim != 1:
            raise ValueError("coefficients must be one-dimensional")
        if singular_values.ndim != 1:
            raise ValueError("singular_values must be one-dimensional")
        residual_sum_squares = float(np.asarray(self.residual_sum_squares).item())
        if not np.isfinite(residual_sum_squares) or residual_sum_squares < 0:
            raise ValueError("residual_sum_squares must be finite and non-negative")
        rank = int(np.asarray(self.rank).item())
        if rank < 0:
            raise ValueError("rank must be non-negative")
        object.__setattr__(self, "coefficients", _read_only_copy(coefficients))
        object.__setattr__(self, "singular_values", _read_only_copy(singular_values))
        object.__setattr__(self, "residual_sum_squares", residual_sum_squares)
        object.__setattr__(self, "rank", rank)

    def predict(  # noqa: DOC502 - validation raises on behalf of this public API.
        self, predictors: NumericArray
    ) -> NumericArray:
        """Predict observations for a compatible predictor matrix.

        :param predictors: Two-dimensional numeric array with one column per
            fitted coefficient.

        :return: Predicted observations.

        :raises TypeError: If predictors is not a numeric NumPy array.
        :raises ValueError: If predictors has an invalid shape or non-finite values.
        """
        checked = prediction_inputs(predictors, n_features=self.coefficients.shape[0])
        return np.matmul(checked, self.coefficients)
