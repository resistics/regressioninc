"""Estimator-style linear regression for real- and complex-valued data."""

from __future__ import annotations

from typing import Any, Self, cast

import numpy as np
import numpy.linalg as linalg
from numpy.typing import NDArray
from statsmodels.robust.norms import TrimmedMean
from statsmodels.robust.scale import mad

from regressioninc._validation import (
    numeric_array,
    regression_inputs,
    sample_weights,
)
from regressioninc.estimator import NotFittedError, Regressor
from regressioninc.result import RegressionResult

NumericArray = NDArray[Any]


def _read_only_copy(values: NumericArray) -> NumericArray:
    """Return an owned array with mutation disabled.

    :param values: Array to copy.

    :return: Read-only copy.
    """
    copied = np.array(values, copy=True)
    copied.flags.writeable = False
    return copied


def _residual_sum_squares(
    predictors: NumericArray,
    observations: NumericArray,
    coefficients: NumericArray,
) -> float:
    """Calculate the sum of squared residual magnitudes.

    :param predictors: Predictor matrix.
    :param observations: Observed values.
    :param coefficients: Estimated coefficients.

    :return: Sum of squared residual magnitudes.
    """
    residuals = observations - np.matmul(predictors, coefficients)
    return float(np.vdot(residuals, residuals).real)


def _result(
    predictors: NumericArray,
    observations: NumericArray,
    coefficients: NumericArray,
    rank: int,
    singular_values: NumericArray,
) -> RegressionResult:
    """Build a result with diagnostics on the original inputs.

    :param predictors: Original predictor matrix.
    :param observations: Original observed values.
    :param coefficients: Estimated coefficients.
    :param rank: Rank of the solved design matrix.
    :param singular_values: Singular values of the solved design matrix.

    :return: Immutable regression result.
    """
    return RegressionResult(
        coefficients=coefficients,
        residual_sum_squares=_residual_sum_squares(
            predictors, observations, coefficients
        ),
        rank=rank,
        singular_values=singular_values,
    )


def _solve_least_squares(
    predictors: NumericArray, observations: NumericArray
) -> RegressionResult:
    """Solve validated inputs by ordinary least squares.

    :param predictors: Validated predictor matrix.
    :param observations: Validated observation vector.

    :return: Immutable solution and diagnostics.
    """
    coefficients, _residuals, rank, singular_values = linalg.lstsq(
        predictors, observations, rcond=None
    )
    return _result(
        predictors,
        observations,
        coefficients,
        int(rank),
        singular_values,
    )


def _solve_weighted_least_squares(
    predictors: NumericArray,
    observations: NumericArray,
    sample_weight: NumericArray,
) -> RegressionResult:
    """Solve validated inputs by square-root weighted least squares.

    :param predictors: Validated predictor matrix.
    :param observations: Validated observation vector.
    :param sample_weight: Validated non-negative sample weights.

    :return: Immutable solution and diagnostics.
    """
    weight_scale = np.sqrt(sample_weight)
    weighted_observations = weight_scale * observations
    weighted_predictors = predictors * weight_scale[:, np.newaxis]
    coefficients, _residuals, rank, singular_values = linalg.lstsq(
        weighted_predictors, weighted_observations, rcond=None
    )
    return _result(
        predictors,
        observations,
        coefficients,
        int(rank),
        singular_values,
    )


def add_intercept(  # noqa: DOC502 - validation raises on behalf of this public API.
    predictors: NumericArray,
) -> NumericArray:
    """Append a predictor column of ones for an explicit intercept.

    :param predictors: Two-dimensional numeric predictor matrix.

    :return: A new matrix containing the original predictors and a final column
        of ones with the same dtype.

    :raises TypeError: If predictors is not a numeric NumPy array.
    :raises ValueError: If predictors is empty, non-finite, or not two-dimensional.
    """
    checked = numeric_array("predictors", predictors, ndim=2)
    ones = np.ones((checked.shape[0], 1), dtype=checked.dtype)
    return np.hstack((checked, ones))


def complex_problem_to_real(  # noqa: DOC502 - delegated validation is public.
    predictors: NumericArray, observations: NumericArray
) -> tuple[NumericArray, NumericArray]:
    """Represent a complex linear problem as an interleaved real problem.

    :param predictors: Two-dimensional real- or complex-valued predictor matrix.
    :param observations: One-dimensional real- or complex-valued observations.

    :return: Real predictor and observation arrays with real and imaginary
        components interleaved.

    :raises TypeError: If either input is not a numeric NumPy array.
    :raises ValueError: If the arrays have invalid shapes or values.
    """
    checked_predictors, checked_observations = regression_inputs(
        predictors, observations
    )
    n_samples, n_features = checked_predictors.shape
    real_observations = np.empty(n_samples * 2, dtype=float)
    real_observations[0::2] = checked_observations.real
    real_observations[1::2] = checked_observations.imag

    real_predictors = np.empty((n_samples * 2, n_features * 2), dtype=float)
    real_predictors[0::2, 0::2] = checked_predictors.real
    real_predictors[0::2, 1::2] = -checked_predictors.imag
    real_predictors[1::2, 0::2] = checked_predictors.imag
    real_predictors[1::2, 1::2] = checked_predictors.real
    return real_predictors, real_observations


def real_coefficients_to_complex(coefficients: NumericArray) -> NumericArray:
    """Recombine interleaved real coefficients into complex coefficients.

    :param coefficients: One-dimensional real array containing alternating real
        and imaginary coefficient components.

    :return: One-dimensional complex coefficient array.

    :raises TypeError: If coefficients is not a real numeric NumPy array.
    :raises ValueError: If coefficients is empty, non-finite, not
        one-dimensional, or has an odd length.
    """
    checked = numeric_array("coefficients", coefficients, ndim=1)
    if np.iscomplexobj(checked):
        raise TypeError("coefficients must be real-valued")
    if checked.size % 2:
        raise ValueError("coefficients must contain real/imaginary pairs")
    return checked[0::2] + 1j * checked[1::2]


class LeastSquares(Regressor):
    """Ordinary least-squares estimator."""

    def fit(  # noqa: DOC502 - delegated validation is public.
        self, predictors: NumericArray, observations: NumericArray
    ) -> Self:
        """Fit ordinary least squares and replace the estimator state.

        :param predictors: Two-dimensional real- or complex-valued predictor matrix.
        :param observations: One-dimensional real- or complex-valued observations.

        :return: This fitted estimator.

        :raises TypeError: If either input is not a numeric NumPy array.
        :raises ValueError: If the arrays have invalid shapes or values.
        """
        checked_predictors, checked_observations = regression_inputs(
            predictors, observations
        )
        self._store_result(
            _solve_least_squares(checked_predictors, checked_observations)
        )
        return self


class WeightedLeastSquares(Regressor):
    """Weighted least-squares estimator."""

    def fit(  # noqa: DOC502 - delegated validation is public.
        self,
        predictors: NumericArray,
        observations: NumericArray,
        *,
        sample_weight: NumericArray,
    ) -> Self:
        """Fit square-root weighted least squares and replace estimator state.

        :param predictors: Two-dimensional real- or complex-valued predictor matrix.
        :param observations: One-dimensional real- or complex-valued observations.
        :param sample_weight: One finite, real, non-negative weight per observation.

        :return: This fitted estimator.

        :raises TypeError: If an input is not an appropriate numeric NumPy array.
        :raises ValueError: If arrays have invalid shapes, values, or sample counts.
        """
        checked_predictors, checked_observations = regression_inputs(
            predictors, observations
        )
        checked_weights = sample_weights(
            sample_weight, n_samples=checked_observations.shape[0]
        )
        self._store_result(
            _solve_weighted_least_squares(
                checked_predictors,
                checked_observations,
                checked_weights,
            )
        )
        return self


def _iteration_controls(max_iterations: object, tolerance: object) -> tuple[int, float]:
    """Validate controls for an iterative regression.

    :param max_iterations: Maximum number of fits.
    :param tolerance: Residual stopping threshold.

    :return: Normalized iteration count and tolerance.

    :raises TypeError: If a control has an invalid type.
    :raises ValueError: If a control has an invalid value.
    """
    if isinstance(max_iterations, bool) or not isinstance(max_iterations, int):
        raise TypeError("max_iterations must be an integer")
    if max_iterations < 1:
        raise ValueError("max_iterations must be at least one")
    if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)):
        raise TypeError("tolerance must be a real number")
    checked_tolerance = float(tolerance)
    if not np.isfinite(checked_tolerance) or checked_tolerance <= 0:
        raise ValueError("tolerance must be finite and positive")
    return max_iterations, checked_tolerance


def _trimmed_mean_weights(residuals: NumericArray) -> NumericArray | None:
    """Calculate trimmed-mean weights when residual scale is informative.

    :param residuals: Absolute residual magnitudes.

    :return: Real weights, or ``None`` when the robust scale is zero.
    """
    scale = float(mad(residuals))
    if scale == 0:
        return None
    return np.asarray(TrimmedMean().weights(residuals / scale), dtype=float)


class MEstimate(Regressor):
    """Iteratively reweighted trimmed-mean M-estimator.

    :param max_iterations: Maximum weighted least-squares fits per call.
    :param tolerance: Positive residual and relative-change stopping threshold.
    :param warm_start: Reuse the latest compatible coefficients to initialize
        weights on a later call to :meth:`fit`.
    """

    def __init__(
        self,
        *,
        max_iterations: int = 50,
        tolerance: float = 0.00001,
        warm_start: bool = False,
    ) -> None:
        super().__init__()
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.warm_start = warm_start
        self._n_iter: int | None = None
        self._converged: bool | None = None
        self._weights: NumericArray | None = None
        self._fit_is_complex: bool | None = None

    def _warm_start_state(
        self,
        predictors: NumericArray,
        observations: NumericArray,
        tolerance: float,
        is_complex: bool,
    ) -> tuple[NumericArray, NumericArray | None]:
        """Create initial weights and residual history for one fit call.

        :param predictors: Validated predictor matrix.
        :param observations: Validated observation vector.
        :param tolerance: Validated stopping tolerance.
        :param is_complex: Whether the new problem uses complex values.

        :return: Initial weights and optional residual history.

        :raises ValueError: If existing fitted state is incompatible.
        """
        weights = np.ones(observations.shape, dtype=float)
        if not self.warm_start or self._result is None:
            return weights, None
        if predictors.shape[1] != self.n_features_in_:
            raise ValueError(
                "warm-start predictors must have the same number of features "
                f"as the previous fit ({self.n_features_in_})"
            )
        if self._fit_is_complex != is_complex:
            raise ValueError(
                "warm-start inputs must preserve the previous real or complex domain"
            )
        residuals = np.abs(observations - self.predict(predictors))
        if float(np.sum(residuals)) < tolerance:
            return weights, residuals
        robust_weights = _trimmed_mean_weights(residuals)
        if robust_weights is not None:
            weights = robust_weights
        return weights, residuals

    def _require_iteration_state(self) -> tuple[int, bool, NumericArray]:
        """Return iterative state or raise the standard not-fitted error.

        :return: Iterations, convergence flag, and final fitting weights.

        :raises NotFittedError: If this estimator has not been fitted.
        """
        self._require_result()
        if self._n_iter is None or self._converged is None or self._weights is None:
            raise NotFittedError("MEstimate has no fitted iteration state")
        return self._n_iter, self._converged, self._weights

    @property
    def n_iter_(  # noqa: DOC502 - fitted-state validation is delegated.
        self,
    ) -> int:
        """Return weighted solves performed by the latest fit call.

        :return: Number of iterations.

        :raises NotFittedError: If the estimator has not been fitted.
        """
        return self._require_iteration_state()[0]

    @property
    def converged_(  # noqa: DOC502 - fitted-state validation is delegated.
        self,
    ) -> bool:
        """Return whether the latest fit met a stopping condition.

        :return: Convergence status.

        :raises NotFittedError: If the estimator has not been fitted.
        """
        return self._require_iteration_state()[1]

    @property
    def weights_(  # noqa: DOC502 - fitted-state validation is delegated.
        self,
    ) -> NumericArray:
        """Return weights used for the final solve.

        :return: Read-only final sample weights.

        :raises NotFittedError: If the estimator has not been fitted.
        """
        return self._require_iteration_state()[2]

    def fit(  # noqa: DOC502, DOC503 - delegated validation is public.
        self, predictors: NumericArray, observations: NumericArray
    ) -> Self:
        """Fit or continue an iteratively reweighted M-estimate.

        :param predictors: Two-dimensional real- or complex-valued predictor matrix.
        :param observations: One-dimensional real- or complex-valued observations.

        :return: This fitted estimator.

        :raises TypeError: If inputs, controls, or ``warm_start`` have invalid types.
        :raises ValueError: If inputs, controls, or warm-start state are incompatible.
        """
        checked_predictors, checked_observations = regression_inputs(
            predictors, observations
        )
        checked_iterations, checked_tolerance = _iteration_controls(
            self.max_iterations, self.tolerance
        )
        if not isinstance(self.warm_start, bool):
            raise TypeError("warm_start must be a boolean")
        is_complex = np.iscomplexobj(checked_predictors) or np.iscomplexobj(
            checked_observations
        )
        weights, previous_residuals = self._warm_start_state(
            checked_predictors,
            checked_observations,
            checked_tolerance,
            is_complex,
        )

        result: RegressionResult | None = None
        final_weights = weights
        converged = False
        iterations = 0
        for iteration_index in range(checked_iterations):
            iterations = iteration_index + 1
            final_weights = weights
            result = _solve_weighted_least_squares(
                checked_predictors,
                checked_observations,
                weights,
            )
            absolute_residuals = np.abs(
                checked_observations - result.predict(checked_predictors)
            )
            if float(np.sum(absolute_residuals)) < checked_tolerance:
                converged = True
                break
            next_weights = _trimmed_mean_weights(absolute_residuals)
            if next_weights is None:
                converged = True
                break
            if previous_residuals is not None:
                denominator = float(linalg.norm(absolute_residuals))
                relative_change = float(
                    linalg.norm(absolute_residuals - previous_residuals) / denominator
                )
                if relative_change < checked_tolerance:
                    converged = True
                    break
            previous_residuals = absolute_residuals
            weights = next_weights

        self._store_result(cast(RegressionResult, result))
        self._n_iter = iterations
        self._converged = converged
        self._weights = _read_only_copy(final_weights)
        self._fit_is_complex = is_complex
        return self
