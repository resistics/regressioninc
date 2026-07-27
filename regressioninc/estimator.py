"""Shared lifecycle for fitted RegressionInC estimators."""

from __future__ import annotations

from typing import Any

from numpy.typing import NDArray

from regressioninc.result import RegressionResult

NumericArray = NDArray[Any]


class NotFittedError(RuntimeError):
    """Raised when fitted state is requested before calling ``fit``."""


class Regressor:
    """Base class providing fitted attributes and prediction behavior."""

    def __init__(self) -> None:
        self._result: RegressionResult | None = None

    def _store_result(self, result: RegressionResult) -> None:
        """Replace fitted state after a successful solve.

        :param result: Immutable result snapshot to retain.
        """
        self._result = result

    def _require_result(self) -> RegressionResult:
        """Return fitted state or raise a stable lifecycle error.

        :return: Current immutable result snapshot.

        :raises NotFittedError: If the estimator has not been fitted.
        """
        if self._result is None:
            raise NotFittedError(
                f"{type(self).__name__} is not fitted; call fit before using "
                "fitted attributes or predict"
            )
        return self._result

    @property
    def result_(  # noqa: DOC502 - fitted-state validation is delegated.
        self,
    ) -> RegressionResult:
        """Return the immutable result snapshot from the latest fit.

        :return: Current regression result.

        :raises NotFittedError: If the estimator has not been fitted.
        """
        return self._require_result()

    @property
    def coef_(  # noqa: DOC502 - fitted-state validation is delegated.
        self,
    ) -> NumericArray:
        """Return fitted coefficients.

        :return: Read-only fitted coefficient array.

        :raises NotFittedError: If the estimator has not been fitted.
        """
        return self._require_result().coefficients

    @property
    def residual_sum_squares_(  # noqa: DOC502 - fitted-state validation is delegated.
        self,
    ) -> float:
        """Return the unweighted residual sum of squares.

        :return: Residual sum of squared magnitudes from the latest fit.

        :raises NotFittedError: If the estimator has not been fitted.
        """
        return self._require_result().residual_sum_squares

    @property
    def rank_(  # noqa: DOC502 - fitted-state validation is delegated.
        self,
    ) -> int:
        """Return the fitted design-matrix rank.

        :return: Rank reported by the latest solve.

        :raises NotFittedError: If the estimator has not been fitted.
        """
        return self._require_result().rank

    @property
    def singular_values_(  # noqa: DOC502 - fitted-state validation is delegated.
        self,
    ) -> NumericArray:
        """Return fitted design-matrix singular values.

        :return: Read-only singular-value array from the latest solve.

        :raises NotFittedError: If the estimator has not been fitted.
        """
        return self._require_result().singular_values

    @property
    def n_features_in_(  # noqa: DOC502 - fitted-state validation is delegated.
        self,
    ) -> int:
        """Return the number of predictor columns seen during fitting.

        :return: Fitted predictor count.

        :raises NotFittedError: If the estimator has not been fitted.
        """
        return int(self._require_result().coefficients.shape[0])

    def predict(  # noqa: DOC502 - the immutable result validates predictors.
        self, predictors: NumericArray
    ) -> NumericArray:
        """Predict observations using coefficients from the latest fit.

        :param predictors: Two-dimensional numeric predictor matrix.

        :return: Predicted observations.

        :raises NotFittedError: If the estimator has not been fitted.
        :raises TypeError: If predictors is not a numeric NumPy array.
        :raises ValueError: If predictors is incompatible or contains invalid values.
        """
        return self._require_result().predict(predictors)
