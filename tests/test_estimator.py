"""Tests for the shared fitted-estimator lifecycle."""

import numpy as np
import pytest

from regressioninc import LeastSquares, MEstimate, NotFittedError, RegressionResult


@pytest.mark.parametrize(
    "attribute",
    [
        "result_",
        "coef_",
        "residual_sum_squares_",
        "rank_",
        "singular_values_",
        "n_features_in_",
    ],
)
def test_fitted_attributes_raise_before_fit(attribute: str) -> None:
    """Reject fitted-attribute access before a successful fit."""
    with pytest.raises(NotFittedError, match="call fit"):
        getattr(LeastSquares(), attribute)


def test_predict_raises_before_fit() -> None:
    """Reject prediction before coefficients exist."""
    with pytest.raises(NotFittedError, match="LeastSquares is not fitted"):
        LeastSquares().predict(np.ones((1, 1)))


@pytest.mark.parametrize("attribute", ["n_iter_", "converged_", "weights_"])
def test_iterative_attributes_raise_before_fit(attribute: str) -> None:
    """Reject iterative-state access before fitting."""
    with pytest.raises(NotFittedError, match="call fit"):
        getattr(MEstimate(), attribute)


def test_incomplete_iterative_state_raises_not_fitted_error() -> None:
    """Defend against a result without its matching iteration diagnostics."""
    estimator = MEstimate()
    estimator._store_result(
        RegressionResult(
            coefficients=np.ones(1),
            residual_sum_squares=0.0,
            rank=1,
            singular_values=np.ones(1),
        )
    )

    with pytest.raises(NotFittedError, match="iteration state"):
        _ = estimator.n_iter_
